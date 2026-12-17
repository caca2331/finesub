"""Rough LLM token usage: fit per-stage figures from local runs, estimate a task (no model call).

`fit` reads every exchange record (`exchanges/*.md`) under the given roots, sums each window's (or task's)
calls of one stage, and writes per-(stage, shape, model, channel, switches) quartiles to `coefficients.json`;
`estimate` turns those into a task's expected uncached / cached / output tokens, price-weighted tokens
and a reference API price, per stage and in total. What the figures are, their limits and how to read them:
`docs/experiments/llm-token-usage.md`.

    python tools/llm_usage/usage.py fit data out
    python tools/llm_usage/usage.py estimate --minutes 30 --mode three-pass --proofread
    python tools/llm_usage/usage.py estimate --plan out/x-llm-prompts/plan.json --mode single --inline
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
COEFFICIENTS = HERE / "coefficients.json"

#: Stages a task can run, in order. Window stages repeat per correction window; the rest run once per task.
WINDOW_STAGES = ("judge", "correction", "proofread")
TASK_STAGES = ("prepare", "knowledge")
#: Task stages that grow with the transcript (prepare reads all of it); a knowledge update is taken as fixed.
SCALED_TASK_STAGES = ("prepare",)
#: The grouped (three-pass pass 2) prompt's turn-column description, "<other values>、可并或空"
#: (`src/finesub/llm/prompt_templates/fragment_turn_cell_grouped_v1.md`). Not the bare 可并, which a model's notes can use.
GROUPED_MARK = "、可并或空"
#: Which stages each correction mode runs (pass 3 and knowledge update are switches on top).
MODE_STAGES = {
    "single": ("prepare", "correction"),
    "single-judged": ("prepare", "correction"),
    "three-pass": ("prepare", "judge", "correction"),
}
FIELDS = ("uncached", "cached", "cache_write", "visible", "thinking")
#: Gemini 4 Hydrogen, Gemini API paid Standard tier, USD per 1M tokens (Google's pricing page, read
#: 2026-12-13); output includes thinking. Cache writes cost plain input today and 1.25x from 2027-01-12, but only
#: channels that report them (Anthropic) have any: Gemini records fold writes into uncached input.
HYDROGEN_PRICE = {"input": 1.50, "cached": 0.075, "cache_write": 1.50, "output": 7.50}
WINDOW_SUBTITLE_TOKENS = 10_000  # the default per-window subtitle cap (ModelLimits.max_window_subtitle_tokens)
MIN_UNITS = 3  # a group with fewer fitted units is skipped in favour of a broader one
#: When a model has no data for a correction shape, its nearer shape is scaled by these ratios, measured on Opus
#: (API) over four dev windows with Opus's own price weights: the one-pass speaker variant 1.15x the single pass,
#: in-window proofreading +0.15x to +0.3x (cached prefix or not). docs/experiments/llm-harness-calibrations.md.
PROXY_FACTOR = {"inline": 1.2, "tracked": 1.15}

#: `NNN-[NN-]<stage>-<unit>[-attemptN][-patch].md`: a unit is a window (`0001`, its `-a`/`-b` halves and
#: `-query` rounds), a prepare task part (`t1`, long sources `t1-c01`) or a knowledge-update chunk.
_NAME = re.compile(r"^\d+-(?:\d+-)?(?P<stage>[a-z_]+?)-(?:update-|proposal-repair-)?"
                   r"(?P<unit>t\d(?:-c\d+)?|chunk\d+|[0-9]{4}[0-9a-z-]*?)(?:-attempt\d+)?(?:-patch)?\.md$")
_STAGE = {"prepare": "prepare", "speaker_judge": "judge", "correction": "correction",
          "proofread": "proofread", "knowledge": "knowledge"}


def _field(text, name):
    match = re.search(rf"^- {name}: (.*)$", text, re.M)
    return match.group(1).strip() if match else ""


def _channel_and_model(text):
    """The channel (API provider tier, or the agent CLI) and model of the call that answered."""

    api = re.search(r"## API Calls\s+\|[^\n]*\n\|[^\n]*\n((?:\|[^\n]*\n)+)", text)
    if api:
        rows = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in api.group(1).splitlines()]
        ok = [row for row in rows if len(row) > 4 and row[4] == "200"] or rows
        return ok[-1][0].lower(), ok[-1][1].split("/")[-1]
    run = re.search(r"## Execution Attempts\s+\|[^\n]*\n\|[^\n]*\n((?:\|[^\n]*\n)+)", text)
    if run:
        rows = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in run.group(1).splitlines()]
        ok = [row for row in rows if len(row) > 5 and row[5] == "0"] or rows
        return (ok[-1][3].split() or [""])[0].lower(), ok[-1][2]
    return "", ""


def _clean_channel(channel):
    """Old Execution Attempts tables put other columns where the driver now is: keep only a name-like value."""

    return channel if re.fullmatch(r"[a-z][a-z0-9_.-]*", channel) else ""


def read_call(path):
    """One exchange record as a dict, or None when it is not a stage we fit or carries no usage."""

    match = _NAME.match(path.name)
    if not match or match.group("stage") not in _STAGE:
        return None
    full = path.read_text(encoding="utf-8", errors="replace")
    text = full[:20000]
    tokens = re.match(r"(\d+) / (\d+) / \d+.*?(?:cache write (\d+))?$", _field(text, "input_tokens"))
    output = re.match(r"(\d+) / (\d+) / \d+", _field(text, "output_tokens_breakdown"))
    if not tokens or not output:
        return None
    channel, model = _channel_and_model(text)
    if not model:  # nothing to attribute it to
        return None
    started = re.search(r"\d{4}-\d\d-\d\dT[\d:.]+", text)
    unit = match.group("unit")
    return {
        "stage": _STAGE[match.group("stage")],
        "unit": "task" if unit.startswith(("t", "chunk")) else unit.split("-")[0],
        "channel": _clean_channel(channel), "model": model, "thinking_level": _field(text, "thinking_level"),
        "prompt_version": _field(text, "prompt_version"), "grouped": GROUPED_MARK in full,
        "uncached": int(tokens.group(1)), "cached": int(tokens.group(2)), "cache_write": int(tokens.group(3) or 0),
        "visible": int(output.group(1)), "thinking": int(output.group(2)),
        "csv": int(_field(text, "csv_input_tokens") or 0),
        "started": started.group(0) if started else "",
    }


def _task_facts(task_dir):
    """Mode, switches and grants of the task an exchanges directory belongs to (empty when not recorded)."""

    facts = {"mode": "", "proofread": None, "inline": None, "knowledge": "", "search": ""}
    mode_file = task_dir / "correction-mode.json"
    if mode_file.is_file():
        try:
            mode = json.loads(mode_file.read_text(encoding="utf-8"))
            facts.update(mode=mode.get("mode", ""), proofread=mode.get("proofread"),
                         inline=mode.get("inline_proofread"))
        except (json.JSONDecodeError, OSError):
            pass
    artifacts = task_dir / "task-artifacts.jsonl"
    if artifacts.is_file():
        for line in artifacts.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"task_graph"' not in line:
                continue
            try:
                grant = json.loads(line)["payload"].get("grant") or {}
            except (json.JSONDecodeError, KeyError, AttributeError):
                continue
            facts.update(knowledge=grant.get("knowledge") or "off", search=grant.get("search") or "none")
    return facts


def collect(roots):
    """Fitted units: each window's (or task's) calls of one stage summed, retries and repair rounds included.

    A window stage's unit carries its window's subtitle tokens; a task stage's unit carries the whole task's
    (the sum over its correction windows), so both can be scaled to another size.
    """

    calls = defaultdict(list)
    facts_of = {}
    for root in roots:
        for exchanges in Path(root).rglob("exchanges"):
            if not exchanges.is_dir():
                continue
            facts_of[str(exchanges)] = _task_facts(exchanges.parent)
            for path in exchanges.glob("*.md"):
                call = read_call(path)
                if call is not None:
                    calls[(str(exchanges), call["stage"], call["unit"])].append(call)
    # A copied or resumed task directory logs the same calls again: drop a unit only when all of it was seen.
    seen = set()
    units = {}
    for unit_key, members in calls.items():
        keys = {(c["started"], c["stage"], c["unit"], c["uncached"], c["visible"]) for c in members if c["started"]}
        if keys and len(keys) == len(members) and keys <= seen:
            continue
        seen |= keys
        units[unit_key] = members
    rows = []
    for (task, stage, unit), members in units.items():
        last = members[-1]
        row = {**facts_of[task], **{k: last[k] for k in ("stage", "channel", "model", "thinking_level")}}
        row.update({name: sum(c[name] for c in members) for name in FIELDS})
        row.update(calls=len(members), csv=max(c["csv"] for c in members),
                   tracked=any("-tracked-" in c["prompt_version"] for c in members),
                   grouped=any(c["grouped"] for c in members))
        rows.append(((task, stage, unit), row))
    # Window stages without their own subtitle count borrow the correction window's (same boundaries).
    csv_of = {(task, unit): row["csv"] for (task, stage, unit), row in rows if stage == "correction"}
    task_csv = defaultdict(int)
    for (task, _unit), csv in csv_of.items():
        task_csv[task] += csv
    for (task, stage, unit), row in rows:
        if stage in WINDOW_STAGES and not row["csv"]:
            row["csv"] = csv_of.get((task, unit), 0)
        elif stage in SCALED_TASK_STAGES:
            row["csv"] = task_csv.get(task, 0)
    return [row for _key, row in rows]


def _variant(row):
    """The correction-window shape: the prompt and whether in-window proofreading rides in the same session."""

    if row["stage"] != "correction":
        return ""
    # The prompt says which shape actually ran: a three-pass window that fell back whole corrects as a single pass,
    # and one whose pass 1 was reused from elsewhere still corrects grouped.
    shape = "tracked" if row["tracked"] else "grouped" if row["grouped"] else "single"
    return shape + ("+inline" if row["inline"] else "")


def _quartiles(values):
    values = sorted(values)
    if len(values) < 2:
        return [values[0]] * 3 if values else [0, 0, 0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return [round(q[0]), round(q[1]), round(q[2])]


def fit(rows):
    """Per (stage, variant, model, channel, switches), plus pooled fallbacks: quartiles per unit, and the smallest,
    median and largest subtitle tokens the units were fitted on."""

    groups = defaultdict(list)
    for row in rows:
        variant = _variant(row)
        flags = f"kb={row['knowledge'] or '?'},search={row['search'] or '?'}"
        for key in ((row["stage"], variant, row["model"], row["channel"], flags),
                    (row["stage"], variant, row["model"], row["channel"], "*"),
                    (row["stage"], variant, "*", row["channel"], "*"),
                    (row["stage"], variant, "*", "*", "*")):
            groups[key].append(row)
    out = {}
    for key, members in groups.items():
        if len(members) < MIN_UNITS:
            continue
        entry = {"units": len(members), "calls_per_unit": round(statistics.median(m["calls"] for m in members), 2)}
        for name in FIELDS:
            entry[name] = _quartiles([m[name] for m in members])
        sizes = sorted(m["csv"] for m in members if m["csv"])
        if len(sizes) >= MIN_UNITS:
            entry["subtitle_tokens"] = [sizes[0], round(statistics.median(sizes)), sizes[-1]]
        out["|".join(key)] = entry
    return out


def _lookup(table, stage, variant, model, channel, flags):
    """The narrowest fitted group: this model's own data first (a nearby shape before another model's), then pooled."""

    shapes = [variant]
    if variant.endswith("+inline"):  # in-window proofreading shares the window's session: fall back to without it
        shapes.append(variant.removesuffix("+inline"))
    if shapes[-1] == "tracked":  # the one-pass speaker variant is the single-pass prompt plus a column
        shapes.append("single")
    keys = [(stage, shape, model, channel, f) for shape in shapes for f in (flags, "*")]
    keys += [(stage, variant, "*", channel, "*"), (stage, variant, "*", "*", "*")]
    for key in keys:
        entry = table.get("|".join(key))
        if entry:
            factor = 1.0
            if variant.endswith("+inline") and not key[1].endswith("+inline"):
                factor *= PROXY_FACTOR["inline"]
            if variant.startswith("tracked") and key[1].startswith("single"):
                factor *= PROXY_FACTOR["tracked"]
            note = f" PROXY x{factor:g}" if key[1] != variant else ""
            note += " POOLED over models" + (" and channels" if key[3] == "*" else "") if key[2] == "*" else ""
            return "|".join(key) + note, entry, factor
    return None, None, 1.0


def _scaled(entry, size):
    """One unit's figures at `size` subtitle tokens: the fitted median, grown in proportion only past the largest
    size it was fitted on. Within the fitted sizes a unit's cost barely moves (fixed prompt, tools and knowledge
    dominate), so scaling by size inside them would just follow the noise."""

    largest = entry.get("subtitle_tokens", (0, 0, 0))[2]
    factor = size / largest if largest and size > largest else 1.0
    return {n: entry[n][1] * factor for n in FIELDS}


def priced(figures, price):
    """Price-weighted tokens (uncached input = 1) and USD for one set of figures."""

    output = figures["visible"] + figures["thinking"]
    weighted = (figures["uncached"] + figures["cached"] * price["cached"] / price["input"]
                + figures["cache_write"] * price["cache_write"] / price["input"] + output * price["output"] / price["input"])
    usd = (figures["uncached"] * price["input"] + figures["cached"] * price["cached"]
           + figures["cache_write"] * price["cache_write"] + output * price["output"]) / 1e6
    return round(weighted), round(usd, 3)


def estimate(table, *, windows, mode, proofread, inline, knowledge, search, model, channel, price):
    """Expected tokens per stage for a task with the given correction windows (subtitle tokens each)."""

    stages = list(MODE_STAGES[mode]) + (["proofread"] if proofread else []) + (["knowledge"] if knowledge == "update" else [])
    flags = f"kb={knowledge},search={search}"
    variant = {"three-pass": "grouped", "single-judged": "tracked"}[mode] if mode != "single" else "single"
    variant += "+inline" if inline and mode != "three-pass" else ""
    lines = []
    for stage in stages:
        key, entry, factor = _lookup(table, stage, variant if stage == "correction" else "", model, channel, flags)
        if entry is None:
            lines.append({"stage": stage, "source": "no data"})
            continue
        if stage in WINDOW_STAGES:
            figures = defaultdict(float)
            for size in windows:
                for name, value in _scaled(entry, size).items():
                    figures[name] += value
        else:
            figures = _scaled(entry, sum(windows))
        figures = {n: round(figures[n] * factor) for n in FIELDS}
        weighted, usd = priced(figures, price)
        lines.append({"stage": stage, "source": f"{key} (n={entry['units']})", **figures, "weighted": weighted, "usd": usd})
    total = {n: sum(line.get(n, 0) for line in lines) for n in FIELDS}
    weighted, usd = priced(total, price)
    return lines, total, weighted, usd


def _windows(args):
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        return [w["budget"]["subtitle_input_tokens"] for w in plan.get("correction_windows") or []]
    subtitle = args.subtitle_tokens or round(args.minutes * args.tokens_per_minute)
    count = max(1, math.ceil(subtitle / WINDOW_SUBTITLE_TOKENS))
    return [subtitle / count] * count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit_cmd = commands.add_parser("fit", help="fit coefficients.json from local exchange records")
    fit_cmd.add_argument("roots", nargs="+")
    est = commands.add_parser("estimate", help="estimate one task from coefficients.json")
    size = est.add_mutually_exclusive_group(required=True)
    size.add_argument("--plan", help="a dry-run plan.json: its correction windows' subtitle tokens")
    size.add_argument("--subtitle-tokens", type=int, help="the whole transcript's subtitle CSV tokens")
    size.add_argument("--minutes", type=float, help="audio length; subtitle tokens = minutes x --tokens-per-minute")
    est.add_argument("--tokens-per-minute", type=float, default=500, help="subtitle CSV tokens per minute (default 500)")
    est.add_argument("--mode", choices=sorted(MODE_STAGES), default="single")
    est.add_argument("--proofread", action="store_true", help="pass 3")
    est.add_argument("--inline", action="store_true", help="in-window proofreading (single modes)")
    est.add_argument("--knowledge", choices=("off", "read", "update"), default="read")
    est.add_argument("--search", choices=("none", "native", "local"), default="local")
    est.add_argument("--model", default="gemini-4-hydrogen")
    est.add_argument("--channel", default="agy", help="agent CLI (agy, codex, ...) or API tier (gemini_free, anthropic, ...)")
    for name, value in HYDROGEN_PRICE.items():
        est.add_argument(f"--price-{name.replace('_', '-')}", type=float, default=value, help=f"USD per 1M (default {value})")
    args = parser.parse_args()
    if args.command == "fit":
        rows = collect(args.roots)
        table = fit(rows)
        lines = [f"{json.dumps(key)}: {json.dumps(table[key], sort_keys=True)}" for key in sorted(table)]
        COEFFICIENTS.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
        print(f"{len(rows)} units -> {COEFFICIENTS}")
        return
    table = json.loads(COEFFICIENTS.read_text(encoding="utf-8"))
    price = {name: getattr(args, f"price_{name}") for name in HYDROGEN_PRICE}
    windows = _windows(args)
    if not any(key.split("|")[3] == args.channel for key in table):
        print(f"warning: no fitted data for channel {args.channel!r}; figures are pooled over all channels", file=sys.stderr)
    lines, total, weighted, usd = estimate(
        table, windows=windows, mode=args.mode, proofread=args.proofread, inline=args.inline,
        knowledge=args.knowledge, search=args.search, model=args.model, channel=args.channel, price=price)
    print(f"{len(windows)} window(s), subtitle tokens {', '.join(str(round(w)) for w in windows)}")
    print(f"weights x1 / x{price['cached'] / price['input']:.3g} / x{price['output'] / price['input']:.3g}"
          " (uncached / cached / output)")
    print("stage | uncached | cached | cache write | visible | thinking | weighted | USD | fitted from")
    for line in lines:
        print(" | ".join([line["stage"], *(str(line.get(n, "-")) for n in FIELDS + ("weighted", "usd")), line["source"]]))
    print(" | ".join(["total", *(str(total[n]) for n in FIELDS), str(weighted), str(usd), ""]))


if __name__ == "__main__":
    main()
