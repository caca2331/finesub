"""Checks for usage.py (not in the default suite: `python -m pytest tools/llm_usage`)."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

_spec = importlib.util.spec_from_file_location("usage", Path(__file__).with_name("usage.py"))
usage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usage)

AGENT_CALL = """# correction-0001-attempt0

## Execution Attempts

| target | backend | model | driver | session id | return code | started | returned | duration ms | capsule |
|---|---|---|---|---|---|---|---|---:|---|
| local-agy-gemini-4-hydrogen | local_agent | gemini-4-hydrogen | agy 1.5.12 | ecb | 0 | 2026-11-20T11:13:30.773734+00:00 | x | 1 | c |

- thinking_level: medium
- input_tokens: 56467 / 55554 / 112021 (uncached / cached / total)
- output_tokens_breakdown: 7756 / 18647 / 26403 (visible / thinking / total)
- csv_input_tokens: 6940
"""

API_CALL = """# speaker_judge-0001-attempt0

## API Calls

| api provider&tier | model | api key name | call # | return code | time when call made |
|---|---|---:|---:|---|---|
| ANTHROPIC | anthropic/claude-opus-5-5 | k | 1 | 200 | 2026-11-13T02:38:41.760+00:00 |

- input_tokens: 4 / 50676 / 223913 (uncached / cached / total), cache write 173233
- output_tokens_breakdown: 17164 / 105872 / 123036 (visible / thinking / total)
"""


def test_names_map_to_stage_and_unit():
    cases = {
        "002-01-correction-0001-attempt0.md": ("correction", "0001"),
        "005-01-correction-0002-a-attempt1.md": ("correction", "0002"),
        "001-speaker_judge-0003-attempt0.md": ("speaker_judge", "0003"),
        "001-prepare-t1-attempt0.md": ("prepare", "t1"),
        "003-proofread-0001-attempt0.md": ("proofread", "0001"),
        "004-speaker_judge-0002-attempt0-patch.md": ("speaker_judge", "0002"),
        "006-01-correction-0003-query-attempt0.md": ("correction", "0003"),
        "001-prepare-t1-c02-attempt0.md": ("prepare", "t1"),
        "009-knowledge-update-chunk01-attempt0.md": ("knowledge", "chunk01"),
    }
    for name, (stage, unit) in cases.items():
        match = usage._NAME.match(name)
        assert match and match.group("stage") == stage and match.group("unit").split("-")[0] == unit, name
    for name in ("003-01-fast-0001-attempt0.md", "002-research-0001.md"):
        match = usage._NAME.match(name)
        assert not match or match.group("stage") not in usage._STAGE, name


def test_agent_and_api_records_parse(tmp_path):
    agent = tmp_path / "002-01-correction-0001-attempt0.md"
    agent.write_text(AGENT_CALL, encoding="utf-8")
    call = usage.read_call(agent)
    assert (call["channel"], call["model"], call["uncached"], call["cached"], call["thinking"], call["csv"]) == (
        "agy", "gemini-4-hydrogen", 56467, 55554, 18647, 6940)
    api = tmp_path / "001-speaker_judge-0001-attempt0.md"
    api.write_text(API_CALL, encoding="utf-8")
    call = usage.read_call(api)
    assert (call["channel"], call["model"], call["cache_write"], call["stage"]) == (
        "anthropic", "claude-opus-5-5", 173233, "judge")


def test_estimate_sums_stages_and_prices_tokens():
    entry = {"units": 5, "subtitle_tokens": [4000, 6000, 8000], **{name: [0, value, 0] for name, value in
             dict(uncached=40000, cached=64000, cache_write=0, visible=8000, thinking=16000).items()}}
    prepare = {"units": 5, "subtitle_tokens": [10000, 16000, 32000], **{name: [0, value, 0] for name, value in
               dict(uncached=90000, cached=80000, cache_write=0, visible=6000, thinking=7000).items()}}
    table = {"correction|single|gemini-4-hydrogen|agy|*": entry, "prepare||gemini-4-hydrogen|agy|*": prepare}
    lines, total, weighted, usd = usage.estimate(
        table, windows=[8000, 8000], mode="single", proofread=False, inline=False, knowledge="read",
        search="local", model="gemini-4-hydrogen", channel="agy", price=usage.HYDROGEN_PRICE)
    assert total["uncached"] == 90000 + 2 * 40000
    output = 6000 + 7000 + 2 * 24000
    assert weighted == round(total["uncached"] + total["cached"] * 0.05 + output * 5)
    assert usd == round((total["uncached"] * 1.5 + total["cached"] * 0.075 + output * 7.5) / 1e6, 3)


def _entry(units=5, median=1000, subtitle=None):
    entry = {"units": units, **{name: [0, median, 0] for name in usage.FIELDS}}
    if subtitle:
        entry["subtitle_tokens"] = subtitle
    return entry


def test_lookup_prefers_own_shape_then_same_model_proxy_then_pooled():
    table = {"correction|single|m|agy|*": _entry(), "correction|tracked+inline|*|*|*": _entry()}
    key, _entry_, factor = usage._lookup(table, "correction", "tracked+inline", "m", "agy", "kb=read,search=local")
    assert key.startswith("correction|single|m|agy|*") and "PROXY" in key and abs(factor - 1.2 * 1.15) < 1e-9
    table["correction|tracked|m|agy|kb=read,search=local"] = _entry()
    key, _entry_, factor = usage._lookup(table, "correction", "tracked+inline", "m", "agy", "kb=read,search=local")
    assert key.startswith("correction|tracked|m|agy|kb=read") and factor == 1.2
    key, _entry_, factor = usage._lookup(table, "correction", "tracked+inline", "other", "agy", "kb=read,search=local")
    assert "POOLED over models and channels" in key and factor == 1.0


def test_size_scales_only_past_the_largest_fitted_unit():
    entry = _entry(median=1000, subtitle=[4000, 6000, 8000])
    assert usage._scaled(entry, 2000)["uncached"] == usage._scaled(entry, 8000)["uncached"] == 1000
    assert usage._scaled(entry, 16000)["uncached"] == 2000


def _write_task(task, mode, calls, grant=None):
    (task / "exchanges").mkdir(parents=True)
    (task / "correction-mode.json").write_text(json.dumps({"mode": mode, "inline_proofread": False}), encoding="utf-8")
    if grant:
        (task / "task-artifacts.jsonl").write_text(
            json.dumps({"kind": "task_graph", "payload": {"grant": grant}}) + "\n", encoding="utf-8")
    for name, text in calls.items():
        (task / "exchanges" / name).write_text(text, encoding="utf-8")


def test_collect_sums_a_window_drops_whole_duplicates_and_reads_facts(tmp_path):
    retry = AGENT_CALL.replace("2026-11-20T11:13:30", "2026-11-20T11:20:00")
    calls = {"002-01-correction-0001-attempt0.md": AGENT_CALL, "003-01-correction-0001-attempt1.md": retry}
    _write_task(tmp_path / "a", "single", calls, grant={"knowledge": "read", "search": "local"})
    _write_task(tmp_path / "copy", "single", calls)  # a copied task directory: the same calls again
    _write_task(tmp_path / "resumed", "single", {"002-01-correction-0001-attempt0.md": AGENT_CALL,
                                                 "004-01-correction-0001-attempt2.md": retry.replace("11:20", "12:00")})
    rows = usage.collect([tmp_path])
    assert sorted(row["calls"] for row in rows) == [2, 2]  # the copy is dropped, the resumed window kept whole
    first = next(row for row in rows if row["knowledge"])
    assert (first["uncached"], first["knowledge"], first["search"], usage._variant(first)) == (
        2 * 56467, "read", "local", "single")


def test_the_prompt_used_marks_the_shape_whatever_the_mode_file_says(tmp_path):
    tracked = AGENT_CALL.replace("- thinking_level", "- prompt_version: zh-subtitle-correction-tracked-v2\n- thinking_level")
    grouped = AGENT_CALL.replace("11:13", "11:14") + "turn 列：换人、可并或空\n"
    _write_task(tmp_path / "t", "single", {"002-01-correction-0001-attempt0.md": tracked})
    # pass 1 reused from elsewhere: no judge record, still grouped; a window that fell back whole is single
    _write_task(tmp_path / "g", "three-pass", {"002-01-correction-0001-attempt0.md": grouped,
                                               "003-01-correction-0002-attempt0.md": AGENT_CALL.replace("11:13", "11:16")})
    shapes = [usage._variant(row) for row in usage.collect([tmp_path]) if row["stage"] == "correction"]
    assert sorted(shapes) == ["grouped", "single", "tracked"]


def test_plan_windows_come_from_each_windows_budget(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"correction_windows": [{"budget": {"subtitle_input_tokens": 9000}},
                                                       {"budget": {"subtitle_input_tokens": 4000}}]}), encoding="utf-8")
    assert usage._windows(Namespace(plan=str(plan))) == [9000, 4000]
    assert usage._windows(Namespace(plan=None, subtitle_tokens=None, minutes=30, tokens_per_minute=500)) == [7500, 7500]
