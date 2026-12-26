"""Read one finished source's files into the telemetry schema (plan「收什么（schema v1）」).

Pure readers over what the run already wrote: the LLM task's `task-artifacts.jsonl` and the JSON files beside it,
the speech pipeline's `<stem>-metadata.json` (with the `-aligned.json` and `-diar.json` next to it), an SRT, and
the parsed `config.toml`. Every value is picked by name from a whitelist -- records carry prompts, answers,
subtitles, paths, URLs and key names, and none of that is ever copied through -- and every name a user chose is
passed through `deid`.

Nothing here raises: a reader that fails returns what it had, a field it cannot read is left out (never None or
empty). Standard library at the top; the few finesub helpers (`token_books`' counting rules, the settings
registry) are imported inside the functions that use them, and none of them loads torch, CTranslate2 or the
LLM client.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import math
import re
from statistics import median
from typing import Any, Callable, Iterable, Iterator, Mapping

from .deid import CODE, fold_name

# File names, as the writers name them (`test_telemetry_collect` checks them against the writers' constants:
# importing those would load the LLM layer here).
TASK_ARTIFACTS = "task-artifacts.jsonl"  # knowledge.base.TASK_ARTIFACT_FILENAME
RESOLVED_SWITCHES = "resolved-switches.json"  # finesub_bootstrap.artifacts.RESOLVED_SWITCHES_FILENAME
CORRECTION_MODE = "correction-mode.json"  # llm.correction_mode.MODE_FILENAME
AGENT_SESSION_USAGE = "agent-session-usage.json"  # llm.exchange_metadata.AGENT_SESSION_USAGE_FILENAME
WINDOW_LEDGER = "correction-windows.jsonl"  # llm.correction_mode.WINDOW_CACHE_FILENAME

#: A key a record names a field or a code-defined group with (a stage, a token component).
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
#: Keys never read from a generic block, whatever their value looks like.
_NEVER = frozenset({"path", "file", "filename", "source", "url", "urls", "dir", "directory", "text", "query",
                    "key", "key_id", "api_key_label", "api_key_name", "label", "name", "title", "error", "reason",
                    "message", "note", "notes", "why", "prompt", "content", "model"})


# ------------------------------------------------------------------ small readers


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    try:
        handle = Path(path).open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue  # a torn last line of a run that died
            if isinstance(value, dict):
                yield value


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return _utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
    except ValueError:
        return None


def _written_since(path: Path, since: datetime) -> bool:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc) >= since
    except (OSError, ValueError, OverflowError):
        return False


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(value)


def _num(value: Any, digits: int = 3) -> float | None:
    # Not NaN nor an infinity: neither is JSON, and the collector would refuse the whole record.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _code(value: Any) -> str | None:
    return value if isinstance(value, str) and CODE.match(value) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _seq(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _put(target: dict[str, Any], key: str, value: Any) -> None:
    """Set ``key`` unless ``value`` is empty: records carry no None, "", {} or []."""
    if value is None or value == "" or value == {} or value == []:
        return
    target[key] = value


def _counts(counter: Counter) -> dict[str, int]:
    return {str(key): int(count) for key, count in sorted(counter.items(), key=lambda item: str(item[0])) if count}


#: The string fields of the counter blocks `_scalars` reads that are enums by construction.
_SCALAR_CODES = frozenset({"device", "mode", "status", "backend", "stopped_at"})


def _scalars(block: Any, depth: int = 1) -> dict[str, Any]:
    """The numbers and flags of a code-written block (a sub-mechanism's counters), nested ``depth`` deep.

    Not a field list, so a counter added later ships without a change here; for that reason a string ships only
    under a key named in `_SCALAR_CODES` (a one-word string can still be a file stem or a name)."""
    out: dict[str, Any] = {}
    for key, value in _map(block).items():
        if not isinstance(key, str) or not _KEY.match(key) or key.lower() in _NEVER:
            continue
        if isinstance(value, bool):
            out[key] = value
        elif isinstance(value, int):
            out[key] = value
        elif isinstance(value, float):
            _put(out, key, _num(value, 4))
        elif isinstance(value, str) and key in _SCALAR_CODES:
            _put(out, key, _code(value))
        elif isinstance(value, Mapping) and depth > 0:
            _put(out, key, _scalars(value, depth - 1))
    return out


def _safe(target: dict[str, Any], key: str, reader: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    try:
        _put(target, key, reader(*args, **kwargs))
    except Exception:  # noqa: BLE001 - one part we cannot read leaves the others
        pass


def _payloads(records: Iterable[Mapping[str, Any]], kind: str) -> list[Mapping[str, Any]]:
    return [_map(record.get("payload")) for record in records if record.get("kind") == kind]


def _last(records: Iterable[Mapping[str, Any]], kind: str) -> Mapping[str, Any]:
    found = _payloads(records, kind)
    return found[-1] if found else {}


_DIGITS = re.compile(r"(\d+)")


def _window_of(payload: Mapping[str, Any]) -> tuple[int | None, bool]:
    """(window number, is a half) of a call: from its chunk id (`0003`, `0003-b`) or its call name
    (`speaker_judge-0001.2-attempt0`)."""
    chunk = str(payload.get("chunk_id") or "")
    name = chunk or str(payload.get("call") or "")
    found = _DIGITS.search(name)
    half = bool(re.search(r"-[ab]$", chunk)) or str(_map(payload.get("window")).get("boundary_reason") or "") in (
        "split_retry_first_half", "split_retry_second_half")
    return (int(found.group(1)) if found else None), half


# ------------------------------------------------------------------ LLM


def llm_section(
    task_artifact_dir: str | Path,
    *,
    since: datetime,
    chat_condensed_json: str | Path | None = None,
    side_tracks_json: str | Path | None = None,
) -> dict[str, Any]:
    """The LLM part of one source's record: what this run did in the task's artifact directory.

    "This run" is every `task-artifacts.jsonl` record created at or after ``since`` (the run's start, UTC) -- a
    resumed task reports only what it spent this time, a record without a readable ``created_at`` is skipped --
    and a side file written since then (by its mtime). `correction-mode.json` is the exception: written once per
    task and kept on resume, it is read whenever this run left any record, since the resumed run follows it.
    """

    out: dict[str, Any] = {}
    try:
        root = Path(task_artifact_dir)
        start = _utc(since)
        records = []
        for record in _iter_jsonl(root / TASK_ARTIFACTS):
            created = _parse_time(record.get("created_at"))
            if created is not None and created >= start:
                records.append(record)
        _safe(out, "settings", _llm_settings, root, records, start)
        if records and side_tracks_json is not None:
            _safe(out.setdefault("settings", {}), "side_track_kinds", _side_track_kinds, Path(side_tracks_json))
            if not out["settings"]:
                del out["settings"]
        _safe(out, "results", _llm_results, root, records, start, chat_condensed_json)
        _safe(out, "problems", _llm_problems, records)
        _safe(out, "calls", _llm_calls, root, records)
        _safe(out, "agent_sessions", _agent_sessions, root, start)
    except Exception:  # noqa: BLE001
        pass
    return out


# ---- settings

_SWITCHES = ("media", "retrieval", "difficulty", "continuity", "knowledge")


def _llm_settings(root: Path, records: list[dict[str, Any]], since: datetime) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if _written_since(root / RESOLVED_SWITCHES, since):
        resolved = _read_json(root / RESOLVED_SWITCHES)
        values = _map(resolved.get("switches"))
        for key in _SWITCHES:
            _put(out, key, _code(values.get(key)))
        _put(out, "parallel_windows", _int(values.get("parallel_windows")))
        sources: dict[str, str] = {}
        for key, source in _map(resolved.get("sources")).items():
            if key in _SWITCHES or key == "parallel_windows":
                text = str(source or "")
                _put(sources, key, "preset" if text.startswith("preset:") else _code(text))
        _put(out, "switch_sources", sources)
        preset = resolved.get("active_preset")
        if isinstance(preset, str) and preset:
            out["preset"] = fold_name(preset)
            _put(out, "preset_kind", _preset_kind(preset))
    if records or _written_since(root / CORRECTION_MODE, since):
        mode = _read_json(root / CORRECTION_MODE)
        _put(out, "mode", _code(mode.get("mode")))
        _put(out, "pass3", _bool(mode.get("proofread")))
        _put(out, "inline_proofread", _bool(mode.get("inline_proofread")))
        _put(out, "correct_only", _bool(mode.get("correct_only")))
        _put(out, "speaker_judge", _code(mode.get("speaker_judge")))
        _put(out, "length_scale", _num(mode.get("length_scale")))
        _put(out, "length_scale_source", _code(mode.get("length_scale_source")))
        _put(out, "source_language", _code(mode.get("source_language")))
        _put(out, "side_tracks", _bool(mode.get("side_tracks")))
    graph = _last(records, "task_graph")
    _put(out, "strategy", _code(graph.get("strategy")))
    _put(out, "strategy_source", _code(graph.get("strategy_source")))
    _put(out, "executed_by", _code(graph.get("executed_by")))
    grant = _map(graph.get("grant"))
    _put(out, "grant", {key: value for key, value in (
        ("knowledge", _code(grant.get("knowledge"))), ("search", _code(grant.get("search"))),
        ("style", _bool(grant.get("style")))) if value is not None})
    fast = _last(records, "fast_decision")
    _put(out, "fast", _bool(fast.get("enabled")) if fast else _bool(graph.get("fast")))
    _put(out, "fast_mode", _code(fast.get("mode")))
    style = _last(records, "style_selection")
    if style:
        # Never the style's name (`key`): only how it was chosen and whether one was.
        out["style_mode"] = "auto" if style.get("intent") == "auto" else "named"
        _put(out, "style_outcome", _code(style.get("outcome")))
    for payload in _payloads(records, "token_distribution_report"):
        for row in _seq(payload.get("rows")):
            scale = _num(_map(_map(row).get("output_budget")).get("output_scale"))
            if scale is not None:
                out.setdefault("output_scale", scale)
    policies: Counter = Counter()
    transports: Counter = Counter()
    native = high_video = downgraded = 0
    counters: Counter = Counter()
    ratios: list[float] = []
    for record in records:
        payload = _map(record.get("payload"))
        route = _map(payload.get("route_decision")) if _counted_call(record) else {}
        if route:
            policy = route.get("policy_id")
            if isinstance(policy, str) and policy:
                policies[fold_name(policy)] += 1
            native += route.get("native_search") is True
            candidates = [_map(candidate) for candidate in _seq(route.get("candidates"))]
            # Set on the candidate a call was sent to (`client`), not on the decision; counted once per call.
            high_video += any(c.get("video_resolution_tier") == "high_only" for c in candidates)
            downgraded += any(bool(c.get("media_downgrade")) for c in candidates)
            for candidate in candidates:
                candidate = _map(candidate)
                if candidate.get("outcome") == "success":
                    _code_count(transports, candidate.get("agent_transport"))
                ratio = _num(_map(candidate.get("estimate_calibration")).get("ratio"), 4)
                if ratio:
                    ratios.append(ratio)
        _code_count(counters, _map(_map(payload.get("window")).get("budget")).get("token_counter"))
    if policies:
        out["execution_policy"] = policies.most_common(1)[0][0]
    _put(out, "agent_transport", _counts(transports))
    _put(out, "native_search", True if native else None)
    _put(out, "video_high_resolution_calls", high_video or None)
    _put(out, "media_downgraded_calls", downgraded or None)
    if counters:
        out["token_counter"] = counters.most_common(1)[0][0]
    if ratios:
        out["calibration"] = {"samples": len(ratios), "median_ratio": round(median(ratios), 3)}
    _put(out, "subtitle_tokens", _int(fast.get("subtitle_input_tokens")))
    providers = sorted({fold_name(item.get("provider")) for item in _search_items(records)
                        if isinstance(item.get("provider"), str) and item.get("provider")})
    _put(out, "search_providers", providers)
    return out


def _version(value: Any) -> str | None:
    """A prompt version as text (`zh-subtitle-correction-csv-v136`, or a bare number); `_code` decides if it ships."""
    return str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) else None


def _code_count(counter: Counter, value: Any) -> None:
    code = _code(value)
    if code:
        counter[code] += 1


def _preset_kind(preset: str) -> str | None:
    """`builtin` when the packaged routes declare the preset (a user may override one), else `custom`."""
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python 3.10
            import tomli as tomllib  # type: ignore[no-redef]
        packaged = Path(__file__).resolve().parent.parent / "llm" / "routing" / "model_routes.toml"
        presets = tomllib.loads(packaged.read_text(encoding="utf-8")).get("presets") or {}
    except Exception:  # noqa: BLE001
        return None
    return "builtin" if preset in presets else "custom"


#: A side track's fields that ship, each as one of a fixed set (`llm.side_tracks.tracks`: `KIND_*`, `AUDIO_*`, the
#: default source) or `other`: `source` and the language are whatever the user typed, a person's handle included.
_SIDE_TRACK_VALUES = {"kind": frozenset({"media", "chat"}), "audio": frozenset({"present", "absent", "partial"}),
                      "source": frozenset({"user"})}
#: A language with at most a region (`zh-TW`, `es-419`) or a script (`zh-Hans`): a longer subtag could be any word.
_LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-([A-Z]{2}|[0-9]{3}|[A-Z][a-z]{3}))?$")


def _side_track_kinds(path: Path) -> list[dict[str, Any]]:
    """Each side track the task carries (`<stem>-side-tracks.json`, `llm.side_tracks.tracks`): its kind, where it
    came from, whether its sound is in the recording, its language and how many items it holds; never its label,
    reliability note or items, and never a source or language the user wrote in words of their own."""
    tracks = []
    for track in _seq(_read_json(path).get("tracks"))[:20]:
        track = _map(track)
        entry: dict[str, Any] = {}
        for key, known in _SIDE_TRACK_VALUES.items():
            value = track.get(key)
            if isinstance(value, str) and value:
                entry[key] = value if value in known else "other"
        language = track.get("language")
        if isinstance(language, str) and language:
            entry["language"] = language if _LANGUAGE_CODE.match(language) else "other"
        _put(entry, "items", len(_seq(track.get("items"))) or None)
        if entry:
            tracks.append(entry)
    return tracks


def _search_items(records: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for record in records:
        if record.get("kind") in ("research_search_results", "correction_search_results"):
            for item in _seq(_map(record.get("payload")).get("executed")):
                if isinstance(item, Mapping):
                    yield item


def _extract_items(records: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for payload in _payloads(records, "api_call"):
        if payload.get("category") == "web_extract":
            for item in _seq(payload.get("executed")):
                if isinstance(item, Mapping):
                    yield item


# ---- results


def _llm_results(root: Path, records: list[dict[str, Any]], since: datetime,
                 chat_condensed_json: str | Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _safe(out, "correction", _correction_results, root, records)
    _safe(out, "inline_proofread", _inline_proofread_results, records)
    _safe(out, "pass3", _pass3_results, records)
    _safe(out, "speaker_judge", _speaker_judge_results, records)
    _safe(out, "search", _search_results, records)
    _safe(out, "content_filter", _content_filter_results, records)
    _safe(out, "knowledge", _knowledge_results, records)
    _safe(out, "postprocess", _postprocess_results, records)
    if chat_condensed_json is not None and _written_since(Path(chat_condensed_json), since):
        condensed = _read_json(Path(chat_condensed_json))
        _put(out, "chat_condense", {key: value for key, value in (
            ("route", _code(condensed.get("route"))), ("complete", _bool(condensed.get("complete"))),
            ("buckets", len(_seq(condensed.get("buckets"))) or None)) if value is not None})
    return out


def _correction_results(root: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    responses = _payloads(records, "correction_window_response")
    accepted = [payload for payload in responses if payload.get("validation_ok") is True]
    answered = {str(payload.get("chunk_id")) for payload in accepted if payload.get("chunk_id")}
    _put(out, "windows_answered", len(answered) or None)
    _put(out, "windows_reused", len(_payloads(records, "correction_window_cached")) or None)
    retries: Counter = Counter()
    for payload in _payloads(records, "correction_window_retry"):
        _code_count(retries, payload.get("reason"))
    _put(out, "retries", _counts(retries))
    _put(out, "voided_rows", sum(_int(payload.get("voided_rows")) or 0 for payload in accepted) or None)
    penalties = [_map(payload.get("pacing_score")) for payload in accepted if _map(payload.get("pacing_score"))]
    if penalties:
        values = [value for value in (_num(score.get("normalized_penalty"), 4) for score in penalties)
                  if value is not None]
        pacing: dict[str, Any] = {"windows": len(penalties),
                                  "passed": sum(score.get("passed") is True for score in penalties)}
        if values:
            pacing["mean_penalty"] = round(sum(values) / len(values), 4)
        for key in ("critical_rows", "severe_rows", "minor_rows"):
            _put(pacing, key, sum(_int(score.get(key)) or 0 for score in penalties) or None)
        out["pacing"] = pacing
    _put(out, "context_truncated", len(_payloads(records, "window_context_truncated")) or None)
    plans = _payloads(records, "window_plan_report")
    _put(out, "replans", sum(_int(plan.get("replan_attempts")) or 0 for plan in plans) or None)
    _put(out, "refit_splits", sum(len(_seq(plan.get("splits"))) for plan in _payloads(records, "window_refit_report"))
         or None)
    mode = _last(records, "correction_mode")
    if mode:
        passes: dict[str, Any] = {}
        _put(passes, "shape", _code(mode.get("shape")))
        for key in ("windows", "joined", "dropped"):
            _put(passes, key, _int(mode.get(key)))
        _put(passes, "without_pass1", len(_seq(mode.get("without_pass1"))) or None)
        _put(passes, "skipped", len(_seq(mode.get("skipped"))) or None)
        _put(passes, "refused", {str(key): count for key, count in _map(mode.get("refused")).items()
                                 if _code(key) and _int(count)})
        _put(out, "three_pass", passes)
    _put(out, "ledger", _ledger_results(root, answered))
    return out


#: A committed window's `edits` (`correction.attempts._edit_counts`): rows written, rows merging several lines,
#: one-line rows whose text changed, original lines no row carries.
_EDIT_COUNTS = ("rows", "merged_rows", "edited_rows", "dropped_lines")


def _ledger_results(root: Path, chunks: set[str]) -> dict[str, Any]:
    """What the window ledger says about the windows this run answered: the prompt shape (variant) and version,
    degeneration redos and their signs. The ledger has no times, so it is joined on this run's chunk ids."""
    latest = _ledger(root, chunks)
    if not latest:
        return {}
    variants: Counter = Counter()
    versions: Counter = Counter()
    redo_signals: Counter = Counter()
    redo_chosen: Counter = Counter()
    degeneration: Counter = Counter()
    out: dict[str, Any] = {}
    spk_unchecked = shift = over_cap = turn_violations = pass1_missing = 0
    edits: Counter = Counter()
    for record in latest.values():
        for key, value in _map(record.get("edits")).items():
            if key in _EDIT_COUNTS and _int(value):
                edits[key] += _int(value)
        _code_count(variants, record.get("variant"))
        _code_count(versions, _version(record.get("prompt_version")))
        redo = _map(record.get("redo"))
        if redo:
            for signal in _seq(redo.get("signals")):
                _code_count(redo_signals, signal)
            _code_count(redo_chosen, redo.get("chosen"))
        for signal in _seq(_map(record.get("degeneration")).get("signals")):
            _code_count(degeneration, signal)
        spk_unchecked += record.get("spk_unchecked") is True
        shift += bool(record.get("translation_shift"))
        over_cap += len(_seq(record.get("over_cap_rows")))
        turn_violations += len(_seq(record.get("turn_violations")))
        pass1_missing += record.get("pass1") == "missing"
    _put(out, "variants", _counts(variants))
    _put(out, "edits", {key: edits[key] for key in _EDIT_COUNTS if edits[key]})
    _put(out, "prompt_versions", _counts(versions))
    redo: dict[str, Any] = {}
    _put(redo, "windows", sum(redo_chosen.values()) or None)
    _put(redo, "signals", _counts(redo_signals))
    _put(redo, "chosen", _counts(redo_chosen))
    _put(out, "redo", redo)
    _put(out, "degeneration_signals", _counts(degeneration))
    for key, value in (("spk_unchecked", spk_unchecked), ("translation_shift", shift),
                       ("over_cap_rows", over_cap), ("turn_violations", turn_violations),
                       ("pass1_missing", pass1_missing)):
        _put(out, key, value or None)
    return out


def _inline_proofread_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    turns = _payloads(records, "correction_window_proofread")
    if not turns:
        return {}
    statuses: Counter = Counter()
    for turn in turns:
        _code_count(statuses, turn.get("status"))
    out: dict[str, Any] = {"windows": len(turns)}
    _put(out, "status", _counts(statuses))
    _put(out, "changes", sum(len(_seq(turn.get("changes"))) for turn in turns) or None)
    _put(out, "flagged", sum(len(_seq(turn.get("flagged"))) for turn in turns) or None)
    _put(out, "rounds", sum(len(_seq(turn.get("rounds"))) for turn in turns) or None)
    fallback: Counter = Counter(_code(code) or "other" for turn in turns for code in _seq(turn.get("error_codes")))
    _put(out, "fallback_codes", _counts(fallback))
    return out


def _pass3_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    report = _last(records, "proofread")
    if not report:
        return {}
    out: dict[str, Any] = {}
    _put(out, "status", _code(report.get("status")))
    for key in ("windows", "reused"):
        _put(out, key, _int(report.get(key)))
    _put(out, "failed", len(_seq(report.get("failed"))) or None)
    _put(out, "stopped", True if report.get("stopped") else None)
    _put(out, "did_not_run", True if report.get("error") else None)
    categories: Counter = Counter()
    for change in _seq(report.get("changes")):
        category = _map(change).get("category")
        categories[str(category) if _int(category) is not None or _code(category) else "other"] += 1
    _put(out, "changes", _counts(categories))
    return out


_JUDGE_COUNTS = ("windows", "judged", "reused", "failed", "pending", "moved", "abstained", "spk_unchecked", "cut",
                 "fills", "inserts", "deferred", "line_merges", "cue_splits", "merges_unread")
#: why the judge's merge step set a merge aside (`speaker_judge.merge_step`'s fixed reasons), as shipped codes
_MERGE_REFUSALS = {"names no judged row": "no_row", "adjacent or too far": "too_far", "hole": "hole",
                   "a dropped row": "dropped", "a row cut or filled": "edited", "media and live": "media_live",
                   "one line in two merges": "two_merges", "too long": "too_long"}


def _speaker_judge_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    report = _last(records, "speaker_judge_report")
    if not report:
        return {}
    out: dict[str, Any] = {}
    for key in _JUDGE_COUNTS:
        _put(out, key, _int(report.get(key)))
    _put(out, "acts", {key: _int(value) for key, value in _map(report.get("acts")).items()
                       if _code(key) and _int(value) is not None})
    _put(out, "new_tracks", len(_seq(report.get("new_tracks"))) or None)
    refused: Counter = Counter()
    for why, count in _map(report.get("merges_refused")).items():
        if _int(count):
            refused[_MERGE_REFUSALS.get(why, "other")] += _int(count)
    _put(out, "merges_refused", _counts(refused))
    _put(out, "dropped_rows", len(_seq(report.get("dropped"))) or None)
    _put(out, "without_pass1", len(_seq(report.get("without_pass1"))) or None)
    _put(out, "shape", _code(report.get("shape")))
    _put(out, "route", _code(report.get("route")))
    _put(out, "skipped", True if report.get("skipped") else None)
    _put(out, "stopped", True if report.get("stopped") else None)
    return out


def _search_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, items in (("search", list(_search_items(records))), ("extract", list(_extract_items(records)))):
        if not items:
            continue
        providers: Counter = Counter()
        for item in items:
            provider = item.get("provider")
            providers[fold_name(provider) if isinstance(provider, str) and provider else "error"] += 1
        block: dict[str, Any] = {"count": len(items), "providers": _counts(providers)}
        _put(block, "failed", sum(bool(item.get("error")) for item in items) or None)
        _put(block, "fallbacks", sum(len(_seq(item.get("fallbacks"))) for item in items) or None)
        if name == "search":
            _put(block, "answered", sum(item.get("has_answer") is True for item in items) or None)
        out[name] = block
    native = sum(_map(_map(record.get("payload")).get("route_decision")).get("native_search") is True
                 for record in records if _counted_call(record))
    _put(out, "native_search_calls", native or None)
    return out


def _content_filter_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    ladders = _payloads(records, "content_filter_ladder")
    switches = _payloads(records, "content_filter_model_switch")
    blacklisted = _payloads(records, "content_filter_blacklist")
    if not (ladders or switches or blacklisted):
        return {}
    out: dict[str, Any] = {}
    levels = [level for level in (_int(item.get("level")) for item in ladders) if level is not None]
    if ladders:
        stages: Counter = Counter()
        for item in ladders:
            _code_count(stages, item.get("stage"))
        out["ladders"] = len(ladders)
        _put(out, "max_level", max(levels) if levels else None)
        _put(out, "dropped_units", sum(len(_seq(item.get("dropped_units"))) for item in ladders) or None)
        _put(out, "stages", _counts(stages))
    _put(out, "model_switches", len(switches) or None)
    _put(out, "blacklisted_units", len(blacklisted) or None)
    return out


def _knowledge_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    reports = [_map(item.get("knowledge_report")) for item in _payloads(records, "knowledge_update_apply_report")]
    if reports:
        update: dict[str, Any] = {"chunks": len(reports)}
        for key in ("applied", "skipped", "conflicts"):
            _put(update, key, sum(len(_seq(report.get(key))) for report in reports) or None)
        _put(update, "rolled_back", sum(report.get("rolled_back") is True for report in reports) or None)
        _put(update, "committed", sum(report.get("committed") is True for report in reports) or None)
        out["update"] = update
    check = _last(records, "kb_name_check")
    if check:
        block: dict[str, Any] = {}
        _put(block, "route", _code(check.get("route")))
        _put(block, "lines", _int(check.get("lines")))
        batches = [_map(batch) for batch in _seq(check.get("batches")) if isinstance(batch, Mapping)]
        _put(block, "batches", len(batches) or None)
        statuses: Counter = Counter()
        search: Counter = Counter()
        for batch in batches:
            _code_count(statuses, batch.get("status"))
            local = _map(batch.get("search"))
            for key in ("pages", "pages_failed", "queries", "queries_failed", "queries_dropped"):
                search[key] += _int(local.get(key)) or 0
            search["no_material"] += len(_seq(local.get("no_material")))
        _put(block, "batch_status", _counts(statuses))
        _put(block, "local_search", _counts(search))
        _put(block, "dropped", {str(key): _int(value) for key, value in _map(check.get("dropped")).items()
                                if _code(key) and _int(value)})
        _put(block, "unfinished", True if (check.get("skipped") or check.get("failed")) else None)
        out["name_check"] = block
    injected = _payloads(records, "knowledge_preinjection")
    if injected:
        block = {"calls": len(injected)}
        _put(block, "entries", sum(len(_seq(item.get("included"))) for item in injected) or None)
        _put(block, "tokens", sum(_int(item.get("tokens")) or 0 for item in injected) or None)
        _put(block, "truncated", sum(len(_seq(item.get("truncated"))) for item in injected) or None)
        _put(block, "dropped", sum(len(_seq(item.get("dropped"))) for item in injected) or None)
        out["preinjection"] = block
    return out


_POSTPROCESS_COUNTS = ("segment_count", "overlaps_fixed", "duration_extended", "flash_extended",
                       "min_display_extended", "punctuation_replacements", "trimmed_lines")


def _postprocess_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    report = _map(_last(records, "final_srt").get("postprocess"))
    if not report:
        return {}
    out: dict[str, Any] = {}
    profile = report.get("profile")
    _put(out, "profile", _int(profile) if _int(profile) is not None else _code(profile))
    _put(out, "applied_profiles", [str(item) for item in _seq(report.get("applied_profiles"))
                                   if _int(item) is not None or _code(item)])
    for key in _POSTPROCESS_COUNTS:
        _put(out, key, _int(report.get(key)))
    _put(out, "squeezed_cues", len(_seq(report.get("squeezed_cues"))) or None)  # cue numbers; only their count
    _put(out, "t2s_converted", _bool(report.get("t2s_converted")))
    return out


# ---- problems


def _llm_problems(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    failure_kinds: Counter = Counter()
    errors: Counter = Counter()
    ip_risk = file_403 = fallbacks = 0
    validation: dict[str, dict[str, Any]] = {}
    for record in records:
        kind = str(record.get("kind") or "")
        payload = _map(record.get("payload"))
        route = _map(payload.get("route_decision")) if _counted_call(record) else {}
        for candidate in _seq(route.get("candidates")):
            _code_count(failure_kinds, _map(candidate).get("failure_kind"))
        fallbacks += payload.get("fallback_used") is True and _counted_call(record)
        if kind.endswith("_call_error") or "error_type" in payload:
            error_type = str(payload.get("error_type") or "")
            # The message is read only to classify, as the task report does; it is never shipped.
            text = str(payload.get("error") or "")
            if error_type:
                errors[_error_name(payload)] += 1
            if "LLMIPRiskError" in error_type or "IP risk warning" in text:
                ip_risk += 1
            if (kind == "correction_window_call_error" and ("403" in text or "PERMISSION_DENIED" in text)
                    and "file" in text.lower()):
                file_403 += 1
        stage = _stage_of(kind)
        codes: Counter = Counter()
        for block in _blocks_with_codes(payload):
            for code in _seq(block.get("validation_error_codes")):
                codes[_code(code) or "other"] += 1
        failed = payload.get("validation_ok") is False
        if codes or failed:
            entry = validation.setdefault(stage, {"failed": 0, "codes": Counter()})
            entry["failed"] += 1
            entry["codes"].update(codes)
    _put(out, "failure_kinds", _counts(failure_kinds))
    _put(out, "call_errors", _counts(errors))
    _put(out, "ip_risk", ip_risk or None)
    _put(out, "gemini_file_403", file_403 or None)
    _put(out, "fallbacks", fallbacks or None)
    _put(out, "validation", {stage: {key: value for key, value in (
        ("failed", entry["failed"]), ("codes", _counts(entry["codes"]))) if value}
        for stage, entry in sorted(validation.items())})
    _put(out, "format_retries", len(_payloads(records, "correction_query_format_retry")) or None)
    _put(out, "checkpoint_invalid", len(_payloads(records, "session_checkpoint_invalid")) or None)
    return out


def _error_name(payload: Mapping[str, Any]) -> str:
    """A failed call's exception as shipped: by `deid.exception_name` when the record names its module
    (`token_books.append_call_error`), so a third-party class ships as its package; else the bare class name."""

    module = payload.get("error_module")
    if isinstance(module, str) and module:
        from .deid import exception_name

        return exception_name(str(payload.get("error_type") or ""), module)
    return _class_name(str(payload.get("error_type") or ""))


def _class_name(name: str) -> str:
    """An error class name as recorded (no module there): kept when it is a plain identifier."""
    name = name.strip().rsplit(".", 1)[-1]
    return name if re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$", name) else "other"


def _stage_of(kind: str) -> str:
    """A record kind without its outcome suffix: `correction_window`, `proofread`, `speaker_judge`, ..."""
    for suffix in ("_call_error", "_response", "_retry", "_report", "_validation"):
        if kind.endswith(suffix):
            kind = kind[: -len(suffix)]
            break
    return kind if CODE.match(kind or "-") else "other"


def _blocks_with_codes(payload: Any, depth: int = 0) -> Iterator[Mapping[str, Any]]:
    """Every mapping in a payload that carries `validation_error_codes` (`append_task_artifact` adds them beside
    each `validation_errors`, at any depth)."""
    if depth > 5:
        return
    if isinstance(payload, Mapping):
        if isinstance(payload.get("validation_error_codes"), list):
            yield payload
        for value in payload.values():
            if isinstance(value, (Mapping, list)):
                yield from _blocks_with_codes(value, depth + 1)
    elif isinstance(payload, list):
        for value in payload:
            if isinstance(value, (Mapping, list)):
                yield from _blocks_with_codes(value, depth + 1)


# ---- calls

_USAGE_NAMES = (
    ("uncached_input_tokens", "uncached_in"),
    ("cached_input_tokens", "cache_read"),
    ("cache_write_input_tokens", "cache_write"),
    ("total_input_tokens", "input"),
    ("output_tokens", "output"),
    ("thinking_tokens", "thinking"),
)
_OUTPUT_COMPONENTS = ("expected_output_tokens", "max_output_tokens")
_TOKEN_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}_tokens$")


def _counted_call(record: Mapping[str, Any]) -> bool:
    """Whether a record stands for one model call: a stage's response, or a call's error. A request turn the model
    answered at once is written twice (its query response and the window response); only the second counts."""

    from finesub.llm import token_books as books
    from finesub.llm.exchange_metadata import is_session_response_record

    kind = str(record.get("kind") or "")
    if not (kind.endswith("_call_error") or is_session_response_record(kind, _map(record.get("payload")))
            or kind in books._STAGE_RESPONSE_KINDS):
        return False
    return bool(books._phase_of(kind))


def _llm_calls(root: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per booking `token_books.book` would make of these records, in its roles: ``call`` (an answer;
    its usage is the answer's own), ``keepalive`` (the cache keep-alives sent beside a request) and ``unanswered``
    (an attempt that spent and did not answer, or a call that failed). Their tokens add up to the task report's
    task total; pseudo-conversational sessions are metered per session (`agent_sessions`)."""

    from finesub.llm import token_books as books

    ledger = _ledger_by_chunk(root, records)
    calls: list[dict[str, Any]] = []
    for record in records:
        if not _counted_call(record):
            continue
        kind = str(record.get("kind") or "")
        payload = _map(record.get("payload"))
        failed = kind.endswith("_call_error")
        phase = books._phase_of(kind)
        route = payload.get("route_decision")
        attempts = [item for item in _seq(payload.get("execution_attempts")) if isinstance(item, Mapping)]
        answering = attempts[-1] if attempts and not failed else {}
        base = _call_base(kind, phase, payload, len(attempts))
        emitted = False

        def answerer(attempt: Mapping[str, Any]) -> bool:
            return not failed and attempt.get("target_id") == answering.get("target_id")

        if not failed:
            tier, model = books.answering_target(payload)
            entry = {**base, "role": "call", "answered": True}
            _put(entry, "model", fold_name(model))
            _put(entry, "channel", _channel(tier, answering, route))
            _put(entry, "usage", _usage(payload.get("usage"), answering))
            _call_details(entry, payload, answering, ledger)
            calls.append(entry)
            emitted = True
            for attempt in attempts:
                if answerer(attempt):
                    keepalive = books._keepalive_tokens(attempt)
                    if keepalive:
                        calls.append(_side_entry(base, "keepalive", keepalive, tier, model, attempt, route))
        for attempt in attempts if failed else attempts[:-1]:
            tokens, role = books._agent_attempt_tokens(attempt), "unanswered"
            if tokens is None and not answerer(attempt):
                tokens, role = books._keepalive_tokens(attempt), "keepalive"
            if tokens is None:
                continue
            tier, model = books._target_of(route, str(attempt.get("target_id") or ""),
                                           str(attempt.get("reported_model") or ""))
            entry = _side_entry(base, role, tokens, tier, model, attempt, route)
            if failed:
                _put(entry, "error", _error_name(payload) if payload.get("error_type") else None)
            calls.append(entry)
            emitted = True
        if failed and not emitted:
            # A call that failed before anything reported usage: still a call that did not answer.
            entry = {**base, "role": "unanswered", "answered": False}
            if payload.get("error_type"):
                entry["error"] = _error_name(payload)
            tier, model = books._target_of(route, "", str(payload.get("model") or ""))
            _put(entry, "model", fold_name(model) if model != "unknown" else None)
            _put(entry, "channel", _channel(tier, {}, route))
            calls.append(entry)
    return calls


def _call_base(kind: str, phase: str, payload: Mapping[str, Any], attempts: int) -> dict[str, Any]:
    base: dict[str, Any] = {"stage": phase, "kind": _stage_of(kind)}
    window, half = _window_of(payload)
    _put(base, "window", window)
    _put(base, "half", True if half else None)
    _put(base, "attempt", _int(payload.get("attempt")))
    _put(base, "attempts", attempts or None)
    _put(base, "repair_round", True if payload.get("repair_round") else None)
    _put(base, "repair_mode", _code(payload.get("repair_mode")))
    return base


def _side_entry(base: Mapping[str, Any], role: str, tokens: Mapping[str, Any], tier: str, model: str,
                attempt: Mapping[str, Any], route: Any) -> dict[str, Any]:
    entry = {**base, "role": role, "answered": False}
    _put(entry, "model", fold_name(model) if model != "unknown" else None)
    _put(entry, "channel", _channel(tier, attempt, route))
    _put(entry, "usage", _usage(tokens, attempt))
    _put(entry, "duration_sec", _duration(attempt))
    return entry


def _channel(tier: str, attempt: Mapping[str, Any], route: Any) -> dict[str, Any]:
    """Who served a call: its provider tier (a built-in one, or a user's custom provider, folded like any name),
    the backend, and for a local agent its CLI and version. Never a key name or an endpoint."""
    out: dict[str, Any] = {}
    if tier and tier != "unknown":
        out["tier"] = fold_name(tier)
    backend = attempt.get("backend")
    if not backend:
        for entry in _seq(_map(route).get("effective_chain")):
            entry = _map(entry)
            if entry.get("provider_tier") == tier and entry.get("backend"):
                backend = entry.get("backend")
                break
    _put(out, "backend", _code(backend))
    _put(out, "agent", _code(attempt.get("driver")))
    version = attempt.get("driver_version")
    if isinstance(version, str) and version and len(version) <= 40:
        _put(out, "agent_version", fold_name(version))
    return out


def _usage(usage: Any, attempt: Mapping[str, Any]) -> dict[str, Any]:
    from finesub.llm import token_books as books

    counts = books._counts(usage)
    out: dict[str, Any] = {}
    for source, name in _USAGE_NAMES:
        _put(out, name, counts.get(source) or None)
    if out and attempt.get("thinking_reported") is False:
        out["thinking_reported"] = False
    return out


def _duration(attempt: Mapping[str, Any]) -> float | None:
    elapsed = _num(attempt.get("elapsed_sec"))
    if elapsed is None and _num(attempt.get("duration_ms")) is not None:
        elapsed = round(float(attempt["duration_ms"]) / 1000.0, 3)
    return elapsed


def _call_details(entry: dict[str, Any], payload: Mapping[str, Any], answering: Mapping[str, Any],
                  ledger: Mapping[str, Mapping[str, Any]]) -> None:
    _put(entry, "duration_sec", _duration(answering))
    _put(entry, "agent_repair_rounds", _int(payload.get("agent_repair_rounds")) or None)
    _put(entry, "repair_exhausted", True if payload.get("repair_exhausted") is True else None)
    components = _map(payload.get("input_components"))
    composition = {key[: -len("_tokens")]: _int(value) for key, value in components.items()
                   if isinstance(key, str) and _TOKEN_KEY.match(key) and key not in _OUTPUT_COMPONENTS
                   and _int(value)}
    _put(entry, "input_composition", composition)
    _put(entry, "expected_output", _int(components.get("expected_output_tokens")))
    limit = _map(payload.get("output_limit_check"))
    _put(entry, "max_output", _int(components.get("max_output_tokens")) or _int(limit.get("max_output_tokens")))
    if payload.get("output_limited") is True or limit.get("limited") is True:
        entry["hit_output_cap"] = True
    _put(entry, "finish_reason", _code(str(payload.get("finish_reason") or "").lower() or None))
    _put(entry, "validated", _bool(payload.get("validation_ok")))
    codes: Counter = Counter(_code(code) or "other" for code in _seq(payload.get("validation_error_codes")))
    _put(entry, "validation_codes", _counts(codes))
    _put(entry, "fallback", True if payload.get("fallback_used") is True else None)
    _put(entry, "voided_rows", _int(payload.get("voided_rows")) or None)
    # Written by the common call-record helper where it exists; the window ledger otherwise.
    window = ledger.get(str(payload.get("chunk_id") or "")) if payload.get("chunk_id") else None
    version = payload.get("prompt_version") or (window or {}).get("prompt_version")
    _put(entry, "prompt_version", _code(_version(version)))
    _put(entry, "variant", _code(payload.get("variant") or (window or {}).get("variant")))
    _put(entry, "thinking_level", _code(str(payload.get("thinking_level") or "").lower() or None))
    _put(entry, "thinking_budget", _int(payload.get("thinking_budget")))
    _put(entry, "native_search", True if _map(payload.get("route_decision")).get("native_search") is True else None)


def _ledger_by_chunk(root: Path, records: list[dict[str, Any]]) -> dict[str, Mapping[str, Any]]:
    chunks = {str(_map(record.get("payload")).get("chunk_id") or "") for record in records
              if record.get("kind") == "correction_window_response"}
    return _ledger(root, chunks - {""})


def _ledger(root: Path, chunks: set[str]) -> dict[str, Mapping[str, Any]]:
    """The window ledger's last record of each of ``chunks`` (a later commit of a window replaces its earlier)."""
    latest: dict[str, Mapping[str, Any]] = {}
    if chunks:
        for record in _iter_jsonl(root / WINDOW_LEDGER):
            chunk = str(record.get("chunk_id") or "")
            if chunk in chunks:
                latest[chunk] = record
    return latest


# ---- pseudo-conversational sessions


def _agent_sessions(root: Path, since: datetime) -> list[dict[str, Any]]:
    """The pseudo-conversational sessions' own meters, when this run wrote them (a reused LLM stage leaves the
    file of an earlier run, which must not be reported again)."""
    path = root / AGENT_SESSION_USAGE
    if not _written_since(path, since):
        return []
    sessions = []
    for item in _seq(_read_json(path).get("sessions")):
        item = _map(item)
        if not item:
            continue
        entry: dict[str, Any] = {}
        tier = item.get("provider_tier")
        _put(entry, "channel", {"tier": fold_name(tier)} if isinstance(tier, str) and tier else None)
        model = item.get("model")
        _put(entry, "model", fold_name(model) if isinstance(model, str) and model else None)
        _put(entry, "mode", _code(item.get("mode")))
        _put(entry, "lane", _int(item.get("lane")))
        _put(entry, "usage", _usage(item.get("usage"), {}))
        if entry:
            sessions.append(entry)
    return sessions


# ------------------------------------------------------------------ transcription


_STAGE_FIELDS = ("elapsed_sec", "cpu_sec", "wall_cpu_ratio", "peak_ram_gib", "peak_gpu_gib")
_SEPARATOR_FIELDS = ("accel", "accel_requested", "amp", "device", "effective", "profile_limit", "sample_rate",
                     "duration_limit")
_ASR_COUNTER_BLOCKS = ("recovery", "word_start_correction", "lang_redecode", "separator_wipe")


def transcription_section(
    metadata_json: str | Path,
    *,
    since: datetime,
    aligned_json: str | Path | None = None,
    diar_json: str | Path | None = None,
) -> dict[str, Any]:
    """The speech part of one source's record, from `<stem>-metadata.json` (`run_metadata`) and, beside it,
    `<stem>-aligned.json` (the ASR stage's own metadata) and `<stem>-diar.json` (the speaker timeline). `since`
    is the run's start: the cloud transcription's request counts are taken only when this run wrote them.

    The input's kind, container and site are the caller's (`record._input_section`): the sidecar's ``source`` is
    a path or a URL and is not read here."""

    out: dict[str, Any] = {}
    try:
        path = Path(metadata_json)
        stem = path.name[: -len("-metadata.json")] if path.name.endswith("-metadata.json") else path.stem
        aligned = Path(aligned_json) if aligned_json is not None else path.with_name(f"{stem}-aligned.json")
        diar = Path(diar_json) if diar_json is not None else path.with_name(f"{stem}-diar.json")
        meta = _read_json(path)
        _safe(out, "run", _run_metadata, meta)
        _safe(out, "asr", _aligned_metadata, aligned)
        backend, calls = _cloud_asr_calls(meta, since)
        if calls:  # a stage that failed midway left no `-aligned.json`, only these
            joint = out.setdefault("asr", {}).setdefault("joint", {})
            _put(joint, "backend", joint.get("backend") or backend)
            joint["calls"] = calls
        _safe(out, "diarization", _diarization_metadata, diar)
    except Exception:  # noqa: BLE001
        pass
    return out


def _run_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    timing = _map(meta.get("timing"))
    stages: dict[str, Any] = {}
    for name, record in _map(timing.get("stages")).items():
        record = _map(record)
        if not isinstance(name, str) or not CODE.match(name) or not record:
            continue
        stage: dict[str, Any] = {}
        _put(stage, "status", _code(record.get("status")))
        for key in _STAGE_FIELDS:
            _put(stage, key, _num(record.get(key)))
        _put(stages, name, stage)
    _put(out, "stages", stages)
    _put(out, "total_sec", _num(timing.get("total_sec")))
    _put(out, "completed_stage", _code(meta.get("completed_stage")))
    workers = _map(meta.get("workers"))
    block: dict[str, Any] = {}
    _put(block, "batch", {key: _int(value) for key, value in _map(workers.get("batch")).items()
                          if _code(key) and _int(value) is not None})
    separator = _map(workers.get("vocal_separation"))
    _put(block, "separator", {key: value for key, value in (
        (key, _bool(separator.get(key)) if isinstance(separator.get(key), bool)
         else _int(separator.get(key)) if _int(separator.get(key)) is not None else _code(separator.get(key)))
        for key in _SEPARATOR_FIELDS) if value is not None})
    asr = _map(workers.get("asr"))
    _put(block, "asr", {key: _int(asr.get(key)) for key in ("effective", "requested", "profile_limit")
                        if _int(asr.get(key)) is not None})
    _put(out, "workers", block)
    coverage = _map(meta.get("audio_coverage"))
    _put(out, "audio_coverage", {key: value for key, value in (
        ("ratio", _num(coverage.get("ratio"), 4)), ("speech_sec", _num(coverage.get("speech_sec"), 1)),
        ("audio_sec", _num(coverage.get("audio_sec"), 1)), ("intervals", _int(coverage.get("intervals"))))
        if value is not None})
    fixed = _map(meta.get("raw_srt_postprocess"))
    _put(out, "raw_srt_postprocess", {key: _int(value) for key, value in fixed.items()
                                      if isinstance(key, str) and CODE.match(key) and _int(value)})
    context = _map(meta.get("asr_context"))
    if context:
        _put(out, "asr_context", {key: value for key, value in (
            ("level", _code(context.get("level"))), ("entries", len(_seq(context.get("entries"))) or None),
            ("terms", len(_seq(context.get("terms"))) or None)) if value is not None})
    return out


def _aligned_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = _read_json(path)
    meta = _map(data.get("metadata"))
    align, vad = _map(meta.get("asr_align")), _map(meta.get("vad"))
    out: dict[str, Any] = {}
    backend = align.get("backend")
    _put(out, "backend", _code(backend) or (fold_name(backend) if isinstance(backend, str) and backend else None))
    model = align.get("model")
    _put(out, "model", fold_name(model) if isinstance(model, str) and model else None)
    device = str(align.get("device") or "")
    _put(out, "device", _code(device.split(":", 1)[0].lower() or None))
    # The language the run was given; none given (recorded as null or "None") is auto-detection.
    language = align.get("language")
    _put(out, "language", "auto" if language in (None, "", "None", "null") and align else _code(language))
    for key, name in (("gpu_tier", "gpu_tier"), ("asr_decode_batch", "decode_batch")):
        value = align.get(key)
        _put(out, name, _int(value) if _int(value) is not None else _code(value))
    for key in ("gpu_limit_gb", "ram_budget_gb"):
        _put(out, key, _num(align.get(key), 1))
    _put(out, "flash_attention", _bool(_map(align.get("fw_refine")).get("ct2_flash_attention")))
    _put(out, "split_length_scale", _num(_map(align.get("segment_split")).get("length_scale")))
    duration = _num(align.get("audio_duration"), 1)
    _put(out, "media_duration_sec", duration)
    _put(out, "vad", _vad_block(vad))
    qwen = _map(align.get("qwen_verify"))
    if qwen:
        block = {key: _int(qwen.get(key)) for key in ("suspects", "gaps_probed", "gaps_recovered")
                 if _int(qwen.get(key)) is not None}
        block["on"] = True
        qwen_device = str(qwen.get("device") or "")
        _put(block, "device", _code(qwen_device.split(":", 1)[0].lower() or None))
        out["qwen_verify"] = block
    for key in _ASR_COUNTER_BLOCKS:
        _put(out, key, _scalars(align.get(key)))
    for key in ("ghost_duplicate_segments_dropped", "segment_time_repairs"):
        _put(out, key, len(_seq(align.get(key))) or None)
    _put(out, "timing", {key: _num(value) for key, value in _map(align.get("timing")).items()
                         if isinstance(key, str) and CODE.match(key) and _num(value) is not None})
    phases: dict[str, Any] = {}
    for group, items in _map(align.get("asr_phases")).items():
        for name, item in _map(items).items():
            item = _map(item)
            if _code(group) and _code(name) and item:
                phases[f"{group}.{name}"] = {key: value for key, value in (
                    ("calls", _int(item.get("calls"))), ("sec", _num(item.get("exclusive_s")))) if value is not None}
    _put(out, "phases", phases)
    _put(out, "joint", _joint_block(_map(meta.get("joint_asr"))))
    langs: Counter = Counter()
    segments = _seq(data.get("segments"))
    for segment in segments:
        _code_count(langs, _map(segment).get("lang"))
    _put(out, "segments", len(segments) or None)
    if langs:
        total = sum(langs.values())
        out["detected_languages"] = {lang: round(count / total, 3) for lang, count in langs.most_common(5)}
    return out


def _vad_block(vad: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _put(out, "backend", _code(vad.get("backend")))
    device = str(vad.get("device") or "")
    _put(out, "device", _code(device.split(":", 1)[0].lower() or None))
    assist = _map(vad.get("silero_assist"))
    if assist:
        block = {key: _int(assist.get(key)) for key in ("intervals", "base_intervals", "ghost_dropped",
                                                        "seams_restored") if _int(assist.get(key)) is not None}
        block["on"] = True
        out["silero_assist"] = block
    _put(out, "silero_voiced_fraction", _num(vad.get("silero_voiced_fraction"), 4))
    return out


#: A joint backend's requests per cache directory (`speech.joint.cache.take_tally`): the provider's own and its
#: repairs' directories (`gemini-transcribe-live`, `mai2-repair`, ...), fixed names in the code.
_JOINT_CALL_COUNTS = ("sent", "cached", "unsent", "failed")


def _joint_block(record: Mapping[str, Any]) -> dict[str, Any]:
    if not record:
        return {}
    out: dict[str, Any] = {}
    _put(out, "backend", _code(record.get("backend")))
    model = record.get("model")
    _put(out, "model", fold_name(model) if isinstance(model, str) and model else None)
    # `moss-diarization-aligner`: the backend the lines came from and its model (`model` is MOSS's)
    _put(out, "rows", _code(record.get("rows")))
    rows_model = record.get("rows_model")
    _put(out, "rows_model", fold_name(rows_model) if isinstance(rows_model, str) and rows_model else None)
    for key in ("via", "timing", "song_rescue", "device"):
        _put(out, key, _code(str(record.get(key) or "").lower() or None))
    for key in ("segments", "aligned", "overlap_cues", "row_splits", "root_relabels", "aab_relabels"):
        _put(out, key, _int(record.get(key)))
    _put(out, "sentence_boundary_model", _bool(record.get("sentence_boundary_model")))
    _put(out, "events", {key: _int(value) for key, value in _map(record.get("events")).items()
                         if _code(key) and _int(value)})
    repair = record.get("repair")
    _put(out, "repair", repair if isinstance(repair, bool) else _code(repair))
    _put(out, "aligner_failed", True if record.get("aligner_error") else None)
    return out


def _cloud_asr_calls(meta: Mapping[str, Any], since: datetime) -> tuple[str | None, dict[str, Any]]:
    """(backend, requests by cache directory) of this run's cloud transcription, from the run sidecar's
    `cloud_asr` (`stages._record_cloud_calls`); nothing when a run before this one wrote it."""
    cloud = _map(meta.get("cloud_asr"))
    at = _parse_time(cloud.get("at"))
    if at is None or at < _utc(since):
        return None, {}
    calls: dict[str, Any] = {}
    for entry in _seq(cloud.get("calls")):
        entry = _map(entry)
        counts = {key: _int(entry.get(key)) for key in _JOINT_CALL_COUNTS if _int(entry.get(key))}
        _put(counts, "audio_sec", _num(entry.get("audio_sec"), 1) or None)
        directory = _code(entry.get("directory"))
        if directory:
            _put(calls, directory, counts)
    return _code(cloud.get("backend")), calls


def _diarization_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    meta = _map(_read_json(path).get("metadata"))
    out: dict[str, Any] = {}
    _put(out, "backend", _code(meta.get("backend")))
    model = meta.get("model")
    _put(out, "model", fold_name(model) if isinstance(model, str) and model else None)
    _put(out, "speakers", _int(meta.get("track_count")))
    _put(out, "overlap_ratio", _num(meta.get("segment_overlap_ratio"), 4))
    _put(out, "reproducible", _bool(meta.get("reproducible")))
    return out


# ------------------------------------------------------------------ subtitles

#: Display-duration buckets, seconds: [lower, upper) and their names.
DURATION_BUCKETS = ((0.0, 1.0, "<1"), (1.0, 2.0, "1-2"), (2.0, 4.0, "2-4"), (4.0, 7.0, "4-7"), (7.0, float("inf"), ">7"))
#: Character-count buckets (non-whitespace characters of a cue's lines of one script), by script: a CJK character
#: carries about what two to three Latin letters do.
CHAR_BUCKETS = {
    "cjk": ((0, 6, "1-5"), (6, 11, "6-10"), (11, 16, "11-15"), (16, 21, "16-20"), (21, 31, "21-30"),
            (31, 10**9, ">30")),
    "latin": ((0, 11, "1-10"), (11, 21, "11-20"), (21, 41, "21-40"), (41, 61, "41-60"), (61, 81, "61-80"),
              (81, 10**9, ">80")),
    "other": ((0, 11, "1-10"), (11, 21, "11-20"), (21, 41, "21-40"), (41, 61, "41-60"), (61, 81, "61-80"),
              (81, 10**9, ">80")),
}
_TIMING = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
_TAGS = re.compile(r"<[^>]*>|\{\\[^}]*\}")


def subtitle_shape(srt_path: str | Path) -> dict[str, Any]:
    """How an SRT's cues are shaped, as counts only: the cue count, a histogram of display durations, and per
    script (`cjk` / `latin` / `other`, each line classed by its letters) a histogram of characters per cue and the
    mean. Never a word of the text."""

    try:
        text = Path(srt_path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return {}
    durations: Counter = Counter()
    chars: dict[str, Counter] = {}
    totals: Counter = Counter()
    cues = 0
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = block.strip("\n").split("\n")
        for index, line in enumerate(lines):
            match = _TIMING.search(line)
            if match:
                break
        else:
            continue
        cues += 1
        start = _seconds(match.groups()[:4])
        end = _seconds(match.groups()[4:])
        durations[_bucket(max(0.0, end - start), DURATION_BUCKETS)] += 1
        per_script: Counter = Counter()
        for line in lines[index + 1:]:
            stripped = "".join(_TAGS.sub("", line).split())
            if stripped:
                per_script[_script(stripped)] += len(stripped)
        for script, count in per_script.items():
            chars.setdefault(script, Counter())[_bucket(count, CHAR_BUCKETS[script])] += 1
            totals[script] += count
    if not cues:
        return {}
    out: dict[str, Any] = {"cues": cues, "duration_sec": _ordered(durations, DURATION_BUCKETS)}
    if chars:
        out["chars"] = {script: _ordered(counter, CHAR_BUCKETS[script]) for script, counter in sorted(chars.items())}
        out["mean_chars"] = {script: round(totals[script] / sum(counter.values()), 1)
                             for script, counter in sorted(chars.items())}
    return out


def _seconds(parts: Iterable[str]) -> float:
    hours, minutes, seconds, fraction = parts
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(fraction.ljust(3, "0")) / 1000.0


def _bucket(value: float, buckets: Iterable[tuple[float, float, str]]) -> str:
    for low, high, name in buckets:
        if low <= value < high:
            return name
    return name  # past the last edge: the open-ended bucket


def _ordered(counter: Counter, buckets: Iterable[tuple[float, float, str]]) -> dict[str, int]:
    return {name: counter[name] for _low, _high, name in buckets if counter[name]}


def _script(text: str) -> str:
    cjk = latin = other = 0
    for char in text:
        code = ord(char)
        if (0x3040 <= code <= 0x30FF or 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
                or 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0xF900 <= code <= 0xFAFF
                or 0x20000 <= code <= 0x2FA1F or 0x31F0 <= code <= 0x31FF):
            cjk += 1
        elif char.isalpha():
            if code < 0x0250 or 0x1E00 <= code <= 0x1EFF:
                latin += 1
            else:
                other += 1
    if not (cjk or latin or other):
        return "other"
    return max((("cjk", cjk), ("latin", latin), ("other", other)), key=lambda item: item[1])[0]


# ------------------------------------------------------------------ config.toml

#: Keys of tables outside the settings registry that a module reads by a fixed name (`settings._READ_ELSEWHERE`
#: for `[llm]`; `finesub_bootstrap.runtime_health` for `[runtime]`; `update_check` for `[cli]`).
FIXED_KEYS: dict[str, frozenset[str]] = {
    "llm": frozenset({"preset", "presets", "model_groups", "preferred_targets", "providers", "models"}),
    "runtime": frozenset({"integrity_check", "auto_repair"}),
    "cli": frozenset({"update_check"}),
}
#: Tables whose keys are names the user chose: counted, never listed.
_NAMED_TABLES = (("pools", "pool_count"),)
_NAMED_LLM_TABLES = (("presets", "preset_count"), ("model_groups", "model_group_count"),
                     ("preferred_targets", "preferred_target_count"))


def config_keys(config_mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    """Which known keys a `config.toml` sets -- registered settings (`finesub.settings.REGISTRY`) and the fixed
    structured keys (`[providers]` by provider, `[pools]`, `[llm]` preset tables) -- and how many keys it has that
    nothing reads. Names only: never a value, never a name the user chose (a pool's, a preset's)."""

    out: dict[str, Any] = {}
    try:
        data = _map(config_mapping)
        if not data:
            return {}
        from finesub import settings

        declared: dict[str, set[str]] = {}
        for setting in settings.REGISTRY:
            declared.setdefault(setting.section, set()).add(setting.key)
        for section, keys in FIXED_KEYS.items():
            declared.setdefault(section, set()).update(keys)
        try:
            from finesub.api_keys import PROVIDER_NAMES

            providers = frozenset(PROVIDER_NAMES)
        except Exception:  # noqa: BLE001
            providers = frozenset()
        present: list[str] = []
        unknown = 0
        for section, table in data.items():
            if section == "providers":
                for key in _map(table):
                    if key in providers:
                        present.append(f"providers.{key}")
                    else:
                        unknown += 1
                continue
            if section in dict(_NAMED_TABLES):
                count = len(_map(table))
                present.append(section)
                _put(out, dict(_NAMED_TABLES)[section], count or None)
                continue
            if section not in declared or not isinstance(table, Mapping):
                unknown += max(1, len(table)) if isinstance(table, Mapping) else 1
                continue
            for key, value in table.items():
                if key in declared[section]:
                    present.append(f"{section}.{key}")
                    if section == "llm":
                        for name, counter in _NAMED_LLM_TABLES:
                            if key == name and isinstance(value, Mapping):
                                _put(out, counter, len(value) or None)
                else:
                    unknown += 1
        _put(out, "keys", sorted(present))
        out["unknown_key_count"] = unknown
    except Exception:  # noqa: BLE001
        pass
    return out
