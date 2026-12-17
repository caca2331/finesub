"""One source's record, assembled from what the run left on disk and in memory.

The entry points call these after the work is done; every reader is in
`collect` and every de-identifying rule in `deid`, so this module only decides
which section comes from where. Nothing here may raise into the caller.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Any, Mapping

#: Containers that carry a picture (so "video" input).
VIDEO_CONTAINERS = frozenset({"mp4", "mkv", "webm", "mov", "avi", "flv", "ts", "m2ts", "wmv", "m4v", "3gp"})
#: Audio-only containers. A suffix in neither set ships as ``other``: a name such as
#: ``Meeting.Alice`` has a "suffix" that is part of the file name.
AUDIO_CONTAINERS = frozenset({
    "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma", "aiff", "aif", "amr", "ac3", "mka", "weba",
})

#: The facts `pipeline_source` reads from an item's payload (`payload["_telemetry"]`).
FACTS_KEY = "_telemetry"
_PATH_FACTS = ("task_artifact_dir", "metadata_json", "raw_srt", "final_srt", "stable_json")


#: Options that hold the user's own text (notes, names, paths, ids): only their name ships, even when a
#: manifest row gives one as a number.
TEXT_OPTIONS = frozenset({
    "extra_info", "extra_style", "style", "task_id", "task_summary", "model_name", "language", "llm_video",
    "refined_srt", "side_track", "knowledge_root", "task_artifact_dir",
})
#: Options whose value a record carries when the user set them: closed choices, so a string is still a code.
#: Any other option set explicitly ships only its name (`options.set`): model names, styles, paths and notes
#: are free text.
ENUM_OPTIONS = frozenset({
    "stage", "device", "gpu_tier", "asr", "asr_aligner", "diarize", "diarize_backend", "speaker_tracks",
    "llm_media", "llm_retrieval", "llm_difficulty", "llm_continuity", "knowledge", "style_mode",
})


def options_summary(options: Mapping[str, Any]) -> dict[str, Any]:
    """The options a row or a flag actually set (`pipeline._pipeline_kwargs` keeps only those): every name,
    and the value of a flag, a number or an `ENUM_OPTIONS` choice. What was left to its default is absent."""

    import math

    from .deid import CODE

    values: dict[str, Any] = {}
    for key, value in options.items():
        if key in TEXT_OPTIONS:
            continue
        # A NaN or an infinity is not JSON: the collector would refuse the whole record.
        if isinstance(value, (bool, int)) or (isinstance(value, float) and math.isfinite(value)):
            values[key] = value
        elif key in ENUM_OPTIONS and isinstance(value, str) and CODE.match(value):
            values[key] = value
    summary: dict[str, Any] = {"set": sorted(str(key) for key in options)}
    if values:
        summary["values"] = values
    return summary


def item_facts(
    paths: Any, *, target_stage: str, audio: Any, source: Any = "", options: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """What a pipeline item leaves for its record once it is over: where its artifacts are
    (`stages.PipelinePaths`, or a function returning them, called inside the guard), the stage it runs to,
    its audio, source and explicitly set options. ``overrides`` replaces a path (reference ingest keeps its
    LLM artifacts elsewhere). Never raises."""

    facts: dict[str, Any] = {"target_stage": str(target_stage or "")}
    try:
        if callable(paths):
            paths = paths()
        for name in _PATH_FACTS:
            value = overrides.get(name, getattr(paths, name, None))
            if value is not None:
                facts[name] = str(value)
        if audio:
            facts["audio"] = str(audio)
        if source:
            facts["source"] = str(source)
        if options:
            facts["options"] = options_summary(options)
    except Exception:  # noqa: BLE001
        pass
    return facts


def _input_section(source: str, audio: str) -> dict[str, Any]:
    from .deid import site_of

    section: dict[str, Any] = {}
    if source:
        from finesub.media.source import is_url

        if is_url(source):
            section["kind"] = "url"
            section["site"] = site_of(source)
        else:
            section["kind"] = "file"
    container = Path(audio or source).suffix.lower().lstrip(".")
    if container in VIDEO_CONTAINERS:
        section.update(container=container, media="video")
    elif container in AUDIO_CONTAINERS:
        section.update(container=container, media="audio")
    elif container:
        section["container"] = "other"
    return section


def _config_keys() -> dict[str, Any]:
    from finesub import settings

    from .collect import config_keys

    # Key names only (`collect.config_keys`); read through the registry's one door.
    return config_keys(settings.read().data)


def _guarded(section: dict[str, Any], name: str, reader: Any, *args: Any, **kwargs: Any) -> None:
    try:
        value = reader(*args, **kwargs)
    except Exception:  # noqa: BLE001 - a section we cannot read is left out
        return
    if value:
        section[name] = value


def common_sections() -> dict[str, Any]:
    """What every entry point's record carries besides its own sections."""

    from finesub.reporting import warning_tally

    sections: dict[str, Any] = {}
    _guarded(sections, "config_keys", _config_keys)
    # Process-wide: a batch's records all carry the same counts (deduplicate by `batch.id`).
    _guarded(sections, "run_warnings", warning_tally)
    return sections


def _count_run(metadata: Path) -> int:
    """This task's run number, kept in its `<stem>-metadata.json` (`run_count`).

    Counted here, once per item, rather than in `run_pipeline`, which a batch
    item enters twice (its ASR half and its LLM half).
    """

    from finesub.run_metadata import load_run_metadata, update_run_metadata

    previous = load_run_metadata(metadata).get("run_count")
    count = (previous if isinstance(previous, int) and previous > 0 else 0) + 1
    update_run_metadata(metadata, {"run_count": count})
    return count


def pipeline_source(result: Any, row: Mapping[str, Any] | None, *, since: datetime) -> dict[str, Any]:
    """The record of one `finesub.pipeline` item, from its `ItemResult` and its manifest row."""

    from . import collect
    from .deid import exception_name

    payload = result.payload if isinstance(result.payload, Mapping) else {}
    facts = payload.get(FACTS_KEY) if isinstance(payload.get(FACTS_KEY), Mapping) else {}
    row = row or {}
    outcome: dict[str, Any] = {"status": "dropped" if getattr(result, "dropped", False) else result.status}
    if result.failed_stage:
        outcome["failed_stage"] = result.failed_stage
    if getattr(result, "error_type", ""):
        outcome["error"] = exception_name(result.error_type, getattr(result, "error_module", ""))
    started = payload.get("_run_started_monotonic")
    if isinstance(started, (int, float)):
        outcome["elapsed_sec"] = round(time.perf_counter() - started, 1)
    target = facts.get("target_stage") or row.get("stage")
    if target:
        outcome["target_stage"] = str(target)

    record: dict[str, Any] = {"outcome": outcome}
    if isinstance(facts.get("options"), Mapping):
        record["options"] = dict(facts["options"])
    try:
        record["input"] = _input_section(str(facts.get("source") or row.get("source") or ""), str(facts.get("audio") or ""))
    except Exception:  # noqa: BLE001
        pass
    metadata = Path(facts["metadata_json"]) if facts.get("metadata_json") else None
    if metadata is not None and metadata.is_file():  # a run that failed before writing it leaves nothing to count
        try:
            outcome["run_count"] = _count_run(metadata)
        except Exception:  # noqa: BLE001
            pass
        _guarded(record, "transcription", collect.transcription_section, metadata, since=since)
    shapes: dict[str, Any] = {}
    raw_srt, final_srt = facts.get("raw_srt"), facts.get("final_srt")
    if raw_srt and Path(raw_srt).is_file():
        _guarded(shapes, "raw", collect.subtitle_shape, Path(raw_srt))
    if final_srt and final_srt != raw_srt and Path(final_srt).is_file():
        _guarded(shapes, "final", collect.subtitle_shape, Path(final_srt))
    if shapes:
        record["subtitles"] = shapes
    artifacts = facts.get("task_artifact_dir")
    if artifacts and Path(artifacts).is_dir():
        _llm(record, Path(artifacts), since, facts.get("stable_json"))
    record.update(common_sections())
    return record


def llm_task(
    task_artifact_dir: Path | None, *, since: datetime, status: str, error: BaseException | None,
    stable_json: Path | None = None, options: Mapping[str, Any] | None = None, elapsed_sec: float | None = None,
) -> dict[str, Any]:
    """The record of a standalone correction / translation or reference-ingest run; ``options`` as in
    `options_summary`."""

    from .deid import exception_name

    outcome: dict[str, Any] = {"status": status}
    if elapsed_sec is not None:
        outcome["elapsed_sec"] = round(elapsed_sec, 1)
    if error is not None:
        outcome["error"] = exception_name(type(error).__name__, type(error).__module__)
    record: dict[str, Any] = {"outcome": outcome}
    if options:
        _guarded(record, "options", options_summary, options)
    if task_artifact_dir is not None and Path(task_artifact_dir).is_dir():
        _llm(record, Path(task_artifact_dir), since, stable_json)
    record.update(common_sections())
    return record


def _llm(record: dict[str, Any], artifacts: Path, since: datetime, stable_json: Any) -> None:
    """The record's `llm` section: what the task directory says (`collect.llm_section`), and, when it says
    anything, the run's own LLM facts that live in this process or on this machine."""

    from . import collect

    _guarded(record, "llm", collect.llm_section, artifacts, since=since,
             chat_condensed_json=_condensed_beside(stable_json), side_tracks_json=_side_tracks_beside(stable_json))
    section = record["llm"] if "llm" in record else None
    if isinstance(section, dict):
        settings = section.setdefault("settings", {})
        _guarded(settings, "overrides", _llm_overrides)
        _guarded(settings, "knowledge_entries", _knowledge_entries)
        if not settings:
            del section["settings"]


def _llm_overrides() -> dict[str, Any]:
    """`--llm-model` and `--llm-preset` as given on this run's command line (`model_routes.install_runtime_*`):
    the task groups a model was pinned for and whether the preset came from the command line; never the model
    or preset name (the preset name, folded, is in `settings.preset`). The keys are checked against the task groups
    only when routes load, and a run can fail before that: a key outside them ships as `other`."""

    routes = sys.modules.get("finesub.llm.routing.model_routes")
    if routes is None:
        return {}
    out: dict[str, Any] = {}
    known = {"default", *getattr(routes, "TASK_GROUP_IDS", ())}
    groups = sorted({key if key in known else "other" for key in getattr(routes, "_RUNTIME_PREFERRED", {}) or {}})
    if groups:
        out["model_groups"] = groups
    if getattr(routes, "_RUNTIME_PRESET", ""):
        out["preset_from_cli"] = True
    return out


#: Knowledge-base size tiers: top-level entries in the default knowledge base.
KB_ENTRY_EDGES = (10, 50, 200, 1000, 5000)


def _knowledge_entries() -> str:
    """The default knowledge base's top-level entry count as a tier (`KB_ENTRY_EDGES`), read-only; "" without
    one. Counts rows only: no entry is read."""

    import sqlite3

    from finesub.paths import resolve_knowledge_root

    from .deid import size_tier

    root = resolve_knowledge_root(required=False)
    database = root / "knowledge.sqlite" if root is not None else None
    if database is None or not database.is_file():
        return ""
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
    try:
        (count,) = connection.execute(
            "SELECT COUNT(*) FROM node_versions v JOIN nodes n USING(local_id)"
            " WHERE n.kind = 'subject' AND v.valid_to_rev IS NULL AND NOT EXISTS ("
            " SELECT 1 FROM membership_versions m WHERE m.child_id = v.local_id AND m.valid_to_rev IS NULL)"
        ).fetchone()
    finally:
        connection.close()
    return size_tier(count, KB_ENTRY_EDGES)


def _side_tracks_beside(stable_json: Any) -> Path | None:
    """The task's side-track file (`side_tracks.tracks`), when it has one."""

    if not stable_json:
        return None
    try:
        from finesub.llm.side_tracks.tracks import path_beside

        path = path_beside(stable_json)
    except Exception:  # noqa: BLE001
        return None
    return path if path.is_file() else None


def _condensed_beside(stable_json: Any) -> Path | None:
    """The task's danmaku condensation record (`side_tracks.condense`), when it has one."""

    if not stable_json:
        return None
    try:
        from finesub.llm.side_tracks.condense import path_beside

        path = path_beside(stable_json)
    except Exception:  # noqa: BLE001
        return None
    return path if path.is_file() else None
