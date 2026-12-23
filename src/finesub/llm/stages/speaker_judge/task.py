"""The speaker judge inside a correction task: what it is given, and the record it leaves.

`correction_translation._run_task` calls `judge_task` between the preparation task and the correction
windows, and `preview_task` in a dry run. What the judge is told comes from the task: the title (the
material's description, else the output's name), the preparation task's summary and people, the
knowledge base's streamers -- read only when the run reads the knowledge base. Its modality is the
request's own (`speaker_judge`: `text` / `audio`), not the correction's. Three passes pass `shape`
(`judgments.SHAPE_TRACKED`): the judge is then pass 1, and its record lists the rows it
dropped with the reasons given; one that hears the audio also counts what it heard the ASR miss (fills, inserts,
and the inserts deferred for want of room).
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

from ....speech.diarization import judgments as sidecar
from ....speech.joint import voices
from ....subtitles.stable_rows import read_rows
from ...chunking import SubtitleWindow, load_product_segments
from ...knowledge.base import append_task_artifact
from ...side_tracks.tracks import SideTracks
from ...token_budget import TokenCounter
from .prompt import candidates, label_source, rows_of
from .roster import roster_entries
from .run import (
    JudgeInputs,
    JudgeReport,
    entities_of,
    folds_merges,
    judge_group,
    run_speaker_judge,
    speakers_of,
    summary_of,
    unit_prompt,
    vocal_audio_for,
)
from .windows import split_windows
from ..three_pass import source_language

#: The title when the request carries no description and the output has no name.
UNTITLED = "（未提供标题）"


def judge_inputs(request: Any, context_pack: Any, *, knowledge_root: Any, fallback_title: str) -> JudgeInputs:
    """`knowledge_root=None` when the run does not read the knowledge base. The title is the extra-info
    block the correction already has (URL, scraped title, description, `--extra-info`); a local file
    with none of that falls back to its name, which is usually the title."""
    title = (request.extra_info or "").strip() or (fallback_title or "").strip() or UNTITLED
    roster = roster_entries(knowledge_root, title)
    return JudgeInputs(title, tuple(candidates(entities_of(context_pack), roster, speakers_of(context_pack))),
                       summary=lambda ids: summary_of(context_pack, ids))


def _hearing_endpoints(difficulty: str) -> list[Any]:
    from ...routing.capabilities import ChainRequirement, _effective_endpoints, usable_endpoints
    from ...routing.config import role_config_for

    endpoints = _effective_endpoints(role_config_for(judge_group("audio"), difficulty))
    return usable_endpoints(ChainRequirement(label="说话人裁判", endpoints=endpoints, needs_audio=True))


def audio_route_usable(difficulty: str) -> bool:
    """Whether the judge's audio group has a model that hears audio: checked before the run, because a
    call no candidate can take ends as "no route", never as a fallback to text."""
    try:
        return bool(_hearing_endpoints(difficulty))
    except Exception:  # noqa: BLE001 - no route declaration to consult: let the call find out
        return True


def refuse_judge_without_login(speaker_judge: str, difficulty: str) -> None:
    """Refuse a hearing judge whose models all wait for a login (`capabilities.media_login_command`): every one of
    its calls would fail, which is only a warning, and the correction would go on without the judge."""
    if speaker_judge != "audio":
        return
    from ...routing.capabilities import media_login_command, media_login_refusal

    try:
        endpoints = _hearing_endpoints(difficulty)
    except Exception:  # noqa: BLE001 - as `audio_route_usable`
        return
    command = media_login_command(endpoints)
    if command:
        raise media_login_refusal("说话人裁判要听音频（--diarize judge-audio）", command,
                                  "改用 `--diarize judge-text`（单独跑纠错模块时是 `--speaker-judge text`），裁判只读文字")


def judges_well_by_ear(difficulty: str) -> bool:
    """Whether every model that may answer the hearing judge is one measured to gain from hearing (the
    catalog's `speaker_judge_audio`; owner 2026-12-21): the run is then not told that it is no better."""
    from ...routing.model_routes import runtime_fact_for

    try:
        facts = [runtime_fact_for(endpoint) for endpoint in _hearing_endpoints(difficulty)]
    except Exception:  # noqa: BLE001 - as above; the note stays
        return False
    return bool(facts) and all(fact is not None and fact.speaker_judge_audio for fact in facts)


#: What a judge that hears is told, unless `judges_well_by_ear` (owner 2026-11-15; the readings in
#: docs/ledgers/llm_design_notes.md「说话人裁判默认纯文本的决策记录」).
AUDIO_JUDGE_NOTE = "带音频的说话人裁判（--diarize judge-audio）不一定比纯文本好，有时更差；一般用默认的 judge-text 就够"


def judge_media(request: Any, warn: Any) -> str:
    """`audio` when the request asks for it and a model can hear it, else `text` (with a warning). Hearing is said
    to be no better than reading (owner 2026-11-15: the text judge is the default), except to a model it does help."""
    if request.speaker_judge != "audio":
        return "text"
    if audio_route_usable(request.profile.difficulty):
        if not judges_well_by_ear(request.profile.difficulty):
            warn(AUDIO_JUDGE_NOTE)
        return "audio"
    warn("说话人裁判要带音频（--diarize judge-audio），但能听音频的那组模型里没有可用的：这次按纯文本判")
    return "text"


def judge_audio(request: Any, media: str, warn: Any) -> Path | None:
    """The separated vocals (passed in, else beside the stable), else the source with a warning;
    None when the judge reads text only."""
    if media != "audio":
        return None
    for vocal in (request.vocal_audio, vocal_audio_for(request.stable_json)):
        if vocal is not None and Path(vocal).exists():
            return Path(vocal)
    if request.audio_path:
        warn("说话人裁判没找到人声分离轨（-vocal.ogg / .flac），改用原始音频：声音样本与录音会混着伴奏")
        return Path(request.audio_path)
    return None


def _limits(media: str, difficulty: str) -> Any:
    """The judge's own group's planning envelope; None when there is no declaration to consult."""
    try:
        from ...routing.config import planning_limits_for

        return planning_limits_for(judge_group(media), difficulty)
    except Exception:  # noqa: BLE001 - no route declaration (a stub config): skip the input check
        return None


def judge_task(request: Any, correction_windows: Sequence[SubtitleWindow], context_pack: Any, *,
               client: Any, artifact_dir: Path, task_id: str, knowledge_root: Any, fallback_title: str,
               warn: Any, counter: TokenCounter | None = None, shape: str | None = None,
               merge_step: bool = True) -> JudgeReport:
    """The judge on a task's rows (`run_speaker_judge`) and its report among the task's artifacts.
    ``merge_step=False``: no merge step (a finished task judged again, `run_speaker_judge`)."""
    if context_pack is not None:
        # A pack read back from disk (a resumed task, `--context-file`) has no source order, and a chunked one needs
        # it to place each window in its chunk; the same binding the correction stage does.
        context_pack = context_pack.with_source_order(load_product_segments(request.stable_json)[1].reading_order())
    media = judge_media(request, warn)
    side = _media_tracks(correction_windows)
    inputs = judge_inputs(request, context_pack, knowledge_root=knowledge_root, fallback_title=fallback_title)
    if label_source(rows_of(read_rows(request.stable_json))) == "cloud":
        inputs = replace(inputs, voices=voices.ensure(request.stable_json, request.audio_path, warn=warn))
    report = run_speaker_judge(
        stable_json=request.stable_json, correction_windows=correction_windows, profile=request.profile,
        client=client, inputs=inputs,
        media=media, audio=judge_audio(request, media, warn), task_artifact_dir=artifact_dir, task_id=task_id,
        parallel=request.parallel_windows, warn=warn, limits=_limits(media, request.profile.difficulty),
        counter=counter, shape=shape, side_tracks=side,
        source_language=source_language(request.stable_json) if side is not None and side.media_heard else None,
        length_scale=correction_windows[0].length_scale if correction_windows else None,
        filler_tier=correction_windows[0].filler_tier if correction_windows else None, merge_step=merge_step)
    judged = sidecar.read_judgments(request.stable_json, warn=warn)
    shaped = sidecar.read_acts(request.stable_json, shape=shape, warn=warn) if shape else None
    append_task_artifact(artifact_dir, kind="speaker_judge_report", task_id=task_id, payload={
        **asdict(report),
        "moved": len(judged.moved) if judged else 0,
        "new_tracks": new_tracks_of(judged, read_rows(request.stable_json)),
        **({"merged": [asdict(merge) for merge in judged.merges]} if judged and judged.merges else {}),
        **({"merge_refused": [{"a": a, "b": b, "why": why} for a, b, why in judged.refused]}
           if judged and judged.refused else {}),
        **({"shape": shape, "acts": {act: sum(1 for value in shaped.acts.values() if value == act)
                                     for act in sidecar.ACTS},
            "dropped": [{"row": row, "why": why} for row, why in shaped.dropped.items()],
            "without_pass1": sorted(shaped.missing_windows)} if shaped is not None else {}),
        **({"line_merges": len(judged.line_merges), "cue_splits": sum(map(len, judged.cue_splits.values())),
            "merges_unread": report.merges_unread} if judged is not None and merge_step
           and folds_merges(rows_of(read_rows(request.stable_json)), bool(shape))
           else {}),
        **({"cats": {cat: sum(1 for value in judged.cats.values() if value == cat) for cat in sidecar.CATS}}
           if judged is not None and side is not None and side.media_heard else {}),
        **({"fills": len(judged.fills) if judged else 0, "inserts": len(judged.inserts) if judged else 0,
            "deferred": sum(1 for insert in judged.inserts if insert.shown is None) if judged else 0}
           if shape == sidecar.SHAPE_TRACKED and media == "audio" else {}),
    })
    if report.stopped:
        warn(f"说话人裁判提前停了（{report.stopped}）：没判的 {report.pending} 窗保留原有的标签，续跑时再判")
    return report


def _media_tracks(correction_windows: Sequence[SubtitleWindow]) -> SideTracks | None:
    """The task's media tracks, what the judge reads (a chat track is not; plan phase 4a), or None."""
    tracks = correction_windows[0].side_tracks if correction_windows else None
    return tracks.media_only() if tracks is not None else None


def new_tracks_of(judged: Any, segments: Sequence[Any]) -> list[str]:
    """The tracks the judge opened that some line leads, as the products show them (`Product.track_labels`, so the
    report reads like the `spk` column): a track only a deferred inserted line would open is not listed, as no
    subtitle is on it yet, nor one merged into another track."""
    if not judged:
        return []
    from ....speech.diarization.product import product

    used = {*judged.moved.values(), *(track for _at, track in judged.halves.values()),
            *(track for seams in judged.cue_splits.values() for _seam, track in seams if track is not None),
            *(insert.track for insert in judged.inserts if insert.shown is not None)}
    labels = product(segments, judged).track_labels()
    return [labels[track] for track in judged.new_tracks
            if track in used and track not in judged.merged and track in labels]


def preview_task(request: Any, correction_windows: Sequence[SubtitleWindow], *, knowledge_root: Any,
                 fallback_title: str, counter: TokenCounter, shape: str | None = None) -> dict[str, Any]:
    """The first judge window's prompt, as the dry run shows it, and what the judge would cost in input.
    Calls no model; the candidates are the knowledge base's only (the preparation task has not run)."""

    segments = read_rows(request.stable_json)
    rows = rows_of(segments)
    windows = split_windows([row.id for row in rows], correction_windows)
    side = _media_tracks(correction_windows)
    if not windows or not sidecar.judgeable(segments):
        return {"speaker_judge": {"windows": 0, "skipped": "no usable speaker labels"}}
    inputs = judge_inputs(request, None, knowledge_root=knowledge_root, fallback_title=fallback_title)
    if label_source(rows) == "cloud":
        inputs = replace(inputs, voices=voices.read(request.stable_json, segments))
    tracks = sidecar.profile_tracks([row.speaker for row in rows])
    messages, tokens = [], 0
    for index, window in enumerate(windows):
        # each window with no earlier verdicts, the person table only the candidates, numbered where it stands
        built = unit_prompt(rows, window, inputs, tracks=tracks, carried=(), heard=request.speaker_judge == "audio",
                            shape=shape is not None, correct_only=request.profile.correct_only,
                            filler_tier=correction_windows[0].filler_tier, segment=index + 1,
                            side=side if side is not None and side.media_heard else None)
        system, user, layout = built.system, built.user, built.layout
        tokens += counter.count_text(system) + counter.count_text(user)
        if layout is not None:
            tokens += counter.count_audio_seconds(layout.seconds)
        if index == 0:
            messages = [[{"role": "system", "content": system}, {"role": "user", "content": user}]]
    return {"speaker_judge": {"windows": len(windows), "input_tokens": tokens, "candidates": len(inputs.pool)},
            "speaker_judge_messages": messages}
