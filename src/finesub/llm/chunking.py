"""Window planning for context collection and correction translation."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from enum import Enum
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence

from finesub.subtitles import line_groups
from finesub.subtitles.model import SrtSegment, render_srt

from finesub.media.clips import compute_clip_range
from .routing.config import (
    DEFAULT_LIMITS,
    OVERLAP_WINDOW_SECONDS,
    PRECEDING_CONTEXT_MAX_SEGMENTS,
    ModelLimits,
    effective_window_subtitle_cap,
)
from .routing.profiles import (
    DEFAULT_PROFILE,
    TranslationProfile,
    video_tokens_per_second,
    window_output_budget,
)
from .token_budget import (
    CorrectionBudget,
    TokenBudgetError,
    TokenCounter,
    build_correction_budget,
    default_token_counter,
    validate_correction_budget,
)
from .side_tracks.tracks import SideTracks, guard_tokens, item_rows, render_window_tracks
from .text_cells import encode_text_cell


def media_tokens_per_second(
    profile: TranslationProfile, limits: ModelLimits = DEFAULT_LIMITS
) -> float:
    """Clip media token rate for planning: audio and/or video, 0 for text.

    Window planning budgets the correction call, so the rate follows
    ``correction_media`` (model-routing v2); the query round's clip never enters the
    window geometry.
    """

    rate = 0.0
    if profile.correction_use_audio:
        rate += limits.audio_tokens_per_second
    if profile.correction_use_video:
        rate += video_tokens_per_second(
            high_resolution=limits.video_high_resolution
        )
    return rate


def audio_seconds_cap(profile: TranslationProfile, limits: ModelLimits = DEFAULT_LIMITS) -> int:
    """The longest clip a correction call takes (`ModelLimits.max_audio_seconds`; a video's sound counts); 0: any."""

    return limits.max_audio_seconds if profile.correction_use_audio or profile.correction_use_video else 0


SENTENCE_END_RE = re.compile(r"[。！？!?\.…]+[」』）)\]】》”\"']*$")


class Seam(str, Enum):
    """What lies between a line and the one before it, as the correction's `turn` column shows it."""

    #: the speaker changes (`labels.different_speakers`): the correction must not merge the two
    CHANGE = "换人"
    #: a change, and this line starts while a line of another speaker is still going (`covered`; only lines
    #: with group keys, a cloud task's)
    TOGETHER = "同时"
    #: a change, not covered, back to the speaker cut off: every line since that speaker's last one started
    #: before it ended (`turn_seams`)
    BACK = "换回"
    #: three passes: pass 1 called it the same person carrying on, so the correction may merge the two
    MAY = "可并"
    #: neither: one pass may merge it; three passes may not (only a MAY seam opens)
    NONE = ""

    @property
    def separates(self) -> bool:
        """A change of speaker in any of its forms: one pass never merges across it."""
        return self in (Seam.CHANGE, Seam.TOGETHER, Seam.BACK)


@dataclass(frozen=True)
class SubtitleSegment:
    id: str
    start: float
    end: float
    text: str
    # The seam before this line. None for every line of a task without speaker labels, so "has the task
    # labels" reads off any one segment and the input CSV's columns never change from window to window.
    seam: Seam | None = None
    # The line's group key (`subtitles.line_groups.key_of`): a cloud task's `line_speaker`, the overlap lane, or None.
    group_key: str | None = None
    # The speaker judge called the line the played media's own (`judgments.CAT_MEDIA`): read only where the window
    # has `media` lines (`judges_media`), which show it as the `媒体` cell.
    media: bool = False


@dataclass(frozen=True)
class SubtitleWindow:
    chunk_id: str
    segments: List[SubtitleSegment]
    overlap_segments: List[SubtitleSegment]
    boundary_reason: str
    budget: CorrectionBudget
    # Audio clip range attached to this window's calls; CSV local times are
    # rendered relative to clip_start (the clip's 0 second).
    clip_start: float = 0.0
    clip_end: float = 0.0
    # Read-only raw ASR lines just before the window (v13): background for
    # conversational continuity, never translated, not part of the clip range;
    # rendered clip-relative so their times are mostly negative.
    preceding_segments: List[SubtitleSegment] = field(default_factory=list)
    # Three passes' pass 2: the lines are grouped by pass 1 and their seams read 可并 where it may merge
    # (`grouping.grouped_windows`); the prompt and the validator follow it.
    grouped: bool = False
    # The task's length ratio, which the merge thresholds the prompt states and the validator holds follow
    # (`prompt_constants.Thresholds.at`). Windows are planned before the task's style is known, so it is written
    # in afterwards (`correction_translation`, `prompt_artifacts`) and carried by every window derived from
    # them; a path that never wrote it fails when it renders or validates, never silently at 1.0.
    length_scale: float | None = None
    # The task's filler tier (`filler_tier`), which whole lines of filler and backchannel the drop rules drop.
    # Written in and carried on as the length ratio is; None renders `保留` (the rules before tiers), which a
    # correct-only task's fixed rules and efficiency's `basicA` ignore anyway. Not hashed into the window's input:
    # it only rewords the instructions, and a task keeps one tier from start to resume.
    filler_tier: str | None = None
    # The task's side tracks (`side_tracks`), whole: the window is shown the items its clip range overlaps
    # (`render_window_side_tracks`). Unlike the length ratio they change the geometry -- their tokens weigh 1/3
    # against the quality cap -- so the planner takes them and every window it builds or derives carries them.
    side_tracks: SideTracks | None = None
    # A single-judged task's window (`correction_mode.SINGLE_JUDGED`): its speaker material
    # (`window_speakers.WindowSpeakers`) -- each line's acoustic track cell, the profiles and the candidates -- set
    # by `window_speakers.task_speakers`. It is served the cell's tracked set (`prompt_variants.for_window`), its
    # input carries the `track` column, and its record names its own prompt version. None for every other window.
    speakers: Any = None

    @property
    def split_depth(self) -> int:
        """How many times this window has already been halved.

        Read off the id rather than tracked beside it: `split_window_in_half`
        suffixes `-a` / `-b`, so the id IS the lineage and cannot drift out of
        sync with a counter (`0007-a-b` is the second half of the first half).

        Lives on the window so the rule has one home: a second copy beside the
        retry loop's split budget would be exactly the silent drift this repo
        keeps getting bitten by.
        """

        return self.chunk_id.count("-")

    @property
    def start(self) -> float:
        return self.segments[0].start

    @property
    def end(self) -> float:
        """The last line's end, or later where a line of another speaker in the window ends later."""
        return line_groups.run_end(self.segments)

    @property
    def source_ids(self) -> List[str]:
        return [segment.id for segment in self.segments]


@dataclass(frozen=True)
class WindowIdMap:
    """Model-facing local ids for one execution window.

    Stable/source ids remain the harness's canonical identity.  A model sees
    target rows as ``1..N`` and read-only preceding-context rows as
    ``1-M..0`` (chronological order, so the nearest reference is always 0).
    """

    source_ids: tuple[str, ...]
    preceding_source_ids: tuple[str, ...] = ()

    @classmethod
    def from_window(cls, window: SubtitleWindow) -> "WindowIdMap":
        return cls(
            source_ids=tuple(window.source_ids),
            preceding_source_ids=tuple(
                segment.id for segment in window.preceding_segments
            ),
        )

    @classmethod
    def from_segments(
        cls, segments: Sequence[SubtitleSegment]
    ) -> "WindowIdMap":
        return cls(source_ids=tuple(segment.id for segment in segments))

    @staticmethod
    def _with_ids(
        segments: Sequence[SubtitleSegment], ids: Sequence[str]
    ) -> List[SubtitleSegment]:
        if len(segments) != len(ids):
            raise ValueError("Segment/id counts must match when localizing a window.")
        return [
            replace(segment, id=local_id)
            for segment, local_id in zip(segments, ids)
        ]

    def localize_segments(
        self, segments: Sequence[SubtitleSegment]
    ) -> List[SubtitleSegment]:
        return self._with_ids(
            segments, tuple(str(index) for index in range(1, len(segments) + 1))
        )

    def localize_preceding_segments(
        self, segments: Sequence[SubtitleSegment]
    ) -> List[SubtitleSegment]:
        count = len(segments)
        return self._with_ids(
            segments,
            tuple(str(index) for index in range(1 - count, 1)),
        )

    def source_id_for_local(self, local_id: str) -> str:
        try:
            index = int(str(local_id).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid window-local source id {local_id!r}.") from exc
        if not 1 <= index <= len(self.source_ids):
            raise ValueError(
                f"Window-local source id {local_id!r} is outside 1..{len(self.source_ids)}."
            )
        return self.source_ids[index - 1]


def load_segments_from_stable_json(
    path: str | Path, *, warn: Callable[[str], None] | None = None
) -> List[SubtitleSegment]:
    """Load and validate the stable's lines as the speaker judge reads them (pure view, no reshaping).

    Segmentation is settled upstream by the global DP in ``segment_split``;
    by the time a stable JSON reaches this loader its segments are final and
    ids are simply positional.

    These are the judge's layer (`subtitles.stable_rows.read_rows`): what the correction windows are planned on
    and the judge judges. The correction itself reads the lines after the judge (`load_product_segments`). Each
    segment's ``seam`` comes from the speakers on disk now -- acoustic, with the speaker judge's verdicts applied
    when its sidecar holds -- between lines the loader keeps, in reading order. ``warn`` receives a sidecar that
    does not hold; the default stays silent, since most callers load the same stable many times a run and the
    judge's own warnings already said it.
    """

    from finesub.speech.diarization.product import read_product

    layer = read_product(path, warn=warn or (lambda _message: None))
    return _subtitle_segments(layer.source_rows, layer.row_speakers())


def load_product_segments(
    path: str | Path, *, warn: Callable[[str], None] | None = None, verdicts: bool = True
) -> tuple[List[SubtitleSegment], Any]:
    """The lines the correction reads -- the judge's layer with what pass 1 heard applied (a split row as two lines,
    a filled row's whole text, an inserted line; `speech.diarization.product`) -- and that layer itself, for what
    each line is of its row. ``warn`` as for `load_segments_from_stable_json`. ``verdicts=False``: the acoustic
    labels, whatever sidecar is there (a single-judged task, `window_speakers`)."""

    from finesub.speech.diarization.product import read_product

    layer = read_product(path, warn=warn or (lambda _message: None), verdicts=verdicts)
    return _subtitle_segments(layer.rows(), layer.speakers(), layer.media_lines()), layer


def _subtitle_segments(rows: Sequence[Any], speakers: Mapping[str, Any] | None,
                       media: frozenset[str] = frozenset()) -> List[SubtitleSegment]:
    """The rows that have text and a time span, as segments; ``speakers`` (by id, verdicts applied) set the seams,
    ``media`` the ids the judge called the media's own."""

    from finesub.speech.diarization.labels import different_speakers

    segments: List[SubtitleSegment] = []
    for idx, seg in enumerate(rows, start=1):
        if not isinstance(seg, dict):
            continue
        start = seg.get("start")
        end = seg.get("end")
        text = str(seg.get("text") or "").strip()
        if start is None or end is None or not text:
            continue
        try:
            start_s = float(start)
            end_s = float(end)
        except (TypeError, ValueError):
            continue
        if end_s <= start_s:
            continue
        key = str(seg.get("id") or idx)
        seam = None if speakers is None else (
            Seam.CHANGE if segments and different_speakers(speakers[segments[-1].id], speakers[key]) else Seam.NONE)
        segments.append(
            SubtitleSegment(
                id=key,
                start=start_s,
                end=end_s,
                text=text,
                seam=seam,
                group_key=line_groups.key_of(seg),
                media=key in media,
            )
        )
    if speakers is not None:
        # Two people at once are a change whatever the labels say (a judge may have put the backchannel on the
        # long line's track): the same rule as three-pass's `_different`.
        at_once = line_groups.at_once(segments)
        segments = [replace(s, seam=Seam.CHANGE) if i and s.seam is Seam.NONE and at_once(i - 1, i) else s
                    for i, s in enumerate(segments)]
    return turn_seams(segments)


# --- overlapping lines (cloud tasks) ------------------------------------------------------------------------
#
# Lines of different group keys (`subtitles.line_groups`) may overlap in time. What reads that (covered, the
# end of a run of lines) reads the keys and the times only, and without keys (a local task without the overlap
# lane) there is one group: nothing is covered, no seam changes, every end is the last line's.


def turn_seams(lines: Sequence[SubtitleSegment]) -> List[SubtitleSegment]:
    """`lines` (in reading order) with each 换人 seam told apart by keys and times: 同时 when the line is
    `covered`; else 换回 when the last line p of its own key is not the line before it and every line between
    started while p was talking (after p's start, before its end) -- the speaker cut off goes on. The wide sense (back to anyone heard before) is not
    used: in a two-person exchange nearly every change would be one."""
    flags = line_groups.covered(lines)
    group = line_groups.group_numbers(lines)
    out = list(lines)
    for i, line in enumerate(lines):
        if line.seam is not Seam.CHANGE:
            continue
        if flags[i]:
            out[i] = replace(line, seam=Seam.TOGETHER)
            continue
        p = next((j for j in range(i - 1, -1, -1) if group[j] == group[i]), None)
        if p is not None and p < i - 1 and all(lines[p].start <= lines[k].start < lines[p].end
                                               for k in range(p + 1, i)):
            out[i] = replace(line, seam=Seam.BACK)
    return out


# --- Window-plan persistence (model-routing v2) ------------------------------
#
# Window checkpoints are keyed by chunk ids, and chunk ids come out of
# planning. Replanning is deterministic only while every input is identical --
# the 3-tier token counter alone can differ between runs. Persisting the plan
# and reusing it under the same stable-source fingerprint keeps completed
# windows' chunk ids stable across any execution-configuration change.
#
# The file carries *boundaries only*. Everything derived from the profile, the
# media or the model envelope -- clip range, token budget, read-only preceding
# context -- is recomputed from current inputs on restore, so a plan cannot
# smuggle a stale envelope's numbers into a rerun. v2 dropped those fields.

WINDOW_PLAN_VERSION = 2


def window_plan_payload(windows: Sequence[SubtitleWindow]) -> Dict[str, Any]:
    """Serialize a planned window list for the task artifact directory."""

    return {
        "version": WINDOW_PLAN_VERSION,
        "windows": [
            {
                "chunk_id": window.chunk_id,
                "segment_ids": [segment.id for segment in window.segments],
                "overlap_ids": [segment.id for segment in window.overlap_segments],
                "boundary_reason": window.boundary_reason,
            }
            for window in windows
        ],
    }


def rebuild_windows_from_plan(
    payload: Any,
    segments: Sequence[SubtitleSegment],
    *,
    counter: TokenCounter | None = None,
    limits: ModelLimits = DEFAULT_LIMITS,
    audio_duration: float | None = None,
    profile: TranslationProfile = DEFAULT_PROFILE,
    context_tokens: int = 0,
    prompt_tokens: int = 0,
    side_tracks: SideTracks | None = None,
) -> List[SubtitleWindow] | None:
    """Rebuild the planned windows against the current segment list.

    Returns ``None`` when the stored plan does not fit the segments any more
    (unknown version, missing ids, shape mismatch) -- the caller then plans
    fresh and overwrites the file. Ids resolve against the *current* segments
    so text edits upstream surface as window input-hash mismatches, not as
    stale text resurrected from the plan file.
    """

    if not isinstance(payload, Mapping) or payload.get("version") != WINDOW_PLAN_VERSION:
        return None
    raw_windows = payload.get("windows")
    if not isinstance(raw_windows, list) or not raw_windows:
        return None
    by_id = {segment.id: segment for segment in segments}
    position_by_id = {segment.id: index for index, segment in enumerate(segments)}

    def _resolve(ids: Any) -> List[SubtitleSegment] | None:
        if not isinstance(ids, list) or any(id_ not in by_id for id_ in ids):
            return None
        return [by_id[id_] for id_ in ids]

    windows: List[SubtitleWindow] = []
    for raw in raw_windows:
        if not isinstance(raw, Mapping):
            return None
        target = _resolve(raw.get("segment_ids"))
        overlap = _resolve(raw.get("overlap_ids"))
        chunk_id = raw.get("chunk_id")
        if (
            target is None
            or not target
            or overlap is None
            or not isinstance(chunk_id, str)
            or not chunk_id
        ):
            return None
        target_positions = [position_by_id[segment.id] for segment in target]
        if target_positions != list(
            range(target_positions[0], target_positions[0] + len(target_positions))
        ):
            return None
        if overlap != target[: len(overlap)]:
            return None
        try:
            clip_start, clip_end = compute_clip_range(
                target,
                global_first_id=segments[0].id,
                global_last_id=segments[-1].id,
                audio_duration=audio_duration,
            )
            budget = estimate_window_budget(
                target,
                audio_seconds=clip_end - clip_start,
                context_tokens=context_tokens,
                prompt_tokens=prompt_tokens,
                counter=counter,
                limits=limits,
                profile=profile,
                side_track_text=_side_text(side_tracks, clip_start, clip_end),
            )
            start_idx = target_positions[0]
            window = SubtitleWindow(
                chunk_id=chunk_id,
                segments=target,
                overlap_segments=overlap,
                boundary_reason=str(raw.get("boundary_reason") or ""),
                budget=budget,
                clip_start=clip_start,
                clip_end=clip_end,
                preceding_segments=preceding_context_for_boundary(segments, start_idx),
                side_tracks=side_tracks,
            )
        except (TypeError, ValueError):
            return None
        windows.append(window)
    # The plan must cover the segment list exactly once, in order; anything
    # else means the stable JSON changed shape and the plan is stale.
    if [segment.id for segment in planned_segments(windows)] != [segment.id for segment in segments]:
        return None
    return windows


def planned_segments(windows: Sequence[SubtitleWindow]) -> List[SubtitleSegment]:
    """The rows the windows correct, each once, in order: a window's leading overlap rows belong to the window
    before it."""

    return [segment for window in windows for segment in window.segments[len(window.overlap_segments) :]]


def segment_keys(segments: Sequence[SubtitleSegment]) -> List[str | None] | None:
    """The group key of each cue `render_segments_as_srt` writes (one per segment); None when no line has one."""
    keys = [segment.group_key for segment in segments]
    return keys if any(key is not None for key in keys) else None


def render_segments_as_srt(segments: Sequence[SubtitleSegment]) -> str:
    return render_srt([SrtSegment(idx, segment.start, segment.end, segment.text)
                       for idx, segment in enumerate(segments, start=1)])


def _format_csv_seconds(seconds: float) -> str:
    rounded = round(max(0.0, seconds), 1)
    return f"{rounded:.1f}"


ASR_RESULT_CSV_HEADER = "local_id|start|duration|gap|text"
#: The window input of a task with speaker labels: `turn` reads each line's `Seam`.
ASR_RESULT_CSV_HEADER_WITH_TURN = "local_id|start|duration|gap|turn|text"
#: ... and with a track whose sound is in the recording as well: `媒体` says which lines the speaker judge, which
#: read the side tracks, called the media's own.
ASR_RESULT_CSV_HEADER_WITH_MEDIA = "local_id|start|duration|gap|turn|媒体|text"
#: The `媒体` cell of a line the judge called the media's own; empty on every other line.
MEDIA_CELL = "是"
#: capableC-tracked's window input: `track` is each line's acoustic track cell (`SubtitleWindow.speakers`).
ASR_RESULT_CSV_HEADER_WITH_TRACK = "local_id|start|duration|gap|turn|track|text"


def has_seams(segments: Sequence[SubtitleSegment]) -> bool:
    """Whether these lines come from a task with speaker labels (so the window input carries `turn`)."""

    return bool(segments) and segments[0].seam is not None


def judges_media(turns: bool, side_tracks: SideTracks | None) -> bool:
    """Whether a window has `media` lines: a side track's sound is in the recording (`present`) and the task has
    speaker labels. Such a task runs the speaker judge, which reads the side tracks and marks the media's own lines
    (owner 2026-11-13: L; a task without the judge is refused when it starts); the window input then carries `媒体`
    and the correction writes `media` only where it says `是`. The one rule for the input, the prompt that describes
    it and the validator."""

    return turns and side_tracks is not None and side_tracks.media_heard


def asr_result_header(turns: bool, *, tracks: bool = False, media: bool = False) -> str:
    """``tracks``: a capableC-tracked window's `track` column; ``media``: `judges_media`'s answer, the `媒体`
    column. A task with side tracks never runs single-judged (`side_tracks.tracks.usable`: quality only), so the two
    never meet."""
    if tracks:
        return ASR_RESULT_CSV_HEADER_WITH_TRACK
    if media:
        return ASR_RESULT_CSV_HEADER_WITH_MEDIA
    return ASR_RESULT_CSV_HEADER_WITH_TURN if turns else ASR_RESULT_CSV_HEADER


def product_windows(
    windows: Sequence[SubtitleWindow], segments: Sequence[SubtitleSegment], layer: Any
) -> List[SubtitleWindow]:
    """The windows, planned on the judge's layer, with each line spelled as the product lines it became
    (`load_product_segments`: ``segments`` and their ``layer``) and their seams.

    For the correction after the speaker judge, which runs after the windows are planned: its verdicts change
    who leads a line, and a judge that heard the audio may split a line, fill it or add a line after it. A
    line's added lines stay in its window, right after it, so a second half or an inserted line is never a
    window's first core line and never a boundary of the plan file. A line the product layer does not have
    (it cannot happen for the same stable) stays as it was. Spelling windows already spelled changes nothing.
    A window's clip grows to hold its lines: a filled row may start earlier, and a line added after the last
    row may end past the clip's pad. A line the judge merged into an earlier one across an interjection
    (`Product.absorbed`) is spelled as nothing (its text is on that line, in that line's window), except the
    line a judge that heard the audio added after it."""

    by_id = {segment.id: segment for segment in segments}
    lines_of: Dict[str, List[SubtitleSegment]] = {}
    for line in layer.lines:
        if line.id in by_id:
            lines_of.setdefault(line.source, []).append(by_id[line.id])
    added = {line.id for line in layer.lines if line.id != line.source}
    for row in layer.absorbed:
        lines_of.setdefault(row, [])

    def spelled(items: Sequence[SubtitleSegment]) -> List[SubtitleSegment]:
        # an added line already there comes again with its row
        return [line for item in items if item.id not in added for line in lines_of.get(item.id, [item])]

    def respelled(window: SubtitleWindow) -> SubtitleWindow:
        lines = spelled(window.segments)
        clip_start, clip_end = window.clip_start, window.clip_end
        if lines and clip_end > clip_start:  # a window with a clip
            clip_start = min(clip_start, *(line.start for line in lines))
            clip_end = max(clip_end, *(line.end for line in lines))
        return replace(window, segments=lines, overlap_segments=spelled(window.overlap_segments),
                       preceding_segments=spelled(window.preceding_segments),
                       clip_start=clip_start, clip_end=clip_end)

    return [respelled(window) for window in windows]


def render_segments_as_csv(
    segments: Sequence[SubtitleSegment],
    *,
    window_start: float | None = None,
    allow_negative_start: bool = False,
    turn_column: bool = False,
    media_column: bool = False,
    track_cells: Sequence[str] | None = None,
) -> str:
    """Render segments as the input CSV; ``allow_negative_start`` keeps
    negative local start times (preceding-context lines sit before the clip's
    0 second) instead of clamping them to 0. ``turn_column`` adds `turn`
    before `text` -- only the correction window's own lines carry it, never
    read-only context or planning estimates (planning must not move with
    the labels). The first line never reads 可并: it has no line before it
    here to merge into. ``track_cells`` (one per segment) adds `track` after
    `turn` (capableC-tracked's windows, `SubtitleWindow.speakers`); ``media_column`` adds `媒体` there instead
    (`judges_media`).

    `gap` is the pause before the line, the line before it's end to its start, like every other cell about the
    seam above the line; 0 where the two overlap (a different speaker, `line_groups.at_once`, or one speaker's
    defect overlap read as no pause), and empty on the first line, which has no line before it here."""

    if not segments:
        return ""
    base_start = segments[0].start if window_start is None else window_start
    lines: List[str] = []
    for idx, segment in enumerate(segments):
        local_start = segment.start - base_start
        duration = segment.end - segment.start
        gap = _format_csv_seconds(segment.start - segments[idx - 1].end) if idx else ""
        if allow_negative_start:
            start_cell = f"{round(local_start, 1):.1f}"
            if start_cell == "-0.0":
                start_cell = "0.0"
        else:
            start_cell = _format_csv_seconds(local_start)
        lines.append(
            "|".join(
                [
                    segment.id,
                    start_cell,
                    _format_csv_seconds(duration),
                    gap,
                    *([_seam_cell(segment.seam, first=idx == 0)] if turn_column else []),
                    *([MEDIA_CELL if segment.media else ""] if media_column else []),
                    *([track_cells[idx]] if track_cells is not None else []),
                    encode_text_cell(segment.text),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def _seam_cell(seam: Seam | None, *, first: bool) -> str:
    return (Seam.NONE if seam is None or (first and seam is Seam.MAY) else seam).value


def render_window_segments_as_csv(window: SubtitleWindow) -> str:
    """Render one target window with model-local ids ``1..N``."""

    local = WindowIdMap.from_window(window).localize_segments(window.segments)
    tracks = None if window.speakers is None else [window.speakers.cell(segment.id) for segment in window.segments]
    turns = window.grouped or has_seams(window.segments)
    return render_segments_as_csv(local, window_start=window.clip_start, turn_column=turns or tracks is not None,
                                  track_cells=tracks, media_column=judges_media(turns, window.side_tracks))


def render_window_preceding_as_csv(window: SubtitleWindow) -> str:
    """Render read-only references as chronological non-positive local ids."""

    local = WindowIdMap.from_window(window).localize_preceding_segments(
        window.preceding_segments
    )
    return render_segments_as_csv(
        local,
        window_start=window.clip_start,
        allow_negative_start=True,
    )


def render_window_side_tracks(window: SubtitleWindow) -> str:
    """The window's `<side_tracks>` body, empty in a task without side tracks."""
    return _side_text(window.side_tracks, window.clip_start, window.clip_end)


def _side_text(side_tracks: SideTracks | None, clip_start: float, clip_end: float) -> str:
    return "" if side_tracks is None else render_window_tracks(side_tracks, clip_start, clip_end)


def is_reasonable_boundary(
    segments: Sequence[SubtitleSegment],
    end_idx: int,
    *,
    max_gap_sec: float = 0.8,
    parted: Sequence[bool] | None = None,
) -> bool:
    """Whether a window may end after `segments[end_idx]`: at a sentence end or a pause -- never where it would
    part two speakers' lines shown at once (`parted`: `line_groups.parted(segments)`, which the caller computes
    once), whatever the punctuation says."""
    if end_idx >= len(segments) - 1:
        return True
    if parted is not None and parted[end_idx]:
        return False
    current = segments[end_idx]
    nxt = segments[end_idx + 1]
    if SENTENCE_END_RE.search(current.text.strip()):
        return True
    return (nxt.start - current.end) >= max_gap_sec


def overlap_count_for_boundary(
    segments: Sequence[SubtitleSegment],
    cut_idx: int,
    *,
    window_seconds: float = OVERLAP_WINDOW_SECONDS,
) -> int:
    """Segments re-included before ``cut_idx``: all starting within the last
    ``window_seconds`` before the cut. Purely content-driven (v13): a big gap
    before the cut correctly yields 0 — stitching must not span it, and
    continuity is the preceding-context block's job. Callers clamp the result
    so the previous window still makes progress."""
    if cut_idx <= 0:
        return 0
    cut_start = segments[cut_idx].start
    count = 0
    for idx in range(cut_idx - 1, -1, -1):
        if cut_start - segments[idx].start <= window_seconds:
            count += 1
        else:
            break
    return count


def preceding_context_for_boundary(
    segments: Sequence[SubtitleSegment],
    start_idx: int,
    *,
    max_segments: int = PRECEDING_CONTEXT_MAX_SEGMENTS,
) -> List[SubtitleSegment]:
    """Up to ``max_segments`` raw segments before ``start_idx`` (the window's
    first segment, overlap included). Fixed count, deliberately no gap-stop:
    after a hard gap the new window is where cold-start risk peaks, and the
    (mostly negative) rendered timestamps let the model judge staleness."""
    if start_idx <= 0:
        return []
    return list(segments[max(0, start_idx - max_segments) : start_idx])


def estimate_window_budget(
    segments: Sequence[SubtitleSegment],
    *,
    audio_seconds: float | None = None,
    context_tokens: int = 0,
    prompt_tokens: int = 0,
    counter: TokenCounter | None = None,
    limits: ModelLimits = DEFAULT_LIMITS,
    profile: TranslationProfile = DEFAULT_PROFILE,
    side_track_text: str = "",
) -> CorrectionBudget:
    """``side_track_text``: the window's `<side_tracks>` body, which costs input in full, no output, and
    1/3 against the quality cap (`CorrectionBudget.guard_tokens`)."""
    counter = counter or default_token_counter()
    subtitle_text = render_segments_as_csv(segments)
    srt_tokens = counter.count_text(subtitle_text)
    side_tokens = counter.count_text(side_track_text) if side_track_text else 0
    if audio_seconds is None:
        # Fallback: segment span. Window planning passes the clip duration
        # (padding included) so the estimate matches what is actually billed.
        audio_seconds = max(0.0, line_groups.run_end(segments) - segments[0].start) if segments else 0.0
    audio_tokens = (
        counter.count_audio_seconds(audio_seconds)
        if profile.correction_use_audio
        else 0
    )
    video_tokens = (
        math.ceil(
            audio_seconds
            * video_tokens_per_second(
                high_resolution=limits.video_high_resolution
            )
        )
        if profile.correction_use_video
        else 0
    )
    input_tokens = srt_tokens + side_tokens + audio_tokens + video_tokens + context_tokens + prompt_tokens
    return build_correction_budget(
        input_tokens=input_tokens,
        subtitle_input_tokens=srt_tokens,
        side_track_tokens=side_tokens,
        token_counter_source=counter.source,
        profile=profile,
    )


def _segment_masses(
    segments: Sequence[SubtitleSegment],
    counter: TokenCounter,
    media_rate: float,
    side_tracks: SideTracks | None = None,
) -> tuple[List[float], int, int]:
    """Per-segment planning mass: prorated CSV text tokens plus the media
    (audio/video) tokens of the timeline slice owned by the segment (up to the
    next start); the media rate is 0 on the text route. Returns the masses, the
    CSV's tokens and the side tracks' tokens.

    One countTokens call over the whole CSV, prorated by character share —
    the per-window real budget check catches any proration error.

    A side-track item weighs on the segment whose stretch (its start to the next
    one's, the last one's to its end) holds the item's start; items outside the
    run count nowhere, in the side tracks' tokens neither (a whole film's
    subtitles beside a short clip). Low rather than high on purpose: an
    overestimate makes windows smaller for good, while what this misses (items
    in a long silence inside a window) is small and the real budget check's
    replan catches it."""
    csv_text = render_segments_as_csv(segments)
    total_text_tokens = counter.count_text(csv_text)
    lines = csv_text.splitlines()
    char_total = sum(len(line) for line in lines) or 1
    n = len(segments)
    masses: List[float] = []
    for idx, (segment, line) in enumerate(zip(segments, lines)):
        text_mass = total_text_tokens * (len(line) / char_total)
        if idx + 1 < n:
            span = max(0.0, segments[idx + 1].start - segment.start)
        else:
            span = max(0.0, segment.end - segment.start)
        masses.append(text_mass + media_rate * span)
    side_tokens = 0
    if side_tracks is not None and segments:
        end = line_groups.run_end(segments)
        rows = [(start, row) for start, row in item_rows(side_tracks) if segments[0].start <= start <= end]
        side_tokens = counter.count_text("\n".join(row for _start, row in rows)) if rows else 0
        side_chars = sum(len(row) for _start, row in rows) or 1
        starts = [segment.start for segment in segments]
        for start, row in rows:
            masses[bisect_left(starts, start + 1e-9) - 1] += side_tokens * len(row) / side_chars
    return masses, total_text_tokens, side_tokens


def _estimate_window_count(
    segments: Sequence[SubtitleSegment],
    *,
    total_text_tokens: int,
    total_mass: float,
    context_tokens: int,
    prompt_tokens: int,
    overlap_window_seconds: float,
    limits: ModelLimits,
    planning_limits: ModelLimits,
    profile: TranslationProfile,
    max_window_subtitle_tokens: int = 0,
    total_side_tokens: int = 0,
) -> int:
    from finesub.media.clips import CLIP_PAD_SECONDS

    n = len(segments)
    media_rate = media_tokens_per_second(profile, limits)
    avg_line_tokens = total_text_tokens / n
    total_span = max(0.0, line_groups.run_end(segments) - segments[0].start)
    overlap_count_est = (
        n * overlap_window_seconds / total_span if total_span > 0 else float(n)
    )
    overlap_text_tokens = overlap_count_est * avg_line_tokens
    overlap_media_tokens = media_rate * overlap_window_seconds
    pad_media_tokens = media_rate * 2 * CLIP_PAD_SECONDS

    # Output constraint: k x c x csv_tokens must fit the planning budget; the
    # quality guardrail caps the window's <asr_result> input below whatever
    # the output coefficient alone would allow (longer inputs degrade quality
    # even when the output fits). <=0 disables the cap. Side tracks are not
    # output; against the guardrail they weigh 1/3.
    coefficient_cap = planning_limits.output_limit / (
        profile.output_scale * profile.output_coefficient
    )
    k_out = math.ceil(
        total_text_tokens / max(1.0, coefficient_cap - overlap_text_tokens)
    )
    if max_window_subtitle_tokens > 0:
        k_out = max(k_out, math.ceil(
            guard_tokens(total_text_tokens, total_side_tokens)
            / max(1.0, max_window_subtitle_tokens - overlap_text_tokens)
        ))
    input_capacity = (
        limits.prompt_input_limit
        - context_tokens
        - prompt_tokens
        - overlap_text_tokens
        - overlap_media_tokens
        - pad_media_tokens
    )
    k_in = math.ceil(total_mass / max(1.0, input_capacity))
    k_audio = 1
    if cap := audio_seconds_cap(profile, limits):
        k_audio = math.ceil(total_span / max(1.0, cap - overlap_window_seconds - 2 * CLIP_PAD_SECONDS))
    return max(1, k_out, k_in, k_audio)


def _place_cuts(
    segments: Sequence[SubtitleSegment],
    prefix: Sequence[float],
    k: int,
) -> tuple[List[int], dict[int, str]]:
    """Place k-1 cuts (index of the next window's first core segment) near the
    even mass targets, snapped to the closest reasonable boundary in radius."""
    n = len(segments)
    total = prefix[n]
    radius = max(1, math.ceil(0.4 * n / k))
    cuts: List[int] = []
    reasons: dict[int, str] = {}
    prev_cut = 0
    parted = line_groups.parted(segments)
    for j in range(1, k):
        target = total * j / k
        lo_bound = prev_cut + 1
        if lo_bound > n - 1:
            break
        pos = bisect_left(prefix, target)
        center = min(max(pos, lo_bound), n - 1)
        if lo_bound <= pos - 1 <= n - 1 and abs(prefix[pos - 1] - target) < abs(
            prefix[center] - target
        ):
            center = pos - 1
        chosen: int | None = None
        for offset in range(0, radius + 1):
            candidates = (center,) if offset == 0 else (center + offset, center - offset)
            for cand in candidates:
                if lo_bound <= cand <= n - 1 and is_reasonable_boundary(segments, cand - 1, parted=parted):
                    chosen = cand
                    break
            if chosen is not None:
                break
        if chosen is not None:
            cut = chosen
            reasons[cut] = "even_sentence_or_gap_boundary"
        else:
            cut = center
            reasons[cut] = "forced_even_boundary"
        cuts.append(cut)
        prev_cut = cut
    return cuts, reasons


def _build_windows(
    segments: Sequence[SubtitleSegment],
    cuts: Sequence[int],
    reasons: dict[int, str],
    *,
    context_tokens: int,
    prompt_tokens: int,
    overlap_window_seconds: float,
    counter: TokenCounter,
    limits: ModelLimits,
    planning_limits: ModelLimits,
    audio_duration: float | None,
    profile: TranslationProfile,
    max_window_subtitle_tokens: int = 0,
    side_tracks: SideTracks | None = None,
) -> List[SubtitleWindow]:
    n = len(segments)
    bounds = [0, *cuts, n]
    global_first_id = segments[0].id
    global_last_id = segments[-1].id
    windows: List[SubtitleWindow] = []
    prev_start_idx = 0
    for w in range(len(bounds) - 1):
        core_start, core_end = bounds[w], bounds[w + 1]
        if w == 0:
            start_idx = core_start
            overlap: List[SubtitleSegment] = []
        else:
            count = overlap_count_for_boundary(
                segments,
                core_start,
                window_seconds=overlap_window_seconds,
            )
            count = min(count, max(0, core_start - prev_start_idx - 1))
            start_idx = core_start - count
            overlap = list(segments[start_idx:core_start])
        window_segments = list(segments[start_idx:core_end])
        clip_start, clip_end = compute_clip_range(
            window_segments,
            global_first_id=global_first_id,
            global_last_id=global_last_id,
            audio_duration=audio_duration,
        )
        budget = estimate_window_budget(
            window_segments,
            audio_seconds=clip_end - clip_start,
            context_tokens=context_tokens,
            prompt_tokens=prompt_tokens,
            counter=counter,
            limits=limits,
            profile=profile,
            side_track_text=_side_text(side_tracks, clip_start, clip_end),
        )
        try:
            validate_correction_budget(budget, limits=planning_limits)
            audio_cap = audio_seconds_cap(profile, limits)
            if audio_cap and clip_end - clip_start > audio_cap:
                raise TokenBudgetError(f"Window clip is {clip_end - clip_start:.0f} s, over the {audio_cap} s of audio a call holds")
            if max_window_subtitle_tokens > 0 and (
                budget.guard_tokens > max_window_subtitle_tokens
            ):
                raise TokenBudgetError(
                    "Window <asr_result> (side tracks at a third) exceeds max_window_subtitle_tokens: "
                    f"{budget.guard_tokens} > {max_window_subtitle_tokens}"
                )
        except TokenBudgetError:
            if len(window_segments) == 1:
                raise ValueError(
                    f"Segment {window_segments[0].id} cannot fit in a correction window."
                ) from None
            raise
        windows.append(
            SubtitleWindow(
                chunk_id=f"{w + 1:04d}",
                segments=window_segments,
                overlap_segments=overlap,
                boundary_reason=reasons.get(core_end, "final_window"),
                budget=budget,
                clip_start=clip_start,
                clip_end=clip_end,
                preceding_segments=preceding_context_for_boundary(segments, start_idx),
                side_tracks=side_tracks,
            )
        )
        prev_start_idx = start_idx
    return windows


def plan_correction_windows(
    segments: Sequence[SubtitleSegment],
    *,
    context_tokens: int = 0,
    prompt_tokens: int = 0,
    overlap_window_seconds: float = OVERLAP_WINDOW_SECONDS,
    planning_output_limit: int | None = None,
    counter: TokenCounter | None = None,
    limits: ModelLimits = DEFAULT_LIMITS,
    audio_duration: float | None = None,
    profile: TranslationProfile = DEFAULT_PROFILE,
    report_sink: dict | None = None,
    max_window_subtitle_tokens: int | None = None,
    side_tracks: SideTracks | None = None,
) -> List[SubtitleWindow]:
    """Plan near-even correction windows.

    Estimates the window count from prorated token mass, places cuts at even
    mass targets snapped to reasonable boundaries, and validates every window
    against the real countTokens budget. Any over-budget window restarts the
    placement with one more window (evenness preserved), bounded at +16.

    ``planning_output_limit`` defaults to the profile-independent window output
    budget ``0.9 x output_limit - 5000``; the per-profile coefficient turns it
    into the CSV token cap.

    ``max_window_subtitle_tokens`` caps a single window's ``<asr_result>`` CSV
    input (core + overlap rows), as a quality guardrail independent of the
    output budget: beyond it, translation quality drops even when the output
    would fit. ``None`` falls back to ``limits.max_window_subtitle_tokens``;
    ``<= 0`` disables the cap. Every planning call site (research, artifacts,
    correction) must resolve the same value or the window plans silently
    disagree on window ids.

    ``report_sink`` (if given) is filled with ``estimated_windows`` /
    ``planned_windows`` / ``replan_attempts`` / ``last_over_budget_error`` so
    callers can surface budget-driven window shrinking in the task report.

    ``side_tracks``: the task's file, when its recorded choice uses them: in
    the planning mass in full, against the guardrail at 1/3, carried by every
    window. Every planning call site passes the same, like the cap."""
    if not segments:
        return []
    counter = counter or default_token_counter()
    if planning_output_limit is None:
        planning_output_limit = window_output_budget(limits)
    planning_limits = (
        replace(limits, output_limit=min(limits.output_limit, planning_output_limit))
        if planning_output_limit > 0
        else limits
    )
    max_window_subtitle_tokens = effective_window_subtitle_cap(
        max_window_subtitle_tokens, limits
    )
    n = len(segments)
    masses, total_text_tokens, total_side_tokens = _segment_masses(
        segments, counter, media_tokens_per_second(profile, limits), side_tracks
    )
    prefix = [0.0]
    for mass in masses:
        prefix.append(prefix[-1] + mass)
    k0 = _estimate_window_count(
        segments,
        total_text_tokens=total_text_tokens,
        total_mass=prefix[n],
        context_tokens=context_tokens,
        prompt_tokens=prompt_tokens,
        overlap_window_seconds=overlap_window_seconds,
        limits=limits,
        planning_limits=planning_limits,
        profile=profile,
        max_window_subtitle_tokens=max_window_subtitle_tokens,
        total_side_tokens=total_side_tokens,
    )
    k0 = min(k0, n)
    max_k = min(n, k0 + 16)
    last_error: Exception | None = None
    for k in range(k0, max_k + 1):
        cuts, reasons = _place_cuts(segments, prefix, k)
        try:
            windows = _build_windows(
                segments,
                cuts,
                reasons,
                context_tokens=context_tokens,
                prompt_tokens=prompt_tokens,
                overlap_window_seconds=overlap_window_seconds,
                counter=counter,
                limits=limits,
                planning_limits=planning_limits,
                audio_duration=audio_duration,
                profile=profile,
                max_window_subtitle_tokens=max_window_subtitle_tokens,
                side_tracks=side_tracks,
            )
        except TokenBudgetError as exc:
            # Some window is over budget at this k; re-place all cuts with one
            # more window so the split stays even. Plain ValueError (a single
            # segment that cannot fit at all) propagates.
            last_error = exc
            continue
        if report_sink is not None:
            report_sink.update(
                estimated_windows=k0,
                planned_windows=k,
                replan_attempts=k - k0,
                last_over_budget_error=str(last_error) if last_error else "",
            )
        return windows
    raise ValueError(
        f"Could not plan correction windows within budget after {max_k - k0 + 1} "
        f"attempts (k={k0}..{max_k}): {last_error}"
    )


def split_window_in_half(
    window: SubtitleWindow,
    *,
    overlap_window_seconds: float = OVERLAP_WINDOW_SECONDS,
    counter: TokenCounter | None = None,
    limits: ModelLimits = DEFAULT_LIMITS,
    global_first_id: str = "",
    global_last_id: str = "",
    audio_duration: float | None = None,
    profile: TranslationProfile = DEFAULT_PROFILE,
    context_tokens: int = 0,
    prompt_tokens: int = 0,
) -> tuple[SubtitleWindow, SubtitleWindow] | None:
    """Split a window into two overlapping halves for truncation retries.

    The split point is the reasonable boundary nearest to the middle; the
    halves share the same dynamic overlap as planned windows. Each half gets
    its own audio clip range (edge pads keyed by the global first/last segment
    ids). Returns ``None`` when the window cannot be split.
    """

    segments = window.segments
    n = len(segments)
    if n < 2:
        return None

    # Candidate end index of the first half, searched outward from the middle.
    middle = (n - 1) / 2
    candidates = sorted(range(0, n - 1), key=lambda idx: abs(idx - middle))
    parted = line_groups.parted(segments)
    first_end = next(
        (idx for idx in candidates if is_reasonable_boundary(segments, idx, parted=parted)),
        int(middle),
    )
    first_end = max(0, min(first_end, n - 2))

    overlap_count = overlap_count_for_boundary(
        segments,
        first_end + 1,
        window_seconds=overlap_window_seconds,
    )
    effective_overlap = min(overlap_count, first_end + 1)
    second_start = first_end + 1 - effective_overlap
    if second_start <= 0:
        second_start = first_end + 1
        effective_overlap = 0

    first_segments = list(segments[: first_end + 1])
    second_segments = list(segments[second_start:])
    # Preceding context: -a inherits the parent's; -b looks back across the
    # parent's own segments (and, if the split point is close to the parent's
    # start, on into the parent's preceding lines).
    extended = list(window.preceding_segments) + list(segments)
    second_preceding = preceding_context_for_boundary(
        extended, len(window.preceding_segments) + second_start
    )

    def _half(
        chunk_suffix: str,
        half_segments: List[SubtitleSegment],
        overlap: List[SubtitleSegment],
        reason: str,
        preceding: List[SubtitleSegment],
    ) -> SubtitleWindow:
        clip_start, clip_end = compute_clip_range(
            half_segments,
            global_first_id=global_first_id,
            global_last_id=global_last_id,
            audio_duration=audio_duration,
        )
        return SubtitleWindow(
            chunk_id=f"{window.chunk_id}{chunk_suffix}",
            segments=half_segments,
            overlap_segments=overlap,
            boundary_reason=reason,
            budget=estimate_window_budget(
                half_segments,
                audio_seconds=clip_end - clip_start,
                context_tokens=context_tokens,
                prompt_tokens=prompt_tokens,
                counter=counter,
                limits=limits,
                profile=profile,
                side_track_text=_side_text(window.side_tracks, clip_start, clip_end),
            ),
            clip_start=clip_start,
            clip_end=clip_end,
            preceding_segments=preceding,
            grouped=window.grouped,
            length_scale=window.length_scale,
            filler_tier=window.filler_tier,
            side_tracks=window.side_tracks,
            speakers=window.speakers,
        )

    # When first_end falls inside the parent's overlap, -a is all overlap (its answer is dropped at the splice)
    # and -b's core starts inside the parent's overlap, so -b replaces the earlier window's rows there: newest
    # wins on that stretch. Only a small window halved inside its first 30 s does this; left as is.
    first = _half(
        "-a",
        first_segments,
        window.overlap_segments,
        "split_retry_first_half",
        list(window.preceding_segments),
    )
    second = _half(
        "-b",
        second_segments,
        list(segments[second_start : first_end + 1]),
        "split_retry_second_half",
        second_preceding,
    )
    return first, second
