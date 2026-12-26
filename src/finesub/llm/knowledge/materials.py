"""Structured evidence materials for the unified knowledge update.

Builds the per-window CSV packs described in docs/knowledge.md
§1.4: for every correction window (by post-stitch ownership, so nothing is
duplicated across the physical window overlaps) the pack groups

- ``context_slice``   — the research context for that window,
- ``feedback_slice``  — the window's ``task_update_feedback``,
- ``window_csv``      — one row per final row (annotated.csv overlaid with the postprocessed final
                        SRT's timing/translation), the ASR text of the sources it merged in its ``raw``
                        cell (from ``*-stable.json`` as the correction read them,
                        `chunking.load_product_segments`), and a ``discard`` row for each source no
                        final row covers: the raw and the product of a line side by side. A source
                        whose text the speaker judge heard and the ASR did not write (a filled row, an
                        inserted line) opens with ``HEARD_MARK``, so its difference from the product
                        is not taken for an ASR mishearing,
- ``refined_csv``     — (refined mode only) the user-refined SRT rows whose
                        time range falls into the window.

Packs are then chunked (`plan_knowledge_chunks`, the budget from `update._plan_chunks`) so what travels with
the windows stays under the chunk budget; chunk boundaries always sit on window boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from ..chunking import (
    SubtitleSegment,
    _format_csv_seconds,
    load_product_segments,
)
from ..output_protocol import (
    KIND_INSERT,
    KIND_MEDIA,
    KIND_SUB,
    _parse_conf,
    split_annotated_row,
)
from ..side_tracks.tracks import NOTE_MARK
from ..text_cells import decode_text_cell, encode_text_cell
from .feedback import (
    UNSEARCHED_ARTIFACT_KIND,
    FeedbackAggregate,
    aggregate_task_update_feedback,
    iter_task_artifacts,
)
from ..prompts import ContextPack
from ..research import load_research_context
from ..routing.config import DEFAULT_LIMITS
from finesub.subtitles.model import SrtSegment, parse_srt


# §1.7: the material travelling with a chunk's windows (CSV, feedback, context slices) per LLM call, when no route declaration says otherwise (the
# knowledge group's rows may each state their own: `routing.config.QUALITY_CAPS`).
KNOWLEDGE_CHUNK_TOKEN_BUDGET = DEFAULT_LIMITS.knowledge_chunk_tokens

# Evidence modes (§1.3).
MODE_ARTIFACTS_ONLY = "artifacts_only"
MODE_REFINED_ALIGNED = "refined_aligned"

# Pseudo window used when no executed-window metadata is available (degraded
# artifacts_only runs): all rows form one pack.
FALLBACK_WINDOW_ID = "all"

#: Both blocks open with a header naming their columns (`fragment_knowledge_update_inputs_v1.md` names the
#: same). No `char_count` (cold read round 4, P446), no `gap` and no `duration` (the start and end seconds say
#: them): no knowledge-update rule reads them.
WINDOW_CSV_HEADER = "# type|position|start|end|raw|corrected|translation|conf|note"
REFINED_CSV_HEADER = "# start|end|text"
#: A source no final row covers: the correction dropped it.
KIND_DISCARD = "discard"
#: Opens each source's text in the ``raw`` cell of a row that merged several.
SOURCE_OPEN, SOURCE_CLOSE = "⟦", "⟧"


# ---------------------------------------------------------------------------
# Final rows: annotated.csv + final SRT overlay


@dataclass(frozen=True)
class FinalRow:
    """One final subtitle row: annotated.csv columns + overlaid timing.

    ``start``/``end``/``translation`` come from the postprocessed final SRT
    (same index, 1:1 — annotated.csv and the SRT render from the same stitched
    segment list and postprocess never adds/removes/reorders entries).
    ``corrected`` is NOT
    overlaid: corrected.srt skips postprocess, so the model's original
    correction is preserved. ``sub`` rows anchor on their ``source_ids`` (one
    final row may merge several raw rows); ``insert`` rows have none.
    """

    kind: str
    source_ids: tuple[str, ...]
    corrected: str
    translation: str
    conf: str | None
    note: str
    start: float
    end: float

    @property
    def is_insert(self) -> bool:
        return self.kind == KIND_INSERT

    @property
    def position(self) -> str:
        if self.is_insert:
            return f"{self.start:.1f},{max(0.0, self.end - self.start):.1f}"
        return ",".join(self.source_ids)


def _parse_annotated_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate((text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = split_annotated_row(line)
        if fields is None:
            raise ValueError(f"annotated.csv line {line_no} has too few fields: {line!r}")
        try:
            float(fields.duration.strip())
        except ValueError:
            # Columns are positional now, so an older layout lands its text in
            # the numeric cells instead of shifting quietly — fail loudly and
            # ask for a re-run. annotated.csv is a correction-run artifact, so
            # regenerating it is always available.
            raise ValueError(
                f"annotated.csv line {line_no} has no numeric duration "
                "column; the file predates the current output contract — "
                "re-run the correction to regenerate it."
            )
        kind = fields.kind.strip().lower() or KIND_SUB
        source_ids: tuple[str, ...] = ()
        if kind != KIND_INSERT:
            # a `media` row stays one: the knowledge update reads its differences from raw as no mishearing
            kind = kind if kind == KIND_MEDIA else KIND_SUB
            source_ids = tuple(
                part.strip() for part in fields.position.split(",") if part.strip()
            )
        rows.append(
            {
                "kind": kind,
                "source_ids": source_ids,
                "corrected": decode_text_cell(fields.corrected),
                "translation": decode_text_cell(fields.translation),
                "conf": _parse_conf(fields.conf),
                "note": decode_text_cell(fields.note),
            }
        )
    return rows


def build_final_rows(annotated_text: str, final_srt_text: str,
                     lines: Sequence[SubtitleSegment] = ()) -> list[FinalRow]:
    """Overlay the final SRT onto annotated.csv rows by index (1:1).

    A task whose style hid the background media's lines (`side_tracks.tracks.media_lines_hidden`) wrote its `media`
    rows into annotated.csv and not into the SRT. Whether it did is read off the two files (the counts), not the
    style, which may have changed since: such a row stays a final row, timed from its source ``lines`` (its
    first source's start to its last one's end)."""

    annotated = _parse_annotated_rows(annotated_text)
    srt_segments = parse_srt(final_srt_text)
    shown = annotated
    if len(annotated) != len(srt_segments):
        shown = [row for row in annotated if row["kind"] != KIND_MEDIA]
        if len(shown) != len(srt_segments):
            raise ValueError(
                "annotated.csv and the final SRT disagree on row count "
                f"({len(annotated)} vs {len(srt_segments)}); they must come from "
                "the same correction run."
            )
    cues = iter(srt_segments)
    by_id = {line.id: line for line in lines}
    rows: list[FinalRow] = []
    for annotated_row in annotated:
        if len(shown) != len(annotated) and annotated_row["kind"] == KIND_MEDIA:
            # a source missing from the stable means the products and the stable are from different runs; the
            # row count check above already ties annotated to this SRT, so the hidden row's time is only shown
            sources = [by_id[i] for i in annotated_row["source_ids"] if i in by_id]
            rows.append(FinalRow(
                kind=KIND_MEDIA, source_ids=annotated_row["source_ids"], corrected=annotated_row["corrected"],
                translation=annotated_row["translation"], conf=annotated_row["conf"], note=annotated_row["note"],
                start=sources[0].start if sources else 0.0, end=sources[-1].end if sources else 0.0))
            continue
        srt_segment = next(cues)
        rows.append(
            FinalRow(
                kind=annotated_row["kind"],
                source_ids=annotated_row["source_ids"],
                corrected=annotated_row["corrected"],
                translation=srt_segment.text,
                conf=annotated_row["conf"],
                note=annotated_row["note"],
                start=srt_segment.start,
                end=srt_segment.end,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Executed windows (post-stitch ownership)


@dataclass(frozen=True)
class ExecutedWindow:
    chunk_id: str
    source_ids: tuple[str, ...]


def load_executed_windows(
    artifact_paths: Iterable[str | Path],
) -> list[ExecutedWindow]:
    """Committed correction windows in execution order, from task artifacts.

    A window counts as committed when its response validated and was not
    output-limited, or when it replayed from the resume cache
    (``correction_window_cached``). Re-appearances (reruns) keep the latest
    record but windows always complete in order, so order is stable.
    """

    windows: dict[str, tuple[str, ...]] = {}
    for record in iter_task_artifacts(artifact_paths):
        kind = record.get("kind")
        payload = record.get("payload")
        if not isinstance(payload, Mapping):
            continue
        if kind == "correction_window_cached":
            chunk_id = str(payload.get("chunk_id") or "")
            source_ids = tuple(str(item) for item in payload.get("source_ids") or ())
        elif kind == "correction_window_response":
            if not payload.get("validation_ok") or payload.get("output_limited"):
                continue
            chunk_id = str(payload.get("chunk_id") or "")
            window_meta = payload.get("window")
            if not isinstance(window_meta, Mapping):
                continue
            source_ids = tuple(
                str(item) for item in window_meta.get("source_ids") or ()
            )
        else:
            continue
        if not chunk_id or not source_ids:
            continue
        # Move-to-end so a rerun's replay order wins.
        windows.pop(chunk_id, None)
        windows[chunk_id] = source_ids
    return [
        ExecutedWindow(chunk_id=chunk_id, source_ids=source_ids)
        for chunk_id, source_ids in windows.items()
    ]


def load_unsearched_windows(artifact_paths: Iterable[str | Path]) -> frozenset[str]:
    """The windows whose committed answer was made without all its searches, its own or its background's, under
    `--accept-flawed` (`stages.correction.attempts._unsearched`): what they say of names nobody checked, so the
    knowledge update leaves them out (owner 2026-12-25). A later answer that passes takes a window off."""

    unsearched: set[str] = set()
    for record in iter_task_artifacts(artifact_paths):
        payload = record.get("payload")
        if not isinstance(payload, Mapping):
            continue
        if record.get("kind") == UNSEARCHED_ARTIFACT_KIND:
            unsearched.add(str(payload.get("chunk_id")))
        elif record.get("kind") == "correction_window_response" and payload.get("validation_ok"):
            unsearched.discard(str(payload.get("chunk_id")))
    return frozenset(unsearched)


# ---------------------------------------------------------------------------
# Window grouping (ownership partition)


@dataclass
class WindowGroup:
    """One window's owned evidence rows (non-overlapping across groups)."""

    chunk_id: str
    final_rows: list[FinalRow] = field(default_factory=list)
    raw_segments: list[SubtitleSegment] = field(default_factory=list)

    @property
    def start(self) -> float:
        starts = [seg.start for seg in self.raw_segments]
        starts += [row.start for row in self.final_rows]
        return min(starts) if starts else 0.0

    @property
    def end(self) -> float:
        ends = [seg.end for seg in self.raw_segments]
        ends += [row.end for row in self.final_rows]
        return max(ends) if ends else 0.0


def group_rows_by_window(
    final_rows: Sequence[FinalRow],
    windows: Sequence[ExecutedWindow],
    stable_segments: Sequence[SubtitleSegment],
) -> list[WindowGroup]:
    """Partition final rows and raw segments into per-window groups.

    Ownership follows the stitch semantics without replaying it: an id belongs
    to the FIRST executed window containing it (the overlap prefix of a window
    is the core of the one before it), a ``sub`` row to the owner of its first
    id, and its remaining ids follow the row so a row merged across a cut stays
    in one pack. Such a row's first id sits in the overlap, so it lands in
    the earlier window's pack -- text and raw ids still together.
    Raw ids no final row covers (rows the model dropped) still surface in
    their owner's pack, as ``discard`` rows. ``insert`` rows are assigned by time. With no
    window metadata everything lands in a single fallback group.
    """

    if not windows:
        windows = [
            ExecutedWindow(
                chunk_id=FALLBACK_WINDOW_ID,
                source_ids=tuple(segment.id for segment in stable_segments),
            )
        ]
    owner_index: dict[str, int] = {}
    for win_idx, window in enumerate(windows):
        for source_id in window.source_ids:
            owner_index.setdefault(source_id, win_idx)

    groups = [WindowGroup(chunk_id=window.chunk_id) for window in windows]
    segment_by_id = {segment.id: segment for segment in stable_segments}
    segment_order = {segment.id: idx for idx, segment in enumerate(stable_segments)}
    claimed_ids: set[str] = set()
    inserts: list[FinalRow] = []

    for row in final_rows:
        if row.is_insert:
            inserts.append(row)
            continue
        indices = [owner_index[sid] for sid in row.source_ids if sid in owner_index]
        target = indices[0] if indices else len(groups) - 1
        groups[target].final_rows.append(row)
        claimed_ids.update(row.source_ids)

    for group_idx, group in enumerate(groups):
        raw_ids = {sid for row in group.final_rows for sid in row.source_ids}
        raw_ids |= {
            sid
            for sid, owner in owner_index.items()
            if owner == group_idx and sid not in claimed_ids
        }
        group.raw_segments = sorted(
            (segment_by_id[sid] for sid in raw_ids if sid in segment_by_id),
            key=lambda segment: segment_order[segment.id],
        )

    non_empty = [group for group in groups if group.raw_segments or group.final_rows]
    for row in inserts:
        target = _group_for_time(non_empty, row.start, row.end)
        if target is not None:
            target.final_rows.append(row)
    for group in non_empty:
        group.final_rows.sort(key=lambda row: (row.start, row.end))
    return non_empty


def _overlap_seconds(start: float, end: float, other_start: float, other_end: float) -> float:
    return max(0.0, min(end, other_end) - max(start, other_start))


def _group_for_time(
    groups: Sequence[WindowGroup], start: float, end: float
) -> WindowGroup | None:
    """The group whose time range overlaps most; nearest when none overlaps."""

    if not groups:
        return None
    best = max(
        groups,
        key=lambda group: _overlap_seconds(start, end, group.start, group.end),
    )
    if _overlap_seconds(start, end, best.start, best.end) > 0:
        return best
    return min(
        groups,
        key=lambda group: min(
            abs(start - group.end), abs(group.start - end)
        ),
    )


#: Opens the raw text of a source the speaker judge heard (`fragment_knowledge_update_heard_v1.md` says so).
HEARD_MARK = "〔听〕"


@dataclass(frozen=True)
class WindowRow:
    """One ``<window_csv>`` row: a final row with the raw text of its sources, or a dropped source.

    ``raw`` is the cell as shown: one source's text, or each source's opened by ``⟦id⟧`` when the row merged
    several; a heard source's text opens with ``HEARD_MARK``. An ``insert`` row has none; a ``discard`` row
    has only ``raw`` and its source's own time.
    """

    kind: str
    position: str
    start: float
    end: float
    raw: str
    corrected: str = ""
    translation: str = ""
    conf: str | None = None
    note: str = ""


def window_rows(group: WindowGroup, heard: Collection[str] = ()) -> tuple[WindowRow, ...]:
    """The group's final rows and dropped sources as ``<window_csv>`` rows, by time; the sources in ``heard``
    (ids) open with ``HEARD_MARK``."""

    text = {
        segment.id: (HEARD_MARK if segment.id in heard else "") + segment.text
        for segment in group.raw_segments
    }
    # A row's source missing from the stable layer (annotated.csv out of step with it) leaves its text empty:
    # the two come from one correction run, so this is a broken task, not a case to render around.
    rows: list[WindowRow] = []
    covered: set[str] = set()
    for row in group.final_rows:
        covered.update(row.source_ids)
        if len(row.source_ids) == 1:
            raw = text.get(row.source_ids[0], "")
        else:
            raw = "".join(f"{SOURCE_OPEN}{sid}{SOURCE_CLOSE}{text.get(sid, '')}" for sid in row.source_ids)
        rows.append(WindowRow(
            kind=row.kind, position=row.position, start=row.start, end=row.end, raw=raw,
            corrected=row.corrected, translation=row.translation, conf=row.conf, note=row.note,
        ))
    rows += [
        WindowRow(kind=KIND_DISCARD, position=segment.id, start=segment.start, end=segment.end, raw=text[segment.id])
        for segment in group.raw_segments
        if segment.id not in covered
    ]
    return tuple(sorted(rows, key=lambda row: (row.start, row.end)))


def render_window_csv(rows: Sequence[WindowRow]) -> str:
    lines = [WINDOW_CSV_HEADER]
    for row in rows:
        lines.append(
            "|".join(
                (
                    row.kind,
                    row.position,
                    _format_csv_seconds(row.start),
                    _format_csv_seconds(row.end),
                    encode_text_cell(row.raw),
                    encode_text_cell(row.corrected),
                    encode_text_cell(row.translation),
                    "" if row.conf is None else str(row.conf),
                    encode_text_cell(row.note),
                )
            )
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# refined_csv (refined_aligned mode only)


def load_refined_segments(text: str) -> list[SrtSegment]:
    """Parse a user-refined SRT and re-sort by start time.

    Refined files may carry broken indices and overlapping annotation
    subtitles; sorting by time is the only normalization (per design J the
    remaining noise is disclosed to the model in the prompt, not cleaned).
    """

    return sorted(parse_srt(text), key=lambda segment: (segment.start, segment.end))


def split_refined_by_window(
    refined_segments: Sequence[SrtSegment],
    groups: Sequence[WindowGroup],
) -> dict[str, list[SrtSegment]]:
    """Assign each refined row to exactly one window group by time overlap."""

    assignment: dict[str, list[SrtSegment]] = {group.chunk_id: [] for group in groups}
    for segment in refined_segments:
        target = _group_for_time(groups, segment.start, segment.end)
        if target is not None:
            assignment[target.chunk_id].append(segment)
    return assignment


def render_refined_csv(segments: Sequence[SrtSegment]) -> str:
    lines = [REFINED_CSV_HEADER]
    for segment in segments:
        lines.append(
            "|".join(
                (
                    _format_csv_seconds(segment.start),
                    _format_csv_seconds(segment.end),
                    encode_text_cell(segment.text),
                )
            )
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Window packs and chunk planning


@dataclass(frozen=True)
class WindowMaterials:
    """All rendered blocks of one window pack."""

    chunk_id: str
    start: float
    end: float
    context_slice: str
    feedback_slice: str
    rows: tuple[WindowRow, ...]
    refined_csv: str = ""
    #: some source's raw text opens with ``HEARD_MARK``
    heard: bool = False
    #: some final row is the background media's own line or follows a side track (`side_tracks.tracks.NOTE_MARK`)
    side_track: bool = False

    @property
    def window_csv(self) -> str:
        return render_window_csv(self.rows)

    @property
    def raw_text(self) -> str:
        """What the ASR wrote in this window, a line per row (``HEARD_MARK`` and ``⟦id⟧`` included)."""
        return "\n".join(row.raw for row in self.rows if row.raw)

    @property
    def product_text(self) -> str:
        """What the run delivered in this window: every row's ``corrected``, ``translation`` and ``note``."""
        return "\n".join(
            cell for row in self.rows for cell in (row.corrected, row.translation, row.note) if cell
        )

    @property
    def csv_text(self) -> str:
        return f"{self.window_csv}{self.refined_csv}"

    def pack_text(self) -> str:
        parts = [
            f"--- window {self.chunk_id} "
            f"[{_format_csv_seconds(self.start)}s – {_format_csv_seconds(self.end)}s] ---",
            f"<context_slice>\n{self.context_slice.strip() or '（无）'}\n</context_slice>",
            f"<feedback_slice>\n{self.feedback_slice.strip() or '（无）'}\n</feedback_slice>",
            f"<window_csv>\n{self.window_csv.strip()}\n</window_csv>",
        ]
        if self.refined_csv:
            parts.append(f"<refined_csv>\n{self.refined_csv.strip()}\n</refined_csv>")
        return "\n".join(parts)


@dataclass(frozen=True)
class KnowledgeChunk:
    """One knowledge-update LLM call's worth of window packs."""

    index: int
    windows: tuple[WindowMaterials, ...]
    #: what travels with the windows (`WindowMaterials.pack_text`), as planned; 0 for a half of a split chunk
    material_tokens: int

    @property
    def window_ids(self) -> tuple[str, ...]:
        return tuple(window.chunk_id for window in self.windows)

    def packs_text(self) -> str:
        return "\n\n".join(window.pack_text() for window in self.windows)

    def input_hash_payload(self) -> dict[str, Any]:
        """Chunk identity for the apply ledger: material text only.

        Deliberately excludes the KB-entry excerpt (it changes as earlier
        chunks apply) so a rerun recognizes an already-applied chunk.
        """

        return {
            "window_ids": list(self.window_ids),
            "packs_sha_source": self.packs_text(),
        }


def plan_knowledge_chunks(
    window_materials: Sequence[WindowMaterials],
    *,
    count_tokens: Callable[[str], int],
    token_budget: int = KNOWLEDGE_CHUNK_TOKEN_BUDGET,
) -> list[KnowledgeChunk]:
    """Sequentially group window packs so what travels with them (`WindowMaterials.pack_text`: the CSVs, the
    feedback and context slices) stays under ``token_budget``.

    Cuts only on window boundaries and never overlaps chunks. A single window
    over the budget still becomes its own chunk (windows are never split);
    the assembled-prompt hard check downstream is the final guard.
    """

    chunks: list[KnowledgeChunk] = []
    current: list[WindowMaterials] = []
    current_tokens = 0

    def close() -> None:
        chunks.append(KnowledgeChunk(index=len(chunks), windows=tuple(current), material_tokens=current_tokens))

    for materials in window_materials:
        tokens = count_tokens(materials.pack_text())
        if current and current_tokens + tokens > token_budget:
            close()
            current = []
            current_tokens = 0
        current.append(materials)
        current_tokens += tokens
    if current:
        close()
    return chunks


# ---------------------------------------------------------------------------
# Top-level assembly


@dataclass(frozen=True)
class KnowledgeMaterials:
    """Everything the unified knowledge update needs, ready for prompting; the update cuts the windows into
    chunks (`plan_knowledge_chunks`) once it knows how much the rest of its prompt takes."""

    mode: str
    windows: tuple[WindowMaterials, ...]
    feedback: FeedbackAggregate
    general_context: str
    warnings: tuple[str, ...] = ()

    @property
    def window_count(self) -> int:
        return len(self.windows)


def _load_context_pack(path: str | Path | None) -> ContextPack:
    if not path:
        return ContextPack()
    context_path = Path(path).expanduser()
    if not context_path.exists():
        return ContextPack()
    # Same rule as the correction side (``research.load_research_context``): a
    # note without a source range cannot be placed on any window, so the pack is
    # rejected rather than quietly contributing general context alone.
    return load_research_context(context_path)


def build_knowledge_materials(
    *,
    stable_json: str | Path,
    annotated_csv: str | Path,
    final_srt: str | Path,
    research_context: str | Path | None = None,
    artifact_dirs: Sequence[str | Path] = (),
    refined_srt: str | Path | None = None,
) -> KnowledgeMaterials:
    """Load task outputs and assemble the window packs."""

    warnings: list[str] = []
    stable_segments, layer = load_product_segments(stable_json)
    heard = frozenset(line.id for line in layer.lines if line.heard)
    final_rows = build_final_rows(
        Path(annotated_csv).expanduser().read_text(encoding="utf-8"),
        Path(final_srt).expanduser().read_text(encoding="utf-8"),
        stable_segments,
    )
    windows = load_executed_windows(artifact_dirs)
    if not windows:
        warnings.append(
            "no executed-window metadata in task artifacts; using one fallback window"
        )
    feedback = aggregate_task_update_feedback(artifact_dirs)
    if feedback.is_empty:
        warnings.append(
            "no task_update_feedback artifacts found; knowledge hints are empty "
            "(was the task run with feedback collection enabled?)"
        )
    warnings.extend(feedback.warnings)
    context_pack = _load_context_pack(research_context).with_source_order(layer.reading_order())

    groups = group_rows_by_window(final_rows, windows, stable_segments)
    refined_assignment: dict[str, list[SrtSegment]] = {}
    mode = MODE_ARTIFACTS_ONLY
    if refined_srt is not None:
        mode = MODE_REFINED_ALIGNED
        refined_segments = load_refined_segments(
            Path(refined_srt).expanduser().read_text(encoding="utf-8")
        )
        refined_assignment = split_refined_by_window(refined_segments, groups)

    # Out only now: their rows are theirs, not the next window's.
    unsearched = load_unsearched_windows(artifact_dirs)
    left_out = [group.chunk_id for group in groups if group.chunk_id in unsearched]
    if left_out:
        warnings.append(f"联网搜索有没搜成的、按 --accept-flawed 放行的窗口不进知识更新：{'、'.join(left_out)}")
        groups = [group for group in groups if group.chunk_id not in unsearched]

    window_materials = [
        WindowMaterials(
            chunk_id=group.chunk_id,
            start=group.start,
            end=group.end,
            context_slice=context_pack.window_context_for_source_ids(
                [segment.id for segment in group.raw_segments],
                chunk_id=group.chunk_id,
            ),
            feedback_slice=feedback.feedback_slice_text(group.chunk_id),
            rows=window_rows(group, heard),
            heard=any(segment.id in heard for segment in group.raw_segments),
            side_track=any(row.kind == KIND_MEDIA or NOTE_MARK in row.note for row in group.final_rows),
            refined_csv=(
                render_refined_csv(refined_assignment[group.chunk_id])
                if refined_assignment.get(group.chunk_id)
                else ""
            ),
        )
        for group in groups
    ]
    return KnowledgeMaterials(
        mode=mode,
        windows=tuple(window_materials),
        feedback=feedback,
        general_context=context_pack.searched().general_text_whole(),
        warnings=tuple(warnings),
    )
