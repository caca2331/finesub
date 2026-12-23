"""`--accept-flawed`: what a correction window becomes once its retries ran out.

A rejected answer is rarely wrong all through. `salvage` keeps the rows that pass and gives every source they
leave out a row of its own text, so the window accounts for each source exactly once and everything after it
(stitching, the SRT, the per-speaker files) reads an ordinary answer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict

from ...chunking import SubtitleWindow, WindowIdMap
from ...output_protocol import (
    KIND_DISCARD,
    KIND_SUB,
    CsvValidationResult,
    correction_output_header,
    output_row_spec,
    row_ids,
    validate_correction_window_output,
    validate_window_as,
    with_placeholder,
)
from ...output_tags import find_top_level_tag_blocks
from ...prompt_variants import CorrectionVariant, for_window, grouped_variant, resolve_variant
from ...text_cells import encode_text_cell

#: The note on a row that shows its source text.
UNCORRECTED_NOTE = "未纠错：重试用尽，照用识别原文"

#: A run stops once this many of its answered windows were accepted flawed and they are more than half of those
#: (`CorrectionRun.note_accepted`).
BATCH_LEAST = 3


class FlawedBatchError(RuntimeError):
    """Most of a run's windows ended flawed: the model or a setting is wrong, not the material. ``retryable`` False:
    the batch runner's own rerun would only spend the same calls again (`scheduler.run_batch`)."""

    retryable = False


@dataclass(frozen=True)
class Salvage:
    """A complete answer made of a rejected one. ``uncorrected``: the source ids showing their own text."""

    content: str
    validation: CsvValidationResult
    uncorrected: tuple[str, ...] = ()


def salvage(content: str, window: SubtitleWindow, variant: CorrectionVariant) -> Salvage | None:
    """``content`` with its bad rows replaced; every source's own text where the answer as a whole cannot be
    trusted (a placeholder, almost everything discarded, no readable block; ``content`` = "" asks for that
    outright). None when not even that passes."""

    taken = validate_correction_window_output(content, window, variant=variant, flawed=True)
    if taken.ok:
        return Salvage(content, taken)
    served = for_window(variant, window)
    reads = [(window, served)]
    if window.speakers is not None:  # an answer without the `spk` column reads as the cell's own set's
        reads.append((replace(window, speakers=None), resolve_variant(served.base)))
    made = [_composed(content, window, read_as, _passed_rows(content, seen, read_as)) for seen, read_as in reads]
    made.sort(key=lambda one: len(one[1]))  # the reading that keeps more of the answer
    for text, uncorrected in (*made, _composed("", window, served, {})):
        result = validate_correction_window_output(text, window, variant=variant, flawed=True)
        if result.ok:
            return Salvage(text, result, uncorrected)
    return None


def _passed_rows(content: str, window: SubtitleWindow, variant: CorrectionVariant) -> Dict[int, tuple[str, int]]:
    """The answer's rows that pass, by the window position (from 1) of their first source: the row and how many
    sources it stands for. None of them where the ones that pass are a placeholder answer."""

    read = validate_window_as(content, window, variant, flawed=True)
    if not with_placeholder(replace(read, ok=True), window.segments).ok:
        return {}
    kept = [(row.raw, row_ids(row.raw)) for row in read.rows if row.ok and row.kind in (KIND_SUB, KIND_DISCARD)]
    return {int(ids[0]): (raw, len(ids)) for raw, ids in kept}


def _composed(content: str, window: SubtitleWindow, variant: CorrectionVariant,
              rows: Dict[int, tuple[str, int]]) -> tuple[str, tuple[str, ...]]:
    """``rows`` in one `<translated>` block, a row of its own text for every source between them, and those sources."""

    variant = grouped_variant(variant) if window.grouped else variant
    columns = output_row_spec(start=variant.output_has_start, spk=variant.tracked)
    lines, uncorrected = [correction_output_header(variant)], []
    position, segments = 1, WindowIdMap.from_window(window).localize_segments(window.segments)
    while position <= len(segments):
        if position in rows:
            raw, count = rows[position]
            lines.append(raw)
            position += count
            continue
        segment = segments[position - 1]
        text = encode_text_cell(segment.text)
        cells = {"kind": KIND_SUB, "position": segment.id, "start": f"{segment.start - window.clip_start:.1f}",
                 "corrected": text, "translation": text, "conf": "low", "note": UNCORRECTED_NOTE}
        lines.append("|".join(cells.get(name, "") for name in columns))  # no `spk`: the acoustic label stays
        uncorrected.append(window.segments[position - 1].id)
        position += 1
    # the names a single-judged window gave its tracks (`SpeakerBook.record`)
    tracks = [f"<tracks>\n{body.strip()}\n</tracks>" for body in find_top_level_tag_blocks(content, "tracks")[:1]
              if variant.tracked]
    return "\n".join((*tracks, "<translated>", *lines, "</translated>")), tuple(uncorrected)
