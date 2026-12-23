"""The lines the correction and everything after it read: the judge's rows with what pass 1 heard applied.

Rows live in two layers (`docs/llm_harness_behavior/speaker-judge.md`「编排位置与双层行模型」):

* the judge's layer -- `subtitles.stable_rows.read_rows`: `-stable.json` with `-diar-rows.json` (acoustic row
  splitting's halves when the task chose them). The judge reads it, and its sidecar's `rows_hash` and every row
  id its verdicts name are this layer's, so applying pass 1's cuts there would void the sidecar just written;
* the product layer (this module): that layer with what a judge that heard the audio changed. A row it split is
  two lines, the first keeping the row's id and the second `<id>b` (owner 2026-10-16); a row it filled carries
  the text heard whole and its grown time; a line it heard missing follows its row as `<id>i`, where it has room
  (a deferred one is not a line yet: subtitles do not overlap). Every line carries its id explicitly
  (`judgments.segment_ids` would number by position, and `stable_rows.halves` drops the id).

A cloud task's pass 1 also does the merge step (`judgments` module docstring): a rule cue it cut back is its parts,
the first keeping the row's id and the next `<id>b`, `<id>b2`... (`cut_id`), each part as the line the rule joined
(`stable_rows.cue_parts`: its pieces' own times, its text from its words); a line it merged across an interjection
runs from its start to the last merged line's end, its text the lines' texts joined, as `fill` gives a row its whole
text, and the lines it took leave the product (`Product.absorbed`); the rows between stay as they are, shown with it
as with a cue the rule made.

The correction's lines (pass 2's input, `-annotated.csv`, the knowledge harvest's ASR side), the `spk` column and
the per-speaker export read the product layer; the judge and the sidecar's checks read the judge's. The same
stable and sidecar always give the same lines, so a resumed task rebuilds them line for line. A split's first half
and a whole row keep the row's verdict; a second half and an inserted line take the tracks the judge gave them.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ...subtitles.line_groups import LANE_FIELD, merged_lane
from ...subtitles.speaker_styles import is_small
from ...subtitles.stable_rows import CUE_PIECES, cue_parts, cue_pieces, halves, read_rows
from .judgments import CAT_MEDIA, Judgments, decided, read_judgments, segment_ids
from .labels import UNLABELLED, SegmentSpeaker, cell_name, cell_tracks, speaker_of

#: What a product line is of its judge-layer row.
WHOLE, FIRST, SECOND, INSERTED = "whole", "first", "second", "inserted"
#: The id suffixes of a second half and an inserted line.
SECOND_SUFFIX, INSERTED_SUFFIX = "b", "i"


@dataclass(frozen=True)
class Line:
    """One product line: the line itself (explicit `id`), the judge-layer row it comes from and what it is of it,
    and whether its text holds what the judge heard and the ASR did not write (a filled row, an inserted line)."""

    row: Mapping[str, Any]
    source: str
    part: str
    heard: bool = False

    @property
    def id(self) -> str:
        return str(self.row["id"])


@dataclass(frozen=True)
class Product:
    """The product layer of one stable: its lines in reading order, the speaker of each line a verdict decides
    (a moved row, a second half, an inserted line) by id -- every other line's speaker is its own acoustic one --
    the judge-layer rows it was made from, and the speaker of each line the judge heard missing that has no room
    yet (`deferred`), by the row it follows: no line, but someone spoke there."""

    lines: tuple[Line, ...]
    judged: Mapping[str, SegmentSpeaker] = field(default_factory=dict)
    source_rows: tuple[Mapping[str, Any], ...] = ()
    deferred: Mapping[str, SegmentSpeaker] = field(default_factory=dict)
    #: each line's category by id (`judgments.CATS`), where the judge read the side tracks: a whole row and a first
    #: half keep their row's, a second half and an inserted line have their own
    cats: Mapping[str, str] = field(default_factory=dict)
    #: track -> the candidate the cloud judge identified it as (`judgments.Judgments.names`)
    names: Mapping[int, str] = field(default_factory=dict)
    #: row id -> the row whose line it was merged into (`judgments.Judgments.line_merges`): it has no line of its own
    absorbed: Mapping[str, str] = field(default_factory=dict)

    def track_labels(self) -> dict[int, str]:
        """How each track reads to the user (the `spk` column, the per-speaker files): numbered from `s1` in order
        of first appearance, the tracks the lines end on first (verdicts applied, `<`'s left), then those only the
        acoustic layer had (`<`'s right: a track merged away, a line moved off), with `-<name>` where the judge
        named the track (owner 2026-12-14: the raw numbers -- labels, cut pieces, the judge's new tracks past the
        transcription's -- run large and gappy). Of the first, the small tracks (`speaker_styles.is_small` on the
        talk of the lines a track leads) come after the rest (owner 2026-12-18), so `s1`... are the main speakers.
        The prompts keep the raw numbers; this is the product's reading."""
        order: dict[int, None] = {}
        talk: dict[int, float] = {}
        for line in self.lines:
            tracks = cell_tracks(self.judged.get(line.id) or own_speaker(line.row))
            order.update(dict.fromkeys(tracks))
            if tracks:
                talk[tracks[0]] = talk.get(tracks[0], 0.0) + _seconds(line.row)
        total = sum(talk.values())
        order = dict.fromkeys(sorted(order, key=lambda track: is_small(talk.get(track, 0.0), total)))
        for line in self.lines:
            order.update(dict.fromkeys(cell_tracks(own_speaker(line.row))))
        return {track: f"s{number}" + (f"-{cell_name(self.names[track])}" if track in self.names else "")
                for number, track in enumerate(order, start=1)}

    def media_lines(self) -> frozenset[str]:
        """The lines the judge called the played media's own (`judgments.CAT_MEDIA`)."""
        return frozenset(key for key, cat in self.cats.items() if cat == CAT_MEDIA)

    def rows(self) -> list[Mapping[str, Any]]:
        return [line.row for line in self.lines]

    def speakers(self) -> dict[str, SegmentSpeaker] | None:
        """Each line's speaker, verdicts applied, by id; None when no line has an acoustic track (nothing to tell
        the correction). A malformed acoustic label counts as unlabelled (and then no verdict was applied)."""
        acoustic = {line.id: own_speaker(line.row) for line in self.lines}
        if not any(speaker.track is not None for speaker in acoustic.values()):
            return None
        return {key: self.judged.get(key, speaker) for key, speaker in acoustic.items()}

    def reading_order(self) -> list[str]:
        """Every id a context may be bound to, in reading order (`ContextPack.with_source_order`): each judge-layer
        row's own id -- a row merged into another line too -- then the lines made of it past its own (a second half,
        a rule cue's later parts, an inserted line). The research's chunks and window notes end on the judge layer's
        ids, the correction's windows hold the product's."""
        made: dict[str, list[str]] = {}
        for line in self.lines:
            made.setdefault(line.source, []).append(line.id)
        out: list[str] = []
        for key in segment_ids(self.source_rows):
            out += [key, *(line for line in made.get(key, ()) if line != key)]
        return out

    def row_speakers(self) -> dict[str, SegmentSpeaker] | None:
        """`speakers` for the judge layer's rows (`source_rows`): as the lines', and a row merged into another line
        (`absorbed`) with its own speaker, verdicts applied -- it has no line, but the judge layer still reads it."""
        speakers = self.speakers()
        if speakers is None or not self.absorbed:
            return speakers
        rows = dict(zip(segment_ids(self.source_rows), self.source_rows))
        return {**speakers, **{key: self.judged.get(key) or own_speaker(rows[key]) for key in self.absorbed}}


def _seconds(row: Mapping[str, Any]) -> float:
    """A line's length; a broken time counts as none (it costs the line its weight, never its label)."""
    try:
        return max(0.0, float(row["end"]) - float(row["start"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def own_speaker(row: Mapping[str, Any]) -> SegmentSpeaker:
    """The speaker a row carries itself -- the speech side's own analysis, acoustic or a joint backend's label,
    before any verdict; a malformed label counts as none."""
    try:
        return speaker_of(row)
    except (TypeError, ValueError, KeyError):  # SpeakerLabelError is a ValueError
        return UNLABELLED


def cut_id(key: str, part: int) -> str:
    """The id of part `part` (from 1, the first part after a cut) of a rule cue cut back: `<id>b`, then `<id>b2`..."""
    return key + SECOND_SUFFIX + (str(part) if part > 1 else "")


def _chains(ids: Sequence[str], judgments: Judgments) -> dict[str, list[str]]:
    """Each merged line's rows, by its first: the line merges, chained (`x|y`, `y|z`), each row in one chain. A chain
    touching a row cut or filled, or one whose rows are not in order, is not made (the judge never writes one)."""
    position = {key: index for index, key in enumerate(ids)}
    after = {x: y for x, y in judgments.line_merges if x in position and y in position and position[x] < position[y]}
    edited = {*judgments.halves, *judgments.fills, *judgments.cue_splits}
    out: dict[str, list[str]] = {}
    for head in sorted(set(after) - set(after.values()), key=position.__getitem__):
        chain = [head]
        while chain[-1] in after and after[chain[-1]] not in chain:
            chain.append(after[chain[-1]])
        if not edited.intersection(chain):
            out[head] = chain
    return out


def merged_text(texts: Sequence[str]) -> str:
    """The texts of a merged line's rows joined: a space between two Latin words, as the overlap-cue rule joins
    (`merge_step` checks a merge's length on this)."""
    from ..joint.lines import spaced

    text = str(texts[0]).strip() if texts else ""
    for more in texts[1:]:
        more = str(more).strip()
        text += (" " if spaced(text, more) else "") + more
    return text


def _merged(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """One line of `rows` (a merge chain's, in order): the first's fields, the texts joined (`merged_text`), the
    words when every row has them, to the last row's end; on an overlap lane of its own (`line_groups.merged_lane`):
    it is shown over the rows between, which may share its `line_speaker` (the judge moved one off it), and lines
    of one group key are kept apart in time."""
    from ..joint.lines import spaced

    text = merged_text([str(row.get("text", "")) for row in rows])
    line = {name: value for name, value in rows[0].items() if name not in ("words", CUE_PIECES)}
    if all(isinstance(row.get("words"), list) and row["words"] for row in rows):
        words = [dict(word) for word in rows[0]["words"]]
        for row in rows[1:]:
            more = [dict(word) for word in row["words"]]
            more[0]["space_before"] = spaced(str(words[-1].get("word", "")), str(more[0].get("word", "")))
            words += more
        line["words"] = words
    return {**line, "id": key, "text": text, "end": max(float(row["end"]) for row in rows),
            LANE_FIELD: merged_lane(key)}


def product(segments: Sequence[Mapping[str, Any]], judgments: Judgments | None) -> Product:
    """The product layer of the judge-layer rows `segments` under `judgments` (None: the rows as they are, with
    explicit ids)."""
    judgments = judgments or Judgments(moved={})
    inserted = {insert.after: insert for insert in judgments.inserts if insert.shown is not None}
    deferred = {insert.after: decided(insert.track, UNLABELLED) for insert in judgments.inserts if insert.shown is None}
    lines: list[Line] = []
    judged: dict[str, SegmentSpeaker] = {}
    cats: dict[str, str] = dict(judgments.cats)
    ids = segment_ids(segments)
    chains = _chains(ids, judgments)
    by_id = dict(zip(ids, segments))
    absorbed = {row: head for head, chain in chains.items() for row in chain[1:]}
    for key, segment in zip(ids, segments):
        own = own_speaker(segment)
        if key in judgments.moved:
            judged[key] = decided(judgments.moved[key], own)
        cut, fill = judgments.halves.get(key), judgments.fills.get(key)
        seams = judgments.cue_splits.get(key)
        if key in absorbed:
            pass  # its text is on the line it was merged into; a line heard after it still follows it
        elif seams and cue_pieces(segment) is not None:
            parts = cue_parts(segment, [seam for seam, _ in seams])
            lines.append(Line({**parts[0], "id": key}, key, FIRST))
            for number, (part, (_, track)) in enumerate(zip(parts[1:], seams), start=1):
                lines.append(Line({**part, "id": cut_id(key, number)}, key, SECOND))
                if track is not None:
                    judged[cut_id(key, number)] = decided(track, own)
                elif key in judged:  # `keep`: the part is the row's own speaker, as the judge left it
                    judged[cut_id(key, number)] = judged[key]
                if key in judgments.cats:
                    cats[cut_id(key, number)] = judgments.cats[key]
        elif key in chains:
            lines.append(Line(_merged([by_id[row] for row in chains[key]], key), key, WHOLE))
        elif cut is not None:
            first, second = halves(segment, cut[0])
            lines += [Line({**first, "id": key}, key, FIRST), Line({**second, "id": key + SECOND_SUFFIX}, key, SECOND)]
            judged[key + SECOND_SUFFIX] = decided(cut[1], own)
            if key in judgments.half_cats:
                cats[key + SECOND_SUFFIX] = judgments.half_cats[key]
        elif fill is not None:
            # its words no longer spell its text: no reader may rebuild the text from them
            row = {name: value for name, value in segment.items() if name != "words"}
            lines.append(Line({**row, "id": key, "text": fill.text, "start": fill.start, "end": fill.end}, key, WHOLE,
                              heard=True))
        else:
            lines.append(Line({**segment, "id": key}, key, WHOLE))
        insert = inserted.get(key)
        if insert is not None:
            start, end = insert.shown
            lines.append(Line({"id": key + INSERTED_SUFFIX, "start": start, "end": end, "text": insert.text},
                              key, INSERTED, heard=True))
            judged[key + INSERTED_SUFFIX] = decided(insert.track, UNLABELLED)
            if insert.cat is not None:
                cats[key + INSERTED_SUFFIX] = insert.cat
    if judgments.merged:  # every line on a merged track, moved or not, reads as the track it merged into
        for key, row in [(line.id, line.row) for line in lines] + [(key, by_id[key]) for key in absorbed]:
            speaker = judged.get(key) or own_speaker(row)
            if speaker.track in judgments.merged:
                judged[key] = decided(judgments.merged[speaker.track], speaker)
        deferred = {key: decided(judgments.merged.get(speaker.track, speaker.track), speaker)
                    for key, speaker in deferred.items()}
    return Product(tuple(lines), judged, tuple(segments), deferred, cats, judgments.names, absorbed)


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)  # product output


def read_product(stable_json: str | Path, *, warn: Callable[[str], None] = _warn, verdicts: bool = True) -> Product:
    """The product layer of the stable at `stable_json`: its judge-layer rows (`read_rows`) under the verdicts of
    its sidecar that still hold. Raises ValueError for a stable with no segments list. The verdicts are not read
    when no row has an acoustic track or a label is malformed, since they are checked against the rows' whole
    speaker objects; then the lines are the rows as they are. ``verdicts=False`` never reads them: a single-judged
    task's windows read the acoustic labels, its sidecar is their own answer (`llm/window_speakers.py`)."""
    segments = read_rows(stable_json)
    if not isinstance(segments, list):
        raise ValueError("Input JSON must contain a segments list.")
    rows = [segment for segment in segments if isinstance(segment, Mapping)]
    if len(rows) != len(segments):
        raise ValueError("Input JSON segments must be objects.")
    speakers = []
    for segment in rows:
        try:
            speakers.append(speaker_of(segment))
        except (TypeError, ValueError, KeyError):
            return product(rows, None)
    if not verdicts or not any(speaker.track is not None for speaker in speakers):
        return product(rows, None)
    return product(rows, read_judgments(stable_json, rows, warn=warn))
