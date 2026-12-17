"""The merge step a cloud task's pass 1 folds in (`prompt.MERGE_SECTION_TEMPLATE`): reading its two blocks and checking
what they ask for, before the sidecar keeps it.

`<merges>` lines `X|Y|why` join one person's two lines that someone's interjection split (X before Y, other people's
rows between); `<splits>` lines `row|k|right|why` cut a rule cue back at its k-th seam (`／`), the right part's speaker
written as a `<judge>` row's `track` (`keep`: the row's own). Both are read as `<tracks>` and `<people>` are: a line
that does not read, or asks for what the checks refuse, is set aside (the unit's `ignored`), never sent back for
repair. A reply with no `<merges>` block at all (a degenerate tail after `<judge>`, a few of 344 answers in the
experiment) is `unread`: its `<judge>` stands, and nothing is merged or cut, the rule's seams staying joined.

The checks are the experiment's (tag `archive/cross-merge/llm-cross-merge`, `probe.accepted` and `probe.marked_seams`): X and Y are judged
rows of the unit, not adjacent, at most `MAX_BETWEEN` rows between them, Y starting at most `MAX_HOLE` seconds after X
ends; a line is X at most once and Y at most once (the first line wins); a chain (`X|Y`, `Y|Z`) is checked whole,
within `MERGE_CHARS` weighted characters (of the text the product writes, `product.merged_text`) and `MERGE_SECONDS`
from X's start to its last line's end, both at the task's length ratio -- the prompt states them at 1.0, as every
pass 1 number (`prompt_constants.PASS1`). A cut must name a seam the rule made: a row with pieces (`subtitles.stable_rows.cue_pieces`) and a k among its seams. Where the step meets
pass 1's other answers on one row: a dropped row is neither cut nor merged; a cut row's audio `split` and `fill` are
set aside (the seam the rule recorded is surer than a cut placed by ear); a merge touching a row that is cut (either
way) or filled is set aside (keeping to the surer edit: a wrong merge costs more than a missed one). Where the judge
read the side tracks, a merge of a line it called the media's own and one it did not is set aside: pass 2 never joins
them (`three_pass._different`), and the merged line would carry X's category alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Collection, Mapping, Sequence

from ....speech.diarization.judgments import ACT_DROP, CAT_MEDIA, acoustic_main
from ....speech.diarization.product import merged_text
from ....speech.joint.lines import CUE_CHARS
from ....speech.postprocessing.segmentation import DEFAULT_SPLIT_PARAMS
from ....subtitles.metrics import weighted_char_count
from ...output_tags import find_top_level_tag_spans
from .answers import Verdict, answer_fields
from .prompt import Row
from .windows import JudgeWindow

#: Rows at most between X and Y, and seconds at most from X's end to Y's start (the experiment's bounds, and the prompt's)
MAX_BETWEEN = 3
MAX_HOLE = 3.0
#: A merged line's weighted characters and seconds at most at length ratio 1.0: the overlap-cue rule's own cap
#: (owner 2026-12-09) and the split's `dur_ok_hi`
MERGE_CHARS = CUE_CHARS
MERGE_SECONDS = DEFAULT_SPLIT_PARAMS.dur_ok_hi

_COMPOUND = re.compile(r"s(\d+)(?:\+s\d+)*")
_CANDIDATE = re.compile(r"p(\d+)")
_ROW = re.compile(r"q?(\S+)")


@dataclass(frozen=True)
class CueSplit:
    """A `<splits>` line: the row, which seam (from 1), the right part's speaker (None: `keep`, the row's own)."""

    row: str
    seam: int
    second: Verdict | None
    why: str = ""


@dataclass(frozen=True)
class LineMerge:
    """A `<merges>` line: row X, row Y."""

    x: str
    y: str
    why: str = ""


@dataclass(frozen=True)
class MergeAnswer:
    """What a reply's two blocks read as. `unread`: no `<merges>` block (nothing merged or cut); `implied` the
    candidate each `@pN` a right part names is (as `people_io.answers_with_people` gives the rows')."""

    merges: tuple[LineMerge, ...] = ()
    splits: tuple[CueSplit, ...] = ()
    ignored: tuple[dict[str, Any], ...] = ()
    unread: bool = False
    implied: Mapping[str, str] = field(default_factory=dict)


def source(text: str, origin: str | None) -> str:
    """The reply the two blocks are read from: `origin`, the reply a round of repairs started from, on every reply of
    that round, else this one. A repair rewrites `<judge>` only (owner 2026-12-15): the blocks it writes itself, empty
    ones included, replace nothing, and a second whole rewrite in a row still reads the first reply's. With no
    `<merges>` in `origin` the round reads as `merges_unread`, whatever the repairs write."""
    return origin if origin is not None else text


#: the two blocks, read at the reply's top level after its `<judge>` block: a `<judge>` row's `why` or a preamble
#: that names one is no block
_BLOCKS = ("merges", "splits")
#: either block's opening or closing tag as the reader matches it (`output_tags._TAG_TOKEN_RE`: case and space)
_BLOCK_TAG = re.compile(r"</?(?:merges|splits)\s*>", re.IGNORECASE)
_JUDGE_END = re.compile(r"</judge\s*>", re.IGNORECASE)


def _after_judge(text: str) -> int:
    """Where the two blocks may start: past the reply's last `</judge>` (0 without one). The last one as written, not
    a tag scan's: a preamble naming `<merges>` would pair with the real block's end and hide `<judge>` inside it."""
    ends = list(_JUDGE_END.finditer(text))
    return ends[-1].end() if ends else 0


def _spans(text: str, name: str) -> list[tuple[int, int, int, int]]:
    """`name`'s top-level blocks after `<judge>`, as positions in `text`."""
    base = _after_judge(text)
    return [tuple(at + base for at in span) for span in find_top_level_tag_spans(text[base:], name)]


def _block_body(text: str, name: str) -> str | None:
    """The first `<name>` block's body as written (top level, after `<judge>`), None when the reply has none."""
    spans = _spans(text, name)
    return text[spans[0][2]:spans[0][3]] if spans else None


def pinned(text: str, origin: str) -> str:
    """`text` with `origin`'s two blocks in place of its own (top-level blocks only, as they are read): `source` for a
    reply that comes back whole, its repairs laid inside one call (an agent's tool session, `agent_validators`)."""
    kept = [origin[spans[0][0]:spans[0][1]] for name in _BLOCKS if (spans := _spans(origin, name))]
    for name in _BLOCKS:
        for start, end, _inner, _inner_end in reversed(_spans(text, name)):
            text = text[:start].rstrip("\n") + ("\n" if text[end:].strip() else "") + text[end:].lstrip("\n")
    # a block left open (no `</merges>`) would pair with the end of `origin`'s and be read: its tags go, its lines
    # stay as prose outside any block
    base = _after_judge(text)
    tail = text[base:]
    tail = _BLOCK_TAG.sub("", tail)
    text = text[:base] + tail
    return "\n".join([text.rstrip(), *kept]) if kept else text


def _lines(body: str) -> list[str]:
    return [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("```")]


def _row(cell: str, ids: Collection[str]) -> str | None:
    """A cell naming a judged row (`q12` or `12`), as its row id; None for anything else."""
    found = _ROW.fullmatch(cell.strip())
    return found.group(1) if found and f"q{found.group(1)}" in ids else None


def _right(cell: str, known: Collection[int], people: Mapping[int, str]) -> Verdict | None | str:
    """A right part's speaker: None for `keep`, a track or a new track as a `<judge>` row's `track` reads (`pN` among
    `people` a new track for that candidate, labelled `pN`); the string "bad" for anything else."""
    answer = cell.strip()
    if answer == "keep":
        return None
    if answer.startswith("@") and answer[1:].strip() and not answer[1:].strip().startswith("切"):
        return Verdict("new", label=answer[1:].strip())
    if (found := _COMPOUND.fullmatch(answer)) is not None and int(found.group(1)) in known:
        return Verdict("track", track=int(found.group(1)))
    if (found := _CANDIDATE.fullmatch(answer)) is not None and int(found.group(1)) in people:
        return Verdict("new", label=f"p{found.group(1)}")
    return "bad"


def parse_merge_step(text: str, ids: Sequence[str], tracks: Collection[int],
                     people: Mapping[int, str] | None = None) -> MergeAnswer:
    """The reply's `<merges>` and `<splits>` for the unit's judged `ids` (`q` ids); `tracks` the ones a right part may
    name, `people` the candidates it may (`people_io.pickable`: number -> person key). A missing `<splits>` reads as
    nothing to cut (the experiment's model left it out only when it had none)."""
    merges_body = _block_body(text, "merges")
    if merges_body is None:
        return MergeAnswer(unread=True)
    people = people or {}
    wanted = set(ids)
    merges, splits, ignored, implied = [], [], [], {}
    for line in _lines(merges_body):
        cells = line.split("|")
        x, y = (_row(cells[0], wanted), _row(cells[1], wanted)) if len(cells) >= 2 else (None, None)
        if x is None or y is None:
            ignored.append({"act": "merge", "line": line[:80], "why": "names no judged row"})
            continue
        merges.append(LineMerge(x, y, "|".join(cells[2:]).strip()))
    for line in _lines(_block_body(text, "splits") or ""):
        try:  # a cell that does not read sets this line aside, never the reply (`²` passes isdigit, not int)
            split = _split(line, wanted, tracks, people)
        except _Unread as unread:
            ignored.append(unread.item)
            continue
        right = split.second
        person = _candidate(right.label, people) if right is not None and right.kind == "new" else None
        if person is not None:
            implied[f"@{right.label}"] = person
        splits.append(split)
    return MergeAnswer(tuple(merges), tuple(splits), tuple(ignored), False, implied)


def _candidate(label: str | None, people: Mapping[int, str]) -> str | None:
    """The person a new track's label `pN` names among `people`; None for any other label (a number past `int`'s
    reach included: it is no candidate's)."""
    found = _CANDIDATE.fullmatch(label or "")
    try:
        return people.get(int(found.group(1))) if found is not None else None
    except ValueError:
        return None


class _Unread(Exception):
    """A `<splits>` line set aside: `item` the unit's `ignored` entry."""

    def __init__(self, item: dict[str, Any]) -> None:
        super().__init__(item.get("why"))
        self.item = item


def _split(line: str, wanted: Collection[str], tracks: Collection[int], people: Mapping[int, str]) -> CueSplit:
    """One `<splits>` line; raises `_Unread` for one that does not read (every number turned within)."""
    cells = line.split("|")
    row = _row(cells[0], wanted) if cells else None
    try:
        seam = int(cells[1].strip()) if row is not None and len(cells) >= 2 else None
    except ValueError:
        seam = None
    if row is None or seam is None:
        raise _Unread({"act": "cue_split", "line": line[:80], "why": "names no judged row and seam"})
    try:
        right = _right(cells[2], tracks, people) if len(cells) >= 3 else "bad"
    except ValueError:
        right = "bad"
    if right == "bad":
        raise _Unread({"row": row, "act": "cue_split", "seam": seam,
                       "why": f"right part {cells[2].strip() if len(cells) >= 3 else ''!r}"})
    return CueSplit(row, seam, right, "|".join(cells[3:]).strip())


def placed_cue_splits(rows: Sequence[Row], unit: JudgeWindow, splits: Sequence[CueSplit],
                      acts: Mapping[str, Mapping[str, str]], carried: Mapping[int, tuple[str, str, str]]
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The cuts as the sidecar keeps them -- row, seam, the row's acoustic main track (`from`, as a result has), why,
    and the right part's speaker named as a result names a track (none: `keep`) -- in row and seam order, and the
    ones set aside: a seam the row does not have, a dropped row, a seam named again."""
    position = {row.id: index for index, row in enumerate(rows)}
    placed, refused, seen = [], [], set()
    for split in sorted(splits, key=lambda split: (position[split.row], split.seam)):
        index, why = position[split.row], ""
        if not unit.low <= index < unit.high:
            continue
        row = rows[index]
        if not 1 <= split.seam < len(row.pieces):
            why = "no such seam"
        elif acts.get(split.row, {}).get("act") == ACT_DROP:
            why = "the row is dropped"
        elif (split.row, split.seam) in seen:
            why = "seam named again"
        if why:
            refused.append({"row": split.row, "act": "cue_split", "seam": split.seam, "why": why})
            continue
        seen.add((split.row, split.seam))
        placed.append({"row": split.row, "seam": split.seam, "from": acoustic_main(row.speaker), "why": split.why,
                       **(answer_fields(split.second, carried) if split.second is not None else {})})
    return placed, refused


def placed_merges(rows: Sequence[Row], unit: JudgeWindow, merges: Sequence[LineMerge],
                  acts: Mapping[str, Mapping[str, str]], edited: Collection[str], *, scale: float,
                  cats: Mapping[str, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The merges as the sidecar keeps them (`x`, `y`, `why`), and the ones set aside (the module's checks): `edited`
    are the unit's rows another answer cuts or fills; `scale` the task's length ratio; `cats` each row's category
    where the judge read the side tracks (`answers.parse_cats`)."""
    position = {row.id: index for index, row in enumerate(rows)}
    refused: list[dict[str, Any]] = []

    def refuse(merge: LineMerge, why: str) -> None:
        refused.append({"row": merge.x, "act": "merge", "with": merge.y, "why": why})

    ok = []
    for merge in merges:
        x, y = position[merge.x], position[merge.y]
        if not (unit.low <= x < unit.high and unit.low <= y < unit.high):
            continue
        if not x + 1 < y <= x + 1 + MAX_BETWEEN:
            refuse(merge, "adjacent or too far")
        elif rows[y].start - rows[x].end > MAX_HOLE:
            refuse(merge, "hole")
        elif any(acts.get(key, {}).get("act") == ACT_DROP for key in (merge.x, merge.y)):
            refuse(merge, "a dropped row")
        elif edited.intersection((merge.x, merge.y)):
            refuse(merge, "a row cut or filled")
        elif cats is not None and (cats.get(merge.x) == CAT_MEDIA) != (cats.get(merge.y) == CAT_MEDIA):
            refuse(merge, "media and live")
        else:
            ok.append(merge)
    after: dict[str, LineMerge] = {}
    joined: set[str] = set()
    for merge in ok:  # a line joins one line after it at most and is joined by one before it at most: the first wins
        if merge.x in after or merge.y in joined:
            refuse(merge, "one line in two merges")
            continue
        after[merge.x] = merge
        joined.add(merge.y)
    placed = []
    for head in sorted(set(after) - joined, key=position.__getitem__):
        chain, key = [], head
        while key in after:
            chain.append(after[key])
            key = after[key].y
        lines = [rows[position[head]], *(rows[position[merge.y]] for merge in chain)]
        if weighted_char_count(merged_text([row.text for row in lines])) > MERGE_CHARS * scale \
                or max(row.end for row in lines) - lines[0].start > MERGE_SECONDS * scale:
            for merge in chain:
                refuse(merge, "too long")
            continue
        placed += [{"x": merge.x, "y": merge.y, "why": merge.why} for merge in chain]
    return placed, refused
