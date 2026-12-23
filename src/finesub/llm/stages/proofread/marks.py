"""The marks pass 3 reads: rows the script picked for a second look (`Line.mark`), and what a mark lets a reply do.

A mark says why a row is worth a look, never that it is wrong; the model judges again and leaves what reads well.
Each kind has its own words in the prompt, there only in a window that has a row so marked, so a window without marks
is asked exactly as if marks did not exist. The two kinds so far are about the break between a row and the row before:
one person carrying on with next to no pause (`BREAK_PAUSE`), as pass 1 told them apart (`Grouping.carries_on`), that
pass 2 left as two subtitles.

- `MERGE`: the two fit one subtitle -- the reply may join them;
- `MOVE`: they do not -- the reply may only move words between the two translations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

from ....subtitles.metrics import weighted_char_count
from ...output_protocol import KIND_SUB, TranslatedCsvSegment
from ...prompt_constants import Thresholds

MERGE = "可并"
MOVE = "可挪"
#: Seconds between the two rows under which their break is worth a look: after a longer pause a break reads naturally
#: wherever the sentence stands.
BREAK_PAUSE = 0.5


def fits(seconds: float, chars: float, limits: "Limits") -> bool:
    """Whether a merged row holds to the absolute threshold, its span at the 0.1 s a window shows (as pass 2's
    `output_protocol._long_merge_errors` reads it)."""
    return round(seconds, 1) <= limits.seconds and chars <= limits.chars


@dataclass(frozen=True)
class Limits:
    seconds: float
    chars: float

    @classmethod
    def of(cls, thresholds: Thresholds) -> "Limits":
        return cls(thresholds.absolute_seconds, thresholds.absolute_chars)


def break_marks(rows: Sequence[TranslatedCsvSegment], carries_on: Mapping[str, str], limits: Limits,
                firsts: Collection[int] = ()) -> list[str]:
    """Each row's mark, or empty. `carries_on`: `Grouping.carries_on`. `firsts`: the first row of each window, never
    marked, since its reply cannot write the row above. Rows with a line between them (another
    person's, or one pass 2 put elsewhere) are not a pair, nor is anything but two plain subtitles."""
    out = [""] * len(rows)
    for index, (before, row) in enumerate(zip(rows, rows[1:]), start=1):
        if index in firsts or not (before.source_ids and row.source_ids and before.kind == row.kind == KIND_SUB):
            continue
        if carries_on.get(str(row.source_ids[0])) != str(before.source_ids[-1]):
            continue
        if row.start - before.end >= BREAK_PAUSE:
            continue
        chars = weighted_char_count(before.translation) + weighted_char_count(row.translation)
        out[index] = MERGE if fits(row.end - before.start, chars, limits) else MOVE
    return out


@dataclass(frozen=True)
class MergeRules:
    """What a window's reply may join: the numbers (1-based) of the rows marked `MERGE`, every row's times, and the
    bounds of a joined row. JSON-able, for the agent path's validator (`to_params`)."""

    mergeable: frozenset[int]
    times: tuple[tuple[float, float], ...]
    limits: Limits

    def refusal(self, first: int, last: int, translation: str) -> str:
        """Why rows `first` to `last` may not be one with this translation, or empty."""
        closed = [str(number) for number in range(first + 1, last + 1) if number not in self.mergeable]
        if closed:
            return f"第 {'、'.join(closed)} 行没标「{MERGE}」，不能并到上一行"
        seconds = max(end for _, end in self.times[first - 1:last]) - self.times[first - 1][0]
        chars = weighted_char_count(translation)
        if fits(seconds, chars, self.limits):
            return ""
        return (f"并成的一条从头到尾 {seconds:.1f} 秒、译文 {chars:g} 字，超过上限（{self.limits.seconds:g} 秒、"
                f"{self.limits.chars:g} 字），少并一行或不并")

    def to_params(self) -> dict[str, Any]:
        return {"mergeable": sorted(self.mergeable), "times": [list(pair) for pair in self.times],
                "limits": [self.limits.seconds, self.limits.chars]}

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "MergeRules":
        return cls(frozenset(int(number) for number in params["mergeable"]),
                   tuple((float(start), float(end)) for start, end in params["times"]), Limits(*params["limits"]))


def merge_rules(marks: Sequence[str], times: Sequence[tuple[float, float]], limits: Limits | None) -> MergeRules | None:
    """The rules of a window whose rows carry `marks`; None when none does."""
    if limits is None or not any(marks):
        return None
    return MergeRules(frozenset(number for number, mark in enumerate(marks, start=1) if mark == MERGE),
                      tuple((float(start), float(end)) for start, end in times), limits)
