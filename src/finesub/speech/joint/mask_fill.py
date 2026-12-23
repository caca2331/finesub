"""The words a service masked with stars (`masks`), put back from another service's transcript of the same audio.

`filled` sends the audio around the stars (`fish.py` is who hears it), finds what stands in each slot there
(`found`), and writes only those letters: the unit's times and speaker, and every other word, stay the first
service's. A slot is filled when three things hold, else its stars stay (owner 2026-12-22):

* both sides match: the letter touching the stars is there beside the text too, or, where a mark or a pause touches
  them, a word of the other transcript begins (ends) there;
* the text has as many letters as there are stars (Azure writes one a character), and where a mark or a pause
  touches them, no shorter text there reads better;
* it does not read as well with the text left out: the other service may have skipped the word, and what stands
  there is then a neighbour's (元凶である。**。そうです heard as 元凶であるそうです is no ある).

The readings are in `docs/joint-asr.md`「打码的词」.
"""

from __future__ import annotations

import functools
import itertools
import unicodedata
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from ...reporting import current_reporter
from ...text import MASK_CHARS
from . import cuts
from .cache import CacheMiss
from .masks import is_mask, is_spoken

#: Seconds of audio either side of the stars, out to a pause (`cuts.padded`).
PAD = 8.0
#: Stars closer than this go in one request, of LONGEST s at most (the longest the readings hold for).
MERGE_WITHIN = 60.0
LONGEST = 180.0

CONTEXT = 8  # letters compared on each side
NEAR = 4  # letters right beside the slot that vote on whether it was found
REACH = 1.5  # seconds either side of the slot its edges are looked for in: the other service's times are coarse
TIGHT = 0.4  # with fewer than NEAR letters found, both edges must be this close
JOIN = 0.15  # a gap shorter than this joins the slot to its neighbour
MARGIN = 0.5  # how much better (edits) the sides must read with the text between them than without it


@dataclass(frozen=True)
class Slot:
    """A run of masked units: their indices (first and last), times, and number of stars."""

    first: int
    last: int
    start: float
    end: float
    stars: int


def slots(units: Sequence[dict]) -> list[Slot]:
    out, i = [], 0
    while i < len(units):
        j = i
        while j < len(units) and is_spoken(units[j]):
            j += 1
        if j > i:
            stars = sum(ch in MASK_CHARS for u in units[i:j] for ch in u["text"])
            out.append(Slot(i, j - 1, units[i]["start"], units[j - 1]["end"], stars))
        i = max(j, i + 1)
    return out


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM"


def _fold(ch: str) -> str:
    """A letter or digit in one case and one kana, for comparing; "" for the rest, and for ー and っ, which one
    transcript writes after a shout (くそー, くそっ) and another does not. They count against the stars all the same."""
    ch = unicodedata.normalize("NFKC", ch).lower()[:1]
    if not ch or ch in "ーっッ" or not _is_letter(ch):
        return ""
    return chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch


@dataclass(frozen=True)
class _Letter:
    folded: str
    text: str
    start: float
    end: float
    unit: int


def _letters(units: Iterable[dict]) -> list[_Letter]:
    """Every letter, a unit's time shared out over its letters."""
    out = []
    for n, u in enumerate(units):
        letters = [(_fold(ch), ch) for ch in u["text"] if _is_letter(ch)]
        step = (u["end"] - u["start"]) / max(1, len(letters))
        out += [_Letter(f, ch, u["start"] + k * step, u["start"] + (k + 1) * step, n)
                for k, (f, ch) in enumerate(letters)]
    return out


def _side(units: Sequence[dict], at: int, step: int) -> str:
    """The CONTEXT folded letters next to a slot, nearest first; other stars end them."""
    out = ""
    while 0 <= at < len(units) and len(out) < CONTEXT and not is_mask(units[at]["text"]):
        text = "".join(map(_fold, units[at]["text"]))
        out += text[::-1] if step < 0 else text
        at += step
    return out[:CONTEXT]


def _touching(units: Sequence[dict], slot: Slot, step: int) -> str:
    """The folded letter touching the slot on one side ("" for a mark, a pause, other stars, the transcript's end)."""
    at = slot.first - 1 if step < 0 else slot.last + 1
    if not 0 <= at < len(units) or is_mask(units[at]["text"]) or not (text := units[at]["text"].strip()):
        return ""
    gap = slot.start - units[at]["end"] if step < 0 else units[at]["start"] - slot.end
    return _fold(text[-1 if step < 0 else 0]) if gap < JOIN else ""


@functools.lru_cache(maxsize=1 << 14)
def _agree(want: str, have: str) -> tuple[float, int]:
    """(edit cost of `want` against the head of `have`, how many of its first NEAR letters matched); the first two
    letters weigh half as much again."""
    n, m = len(want), len(have)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    hits = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            weight = 1.5 if max(i, j) <= 2 else 1.0
            ways = []
            if i:
                ways.append((cost[i - 1][j] + weight, -hits[i - 1][j]))
            if j:
                ways.append((cost[i][j - 1] + weight, -hits[i][j - 1]))
            if i and j:
                same = want[i - 1] == have[j - 1]
                ways.append((cost[i - 1][j - 1] + (0 if same else weight), -(hits[i - 1][j - 1] + (same and i <= NEAR))))
            cost[i][j], h = min(ways)
            hits[i][j] = -h
    j = min(range(m + 1), key=lambda j: (cost[n][j], -hits[n][j]))
    return cost[n][j], hits[n][j]


def found(units: Sequence[dict], slot: Slot, heard: Sequence[dict]) -> list[str] | None:
    """What stands in the slot in `heard` (the other transcript's units), one entry a star (a letter, a space before
    it where a Latin word begins inside the slot), or None (the module docstring's three conditions)."""
    letters = _letters(heard)
    if not letters:
        return None
    text = "".join(c.folded for c in letters)  # shorter than `letters` by the ー and っ: `at` is where each stands
    at = [0, *itertools.accumulate(len(c.folded) for c in letters)]
    left, right = _side(units, slot.first - 1, -1), _side(units, slot.last + 1, 1)
    touch_left, touch_right = _touching(units, slot, -1), _touching(units, slot, 1)

    def before(i: int) -> tuple[float, int]:
        return _agree(left, text[max(0, at[i] - len(left) - 3):at[i]][::-1])

    def after(i: int) -> tuple[float, int]:
        return _agree(right, text[at[i]:at[i] + len(right) + 3])

    def new_word(i: int) -> bool:
        return i in (0, len(letters)) or letters[i - 1].unit != letters[i].unit

    def parted(i: int) -> bool:
        """Whether a word begins at `i`, or past the ー and っ standing there (`くそー` heard for `**ー`)."""
        while not new_word(i) and not letters[i].folded:
            i += 1
        return new_word(i)

    best = None
    for i, first in enumerate(letters):
        end = i + slot.stars
        if not first.folded or end > len(letters) or abs(first.start - slot.start) > REACH or abs(letters[end - 1].end - slot.end) > REACH:
            continue
        if not (text[:at[i]].endswith(touch_left) if touch_left else new_word(i)):
            continue
        if not (text.startswith(touch_right, at[end]) if touch_right else parted(end)):
            continue
        off = abs(first.start - slot.start), abs(letters[end - 1].end - slot.end)
        (cost_left, hits_left), (cost_right, hits_right) = before(i), after(end)
        if hits_left + hits_right < NEAR and max(off) > TIGHT:
            continue
        score = cost_left + cost_right + sum(off)
        if best is None or score < best[0]:
            best = score, i, end, cost_left + cost_right
    if best is None:
        return None
    _, i, end, cost = best
    starts = [*(c.start for c in letters), letters[-1].end]
    near = [k for k, t in enumerate(starts)  # the text's own edges whatever their times
            if k in (i, end) or slot.start - REACH <= t <= slot.end + REACH]
    if cost + MARGIN > min(before(k)[0] + after(k)[0] for k in near):
        return None
    if not (touch_left and touch_right):  # no letter holds one side: くそ heard for ***。 would take a neighbour's too
        shorter = [before(a)[0] + after(b)[0] for a in near for b in near if 0 < b - a < slot.stars]
        if shorter and min(shorter) + MARGIN <= cost:
            return None
    return [(" " if k > i and new_word(k) and letters[k].text.isascii() else "") + letters[k].text for k in range(i, end)]


def _written(units: list[dict], slot: Slot, letters: list[str]) -> None:
    """The slot's stars replaced in place by `letters`; a unit's other marks stay (`****.`)."""
    left = iter(letters)
    for k in range(slot.first, slot.last + 1):
        text = "".join(next(left) if ch in MASK_CHARS else ch for ch in units[k]["text"])
        units[k] = dict(units[k], text=text.strip())


def _groups(found_slots: Sequence[Slot]) -> list[list[Slot]]:
    out: list[list[Slot]] = []
    for s in found_slots:
        if out and s.start - out[-1][-1].end < MERGE_WITHIN and s.end - out[-1][0].start <= LONGEST - 2 * PAD:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def filled(units: list[dict], *, via: str, name: str, total: float, ask: Callable[[float, float], list[dict]],
           pauses: Callable[[], cuts.Pauses], known: Sequence[tuple[float, float]] = ()) -> tuple[list[dict], list[dict]]:
    """The units with the masked words another service gave, and one log entry per request. `ask(lo, hi)` is that
    service's units for [lo, hi], absolute times (`CacheMiss` where no request may go out); `name` the service that
    masked them, `via` the one asked; `pauses` is read only where there are stars; `known` the spans already asked.
    Nothing here stops the transcript: the first request that fails is the last one sent (what is cached is still
    read), and one warning says how many stars stay."""
    todo = slots(units)
    if not todo:
        return units, []
    out, log = list(units), []
    breaks, silent = cuts.word_breaks(units), pauses()
    done, failed, unasked = 0, None, False
    for group in _groups(todo):
        lo, hi = cuts.padded(group[0].start, group[-1].end, PAD, silent, total, known, longest=LONGEST, breaks=breaks)
        entry: dict = {"repair": "mask", "via": via, "span": [round(lo, 2), round(hi, 2)], "slots": len(group), "filled": 0}
        log.append(entry)
        if failed and (round(lo, 1), round(hi, 1)) not in known:
            entry["skipped"] = "an earlier request failed"
            continue
        try:
            heard = ask(lo, hi)
        except CacheMiss:
            entry["failed"] = "not cached (calls off)"
            unasked = True
            continue
        except Exception as error:  # noqa: BLE001 -- the stars stay, the task goes on
            failed = entry["failed"] = f"{type(error).__name__}: {error}"[:300]
            continue
        for s in group:
            letters = found(units, s, heard)
            if letters is not None:
                _written(out, s, letters)
                entry["filled"] += 1
        done += entry["filled"]
    if done < len(todo):
        why = f"；补字的请求失败：{failed}" if failed else "；这次没有发补字的请求（没有可用的 Key，或只读缓存）" if unasked else ""
        current_reporter().warning("masked-words", f"{name} 把 {len(todo)} 处当成脏话打了星号，补回 {done} 处，"
                                   f"其余 {len(todo) - done} 处留着星号{why}", impact="原始字幕里看得到这些星号")
    return out, log
