"""Word re-timing for a word backend's stitched units: each turn re-timed by the forced aligner (or Silero), and a
collapse -- a sentence squeezed into an instant -- moved into the time it left empty.

Gemini Transcribe 1 (T1) runs both (`gemini_transcribe.local_fixes`); other backends keep their own handling (owner
2026-12-15). Units are dicts with `start`, `end`, `text`, `speaker` in output order, as `stitch` hands them on; the
order is kept throughout (a backchannel sorted into another's sentence splits it, `docs/joint-asr.md`). Silero is
read as S5b reads it (`moss_timing.speech_spans`, the frame probabilities with hysteresis, no padding). The constants
and the reasons for them are the evaluation's (`docs/joint-asr.md`, the T1 rows).
"""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from ...reporting import current_reporter
from ...subtitles.metrics import weighted_char_count
from . import moss_timing
from .repair import MAX_CHARS_PER_SECOND

if TYPE_CHECKING:
    from .stage import AlignerUse

#: A collapse run: at least RUN_CHARS weighted characters, faster than RUN_RATE a second.
RUN_CHARS = 5.0
RUN_RATE = MAX_CHARS_PER_SECOND
#: ... repaired when its hole (`hole`) less the run's own time is HOLE_MIN s or more -- a collapse moves a sentence's
#: time out and leaves it empty; without it a fast burst inside an ordinary line counted -- and the run holds at least
#: SPREAD_RATE characters per second of Silero speech in the hole: a few squeezed words before a long stretch the
#: model skipped are not that stretch's text, and stay for the gap-fill.
HOLE_MIN = 1.0
SPREAD_RATE = 2.0
#: Runs closer than this (s) are one collapse (`groups`).
CHAIN = 0.1
#: A word the turn-head clamp spreads (`clamped`) takes at least MIN_WORD s, and the spread is no faster than
#: EVEN_RATE characters a second (no collapse line of its own).
MIN_WORD = 0.05
EVEN_RATE = 0.8 * RUN_RATE
#: Turns (`turns`): cut at Silero pauses and the model's own gaps of PAUSE s or more, and before SEG_MAX s.
PAUSE = 0.3
SEG_MAX = 30.0
#: Words either side of a collapse given to the aligner as context.
CONTEXT_WORDS = 3

Spans = Sequence[tuple[float, float]]


def chars(units: Sequence[dict]) -> float:
    return sum(weighted_char_count(u["text"]) for u in units)


def _wide(ch: str) -> bool:
    """Written without spaces around it: Han, kana, CJK punctuation, full-width forms (not Hangul: Korean spaces
    its words)."""
    hangul = "ᄀ" <= ch <= "ᇿ" or "㄰" <= ch <= "㆏" or "가" <= ch <= "힯"
    return not hangul and unicodedata.east_asian_width(ch) in ("W", "F")


def _closes(ch: str) -> bool:
    """Punctuation that hangs on the word before it: closing brackets and quotes, `, . ! ? ; :`, an apostrophe
    ("it" + "'s"); not an opening one, `"`, `¿` or `¡`."""
    cat = unicodedata.category(ch)
    return cat in ("Pe", "Pf") or (cat == "Po" and ch not in '"¿¡#*@&')


def _opens(ch: str) -> bool:
    return unicodedata.category(ch) in ("Ps", "Pi")


def joined(units: Sequence[dict]) -> str:
    """The words as one text for the aligner: a space between two words unless either side of the join is wide
    (CJK), the word opens with punctuation that closes, or the text so far ends in punctuation that opens. By the
    characters, not `--language`: Japanese with English in it, or no language given, both come out right."""
    text = ""
    for u in units:
        w = u["text"].strip()
        if not w:
            continue
        glue = not text or _wide(text[-1]) or _wide(w[0]) or _closes(w[0]) or _opens(text[-1])
        text += ("" if glue else " ") + w
    return text


def segment(units: Sequence[dict]) -> dict:
    """A turn as one segment, from its earliest start to its latest end (a jump back inside it never inverts it)."""
    return {"start": min(u["start"] for u in units), "end": max(u["end"] for u in units), "text": joined(units),
            "speaker": units[0].get("speaker")}


def _rebuilt(new: Sequence[dict], seg: dict, old: Sequence[dict]) -> list[dict]:
    """Words made from a segment, with its speaker and the old words' `nospk` (a speakerless window's words: the
    gap-fill and `--asr-repair quota` find them by it)."""
    flag = {"nospk": True} if any(u.get("nospk") for u in old) else {}
    return [dict(u, speaker=seg["speaker"], **flag) for u in new]


def within(spans: Spans, a: float, b: float) -> list[tuple[float, float]]:
    return [(max(a, s), min(b, e)) for s, e in spans if e > a and s < b]


def silences(speech: Spans) -> list[tuple[float, float]]:
    """The silences between `speech` spans."""
    return [(e, s) for (_, e), (s, _) in zip(speech, speech[1:])]


class Aligner:
    """The forced aligner for one transcript's repairs (collapse, turns, gap-fill): None when not used. Its first
    failure (no model, no transformers) warns once and turns it off for the rest of the transcript: every later
    step times by Silero (S5b). `timing` and `error` go into the metadata. On a card each call waits for its own
    family in `GPU_STAGE_GATE` and drops the model at its end (`aligner.aligned_units(gated=True)`)."""

    def __init__(self, use: AlignerUse | None, pcm: Callable[[], np.ndarray]):
        self.use, self._pcm, self.error = use, pcm, None

    def __bool__(self) -> bool:
        return self.use is not None and self.error is None

    @property
    def timing(self) -> str:
        """S6b while the aligner is on and has not failed; how many turns it did align is the `retimed` log entry's
        `aligned` (a turn with nothing it can align keeps the model's times)."""
        return "S6b" if self else "S5b"

    def __call__(self, segments: Sequence[dict], all_segments: Sequence[dict]) -> dict[int, list[dict]] | None:
        """Per index into `segments`, the aligner's words (one call for all); None once it has failed."""
        if not self:
            return None
        from .aligner import aligned_units

        try:
            return aligned_units(segments, all_segments=all_segments, pcm16k=self._pcm(), device=self.use.device,
                                 gated=True)
        except Exception as error:  # noqa: BLE001 -- S5b, as for a segment the aligner gives up on
            self.error = str(error)[:300]
            current_reporter().warning("joint-aligner", f"强制对齐失败（{error}），这一份的字改用 Silero 定时")
            return None


# --- turns ------------------------------------------------------------------------------------------------


def turns(units: Sequence[dict], pauses: Spans) -> list[tuple[int, int]]:
    """[i, j) runs of one speaker, cut before the first word starting after the middle of each Silero pause of
    PAUSE s or more, at every gap of PAUSE s or more between the model's own words, where the model's times jump back,
    and before SEG_MAX s. The model's
    gaps too: Silero hears music and effects as speech, and a turn over them had the aligner spread its characters
    over the music. Not the start nearest the middle: T1's words abut, so the word that swallows the pause often
    starts as near, and a cut before it put it at the next turn's head, spread over the silence."""
    cut_at: set[int] = set()
    order = np.argsort([u["start"] for u in units], kind="stable")  # the words stay in output order
    starts = np.array([units[k]["start"] for k in order])
    for a, b in pauses:
        if b - a < PAUSE:
            continue
        k = int(np.searchsorted(starts, (a + b) / 2))
        if k < len(units) and int(order[k]) > 0:
            cut_at.add(int(order[k]))
    cut_at |= {k for k in range(1, len(units)) if units[k]["start"] - units[k - 1]["end"] >= PAUSE
               or units[k]["start"] < units[k - 1]["start"]}
    out, i = [], 0
    for k in range(1, len(units) + 1):
        if k == len(units) or units[k].get("speaker") != units[i].get("speaker") or k in cut_at \
                or units[k]["end"] - units[i]["start"] > SEG_MAX:
            out.append((i, k))
            i = k
    return out


def clamped(new: list[dict], s0: float) -> list[dict]:
    """No word of a turn starts before the model started the turn at `s0` (the aligner's early starts, two thirds of
    them at a turn's head). The words that did are spread from `s0` up to the next word, MIN_WORD each plus the rest
    by characters (stacked, they made collapse lines). The spread ends where the aligner ended those words, never
    before the floor (MIN_WORD each, no faster than EVEN_RATE) and never past the next word -- the model's own turn
    end would bring its late line ends back. A next word inside the floor joins the spread: where the aligner
    stacked a whole turn, the turn is spread from `s0` over its floor."""
    def floor(head):
        return max(len(head) * MIN_WORD, chars(head) / EVEN_RATE)

    m = next((i for i, u in enumerate(new) if u["start"] >= s0), len(new))
    if not m:
        return new
    while m < len(new) and new[m]["start"] < s0 + floor(new[:m]):
        m += 1
    head, rest = new[:m], new[m:]
    end = max(head[-1]["end"], s0 + floor(head))
    if rest:
        end = min(end, rest[0]["start"])
    sizes = [max(chars([u]), 1) for u in head]
    spare, total, t, spread = end - s0 - m * MIN_WORD, sum(sizes), s0, []
    for u, n in zip(head, sizes):
        nxt = t + MIN_WORD + spare * n / total
        spread.append(dict(u, start=round(t, 3), end=round(nxt, 3)))
        t = nxt
    return spread + rest


def retimed(units: list[dict], *, speech: Spans, align: Aligner) -> tuple[list[dict], dict]:
    """Every word re-timed turn by turn (`turns`): by the aligner, all turns in one call, each turn's head clamped
    (`clamped`), a turn it gives nothing (no text it can align) as the model timed it; without the aligner, or once
    it failed, by Silero over each turn (S5b, `moss_timing.warp`). Returns the words and a log entry."""
    cuts = turns(units, silences(speech))
    segs = [segment(units[i:j]) for i, j in cuts]
    got = align(segs, segs) if segs else None
    aligned = 0
    out: list[dict] = []
    for k, (i, j) in enumerate(cuts):
        if got is not None:
            new = got.get(k)
            if new:
                new, aligned = clamped(new, segs[k]["start"]), aligned + 1
        else:
            new = moss_timing.warp(segs[k], within(speech, segs[k]["start"], segs[k]["end"]))
        out += _rebuilt(new, segs[k], units[i:j]) if new else units[i:j]
    return out, {"repair": "retimed", "turns": len(segs), "aligned": aligned}


# --- collapse ---------------------------------------------------------------------------------------------


def runs(units: Sequence[dict]) -> list[tuple[int, int]]:
    """Collapse runs [i, j): one speaker, RUN_CHARS weighted characters or more at over RUN_RATE a second, grown from
    each word for as long as the run stays that fast (the longest such run from its first word)."""
    out, i = [], 0
    while i < len(units):
        j, best = i + 1, None
        while j < len(units) and units[j].get("speaker") == units[i].get("speaker"):
            j += 1
            piece = units[i:j]
            if chars(piece) / max(piece[-1]["end"] - piece[0]["start"], 1e-3) <= RUN_RATE:
                break
            if chars(piece) >= RUN_CHARS:
                best = j
        if best is not None:
            out.append((i, best))
            i = best
        else:
            i += 1
    return out


def span(units: Sequence[dict], i: int, j: int) -> tuple[float, float]:
    """[i, j)'s earliest start and latest end (output order is not time order)."""
    return min(u["start"] for u in units[i:j]), max(u["end"] for u in units[i:j])


def groups(units: Sequence[dict]) -> list[tuple[int, int]]:
    """Collapse runs that follow one another: next in output order, or starting within CHAIN s of the last group's
    time with every word between them inside that time too. A collapse squeezing two speakers' lines splits into runs
    at the speaker change, and each run's hole, taken alone, ends at the other run. Not by time alone: the model
    writes by speaker, so a later run can be earlier and the words between it and the last group a whole ordinary
    turn."""
    out: list[list[int]] = []
    for i, j in runs(units):
        if out:
            lo, hi = span(units, *out[-1])
            between = units[out[-1][1]:i]
            if i == out[-1][1] or (lo - CHAIN <= units[i]["start"] <= hi + CHAIN
                                   and all(lo - CHAIN <= u["start"] and u["end"] <= hi + CHAIN for u in between)):
                out[-1][1] = j
                continue
        out.append([i, j])
    return [(i, j) for i, j in out]


def hole(units: Sequence[dict], i: int, j: int, total: float) -> tuple[float, float]:
    """After [i, j), by time and any speaker: its first start to the first start after its end (the file's end if
    none). Only forward: a collapse leaves its emptied time after the run; reaching back to the word before it spread
    sentences already in place over music."""
    first, last = span(units, i, j)
    after = [u["start"] for k, u in enumerate(units) if not i <= k < j and u["start"] >= last - 1e-3]
    return first, (min(after) if after else total)


def collapsed(units: list[dict], *, total: float, speech: Spans, align: Aligner) -> tuple[list[dict], list[dict]]:
    """Each collapse (`groups`) whose hole passes HOLE_MIN and SPREAD_RATE moved into its hole: the speakers in it
    share the hole by characters, each piece aligned on its own with the CONTEXT_WORDS words outside the group either
    side as context, its head clamped (`clamped`); by Silero over its share (S5b) where the aligner gives it nothing
    or is off (owner 2026-12-15: the collapse step times its own words; Silero is the fallback). Returns the words
    and one log entry per collapse."""
    log: list[dict] = []
    found = []
    for i, j in groups(units):
        a, b = hole(units, i, j, total)
        first, last = span(units, i, j)
        heard = sum(e - s for s, e in within(speech, a, b))
        if (b - a) - (last - first) < HOLE_MIN:
            continue
        if chars(units[i:j]) >= SPREAD_RATE * heard:
            found.append((i, j))
        else:
            log.append({"repair": "collapse", "span": [round(first, 2), round(b, 2)], "skipped": "sparse"})
    put: dict[int, tuple[int, list[dict]]] = {}
    for gi, gj in found:
        a, b = hole(units, gi, gj, total)
        bounds = [gi, *(k for k in range(gi + 1, gj) if units[k].get("speaker") != units[k - 1].get("speaker")), gj]
        weight = [max(chars(units[x:y]), 1e-3) for x, y in zip(bounds, bounds[1:])]
        around = [segment([u]) for u in units[max(0, gi - CONTEXT_WORDS):gi] + units[gj:gj + CONTEXT_WORDS]]
        at = a
        for (i, j), share in zip(zip(bounds, bounds[1:]), weight):
            lo, at = at, at + (b - a) * share / sum(weight)
            seg = dict(segment(units[i:j]), start=lo, end=at)
            new = (align([seg], [seg, *around]) or {}).get(0)
            via = "aligner" if new else "silero"
            new = clamped(new, lo) if new else moss_timing.warp(seg, within(speech, lo, at))
            log.append({"repair": "collapse", "via": via, "span": [round(lo, 2), round(at, 2)], "words": j - i,
                        "text": seg["text"][:80]})
            if new:
                put[i] = (j, _rebuilt(new, seg, units[i:j]))
    out, k = [], 0
    while k < len(units):  # the new words where the run was, in output order
        if k in put:
            j, new = put[k]
            out += new
            k = j
        else:
            out.append(units[k])
            k += 1
    return out, log
