"""Stretches a windowed backend wrote in the wrong language (Qwen: a window that began in real Chinese goes on writing
Chinese after the talk turns Japanese; hot words can do the same), found and asked again before the windows are
stitched (`docs/joint-asr.md`「写错语言的段」).

Two windows overlap by 60-90 s, so that audio is written twice. Audio that is really in two languages is written the
same way by both; a window that translated disagrees with its neighbour (`written`: the class of a text's script).
The part of the overlap where their sentences disagree is asked again alone, and the window the answer agrees with
is right. From that part the wrong window is walked inward in groups of its own whole sentences (about CHUNK s, cut
only where nobody is talking), each asked again alone: a group whose answer is in another class than the wrong one
is replaced by the answer; the walk stops where the answer agrees with the original, where the language changes
inside a group, after two groups with nothing to judge, or at the window's end. Pairs go left to right, each on the
windows as fixed so far; after a left window is fixed, the pair to its left is compared again.

`ask(lo, hi)` is the backend's segments for [lo, hi] (absolute times); `fallback`, if given, another way of asking
(Qwen: Qwen-Audio 3.0), tried once where the vote is undecided or a call fails. Nothing is changed where it is
still undecided or failing: one warning. A re-ask not in the cache with calls off (`CacheMiss`) stops that pair,
keeping the original, with no warning.
"""

from __future__ import annotations

import itertools
import unicodedata
from typing import Callable, Sequence

from finesub.reporting import current_reporter

from .cache import CacheMiss
from .relink import renumber

#: Han letters Unicode files as other letters.
HAN_MARKS = frozenset("々〆〻")
#: The share of a text's letters one script needs for the text to be classed; the share of kana among the CJK
#: letters that makes it Japanese.
SHARE = 0.8
KANA_SHARE = 0.1
#: The share of letters in another script (Cyrillic, Arabic, Thai...) that leaves a text unclassed.
OTHER_SHARE = 0.1
#: Letters an overlap needs on each side to be compared; letters a class needs in a re-ask to count.
LEAST = 20
SOME = 10
#: A group's span, and how far a group's audio may reach past its sentences into the gap beside them.
CHUNK = 30.0
EDGE = 1.0
#: Groups in a row with nothing to judge that stop a walk.
BLANKS = 2

Segment = dict
Ask = Callable[[float, float], list[Segment]]
Piece = tuple[float, float, list[Segment]]


def letters(text: str) -> dict[str, int]:
    """Letters by script: kana, hangul, han (with HAN_MARKS), latin (accented ones too), other."""
    n = {"kana": 0, "hangul": 0, "han": 0, "latin": 0, "other": 0}
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        key = ("han" if ch in HAN_MARKS or "CJK" in name else "kana" if "HIRAGANA" in name or "KATAKANA" in name
               else "hangul" if "HANGUL" in name else "latin" if "LATIN" in name else "other")
        n[key] += 1
    return n


def written(text: str, least: int = 4) -> str | None:
    """The text's class: ja / zh (kana and han SHARE of its letters; ja when kana are KANA_SHARE of those), ko,
    latin; None with fewer than `least` letters, OTHER_SHARE in another script, or no script at SHARE (a translation is
    written in one script; mixed text is not judged)."""
    n = letters(text)
    total = sum(n.values())
    if total < least or n["other"] >= OTHER_SHARE * total:
        return None
    cjk = n["kana"] + n["han"]
    if cjk >= SHARE * total:
        return "ja" if n["kana"] >= KANA_SHARE * cjk else "zh"
    if n["hangul"] >= SHARE * total:
        return "ko"
    if n["latin"] >= SHARE * total:
        return "latin"
    return None


def classes(segs: Sequence[Segment]) -> dict[str, int]:
    """Letters per class over sentences, each sentence classed on its own."""
    out: dict[str, int] = {}
    for s in segs:
        w = written(s["text"])
        if w is not None:
            out[w] = out.get(w, 0) + sum(letters(s["text"]).values())
    return out


def voted(segs: Sequence[Segment]) -> str | None:
    """A re-ask's class: the class with most letters, at least SOME and SHARE of the classed ones; else None."""
    got = classes(segs)
    if not got:
        return None
    top = max(got, key=got.get)
    return top if got[top] >= SOME and got[top] >= SHARE * sum(got.values()) else None


def inside(segs: Sequence[Segment], a: float, b: float) -> list[Segment]:
    return [s for s in segs if a <= (s["start"] + s["end"]) / 2 < b]


def _text(segs: Sequence[Segment]) -> str:
    return "".join(s["text"] for s in segs)


def conflict(s1: Sequence[Segment], s2: Sequence[Segment], a: float, b: float) -> tuple[str, str, float, float] | None:
    """Where the two windows write the same talk in their overlap [a, b] in different classes: sentences that overlap
    by half the shorter (a sentence the next one grazes is not the same talk) and are classed apart. -> the class of
    each window's such sentences together (LEAST letters each) and the span they cover; None where the windows agree.
    Sentence by sentence, not the overlap's text as one: a wrong stretch that ends inside the overlap leaves the
    wrong window's overlap mostly in the right script."""
    left: dict[int, Segment] = {}
    right: dict[int, Segment] = {}
    for x in inside(s1, a, b):
        for y in inside(s2, a, b):
            wx, wy = written(x["text"]), written(y["text"])
            shared = min(x["end"], y["end"]) - max(x["start"], y["start"])
            short = min(x["end"] - x["start"], y["end"] - y["start"])
            if shared > 0 and shared >= 0.5 * short and wx and wy and wx != wy:
                left[id(x)], right[id(y)] = x, y
    if not left:
        return None
    by_start = lambda segs: sorted(segs, key=lambda s: s["start"])  # noqa: E731
    w1, w2 = written(_text(by_start(left.values())), LEAST), written(_text(by_start(right.values())), LEAST)
    if w1 is None or w2 is None or w1 == w2:
        return None
    both = [*left.values(), *right.values()]
    return w1, w2, max(a, min(s["start"] for s in both)), min(b, max(s["end"] for s in both))


def clusters(segs: Sequence[Segment]) -> list[list[Segment]]:
    """The sentences by start, those that overlap in time (two people talking at once) kept together: a group is
    cut only between clusters, where nobody is talking."""
    out: list[list[Segment]] = []
    for s in sorted(segs, key=lambda s: s["start"]):
        if out and s["start"] < max(x["end"] for x in out[-1]):
            out[-1].append(s)
        else:
            out.append([s])
    return out


def groups(parts: Sequence[list[Segment]], forward: bool) -> list[list[Segment]]:
    """Clusters (`clusters`) packed into groups of at most CHUNK s (a longer cluster alone), in walking order
    (forward: from the first; backward: from the last)."""
    out: list[list[Segment]] = []
    cur: list[Segment] = []
    for part in (parts if forward else reversed(parts)):
        span = cur + part
        if cur and max(s["end"] for s in span) - min(s["start"] for s in span) > CHUNK:
            out.append(cur)
            span = list(part)
        cur = span
    return out + ([cur] if cur else [])


def edges(group: Sequence[Segment], segs: Sequence[Segment], lo: float, hi: float) -> tuple[float, float]:
    """A group's audio: out to the middle of the gap to the window's next sentence either side, EDGE s at most, inside
    the window [lo, hi]."""
    g0, g1 = min(s["start"] for s in group), max(s["end"] for s in group)
    before = max((s["end"] for s in segs if s["end"] <= g0), default=lo)
    after = min((s["start"] for s in segs if s["start"] >= g1), default=hi)
    return max(lo, g0 - EDGE, (before + g0) / 2), min(hi, g1 + EDGE, (g1 + after) / 2)


def _asked(lo: float, hi: float, ask: Ask, fallback: Ask | None, *, again: Callable[[list[Segment]], bool],
           entry: dict) -> list[Segment] | None:
    """The answer for [lo, hi]; asked of `fallback` too where the first call fails or `again(answer)`; None where
    both failed (the reason in `entry`). A CacheMiss goes through."""
    try:
        answer, error = ask(lo, hi), None
    except CacheMiss:
        raise
    except Exception as e:  # noqa: BLE001 -- a failed spot is given up, the task goes on (owner 2026-11-02)
        answer, error = None, f"{type(e).__name__}: {e}"[:300]
    if (answer is None or again(answer)) and fallback is not None:
        entry.setdefault("fallback", []).append([round(lo, 2), round(hi, 2)])
        try:
            return fallback(lo, hi)
        except CacheMiss:
            raise
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"[:300]
            answer = None
    if answer is None:
        entry["failed"] = error
    return answer


def fix(pieces: list[Piece], ask: Ask, fallback: Ask | None = None) -> list[dict]:
    """Fixes the windows in place (module docstring); one log entry per disagreeing overlap."""
    log: list[dict] = []
    unsure: list[dict] = []
    handled: set[int] = set()
    asks = itertools.count(1)
    k = 0
    while k < len(pieces) - 1:
        (_, hi1, s1), (lo2, _, s2) = pieces[k], pieces[k + 1]
        found = None if hi1 <= lo2 or k in handled else conflict(s1, s2, lo2, hi1)
        if found is None:
            k += 1
            continue
        handled.add(k)
        w1, w2, v0, v1 = found
        entry: dict = {"overlap": [round(lo2, 2), round(hi1, 2)], "written": [w1, w2]}
        log.append({"language": entry})
        try:
            wrong, span = _vote(k, w1, w2, (v0, v1), ask, fallback, entry)
            if wrong is not None:
                _walk(pieces, wrong, wrong == k + 1, span, w2 if wrong == k + 1 else w1, entry, ask, fallback, asks)
        except CacheMiss:
            entry["stopped"] = "not cached (calls off)"
            wrong = None
        if "gave_up" in entry:
            unsure.append(entry)
        k = k - 1 if wrong == k and k > 0 else k + 1
    if unsure:
        current_reporter().warning(
            "language-unsure", f"{len(unsure)} 处相邻窗把重叠写成不同的语言，重问后仍定不下来或调用失败"
            f"（{unsure[0]['overlap'][0]:.0f}-{unsure[0]['overlap'][1]:.0f} s）",
            impact="这几处没重转的部分保留原来的转写，可能有一段是另一种语言的译文；metadata 的 language 条目记了位置")
    return log


def _turns_back(answer: Sequence[Segment], x: str, forward: bool) -> bool:
    """Whether a re-ask that is partly in another class ends, in walking order, in at least SOME letters of `x`
    sentences: the language changes inside the group, back to what was written. `x` only on the side the walk came
    from (real talk in `x` pulled into the first group) does not stop it."""
    order = sorted(answer, key=lambda s: s["start"], reverse=not forward)
    tail = 0
    for s in reversed(order):  # from the exit side back to the last sentence in another class
        w = written(s["text"])
        if w is not None and w != x:
            break
        if w == x:
            tail += sum(letters(s["text"]).values())
    return tail >= SOME


def _vote(k: int, w1: str, w2: str, span: tuple[float, float], ask: Ask, fallback: Ask | None,
          entry: dict) -> tuple[int | None, tuple[float, float]]:
    """The wrong window of pair k (None: undecided), `span` (where the pair disagrees, `conflict`) asked alone."""
    v0, v1 = span
    entry["vote"] = [round(v0, 2), round(v1, 2)]

    def decided(segs: list[Segment]) -> int | None:
        got = voted(segs)
        return k + 1 if got == w1 else k if got == w2 else None

    answer = _asked(v0, v1, ask, fallback, again=lambda segs: decided(segs) is None, entry=entry)
    wrong = None if answer is None else decided(answer)
    if wrong is None:
        entry["gave_up"] = entry.get("failed") or "undecided"
        return None, (v0, v1)
    entry.update(wrong=wrong, asked=w1 if wrong == k + 1 else w2)
    return wrong, (v0, v1)


def _walk(pieces: list[Piece], wrong: int, forward: bool, span: tuple[float, float], x: str, entry: dict, ask: Ask,
          fallback: Ask | None, asks) -> None:
    """Walks window `wrong`, written in class `x`, inward from the voted part `span` of its overlap (`forward`: it
    is the right window of the pair, walked from its start)."""
    lo, hi, segs = pieces[wrong]
    v0, v1 = span
    start = [c for c in clusters(segs)
             if (max(s["end"] for s in c) > v0 if forward else min(s["start"] for s in c) < v1)]
    out = list(segs)
    replaced: list[list[float]] = []
    blanks = 0
    stopped = "window end"
    for group in groups(start, forward):
        original = classes(group)
        if original.get(x, 0) < SOME and sum(n for c, n in original.items() if c != x) >= SOME:
            stopped = "original not in " + x
            break
        c0, c1 = edges(group, segs, lo, hi)
        answer = _asked(c0, c1, ask, fallback, again=lambda _: False, entry=entry)
        if answer is None:
            entry["gave_up"] = entry["failed"]
            stopped = "call failed"
            break
        got = classes(answer)
        other = sum(n for c, n in got.items() if c != x)
        if other >= SOME:
            renumber(answer, next(asks))
            ids = {id(s) for s in group}
            out = [s for s in out if id(s) not in ids] + answer
            replaced.append([round(c0, 2), round(c1, 2)])
            blanks = 0
            if _turns_back(answer, x, forward):
                stopped = "language changes inside"
                break
        elif got.get(x, 0) >= SOME:
            stopped = "re-ask agrees with the original"
            break
        else:
            blanks += 1
            if blanks >= BLANKS:
                stopped = "nothing to judge"
                break
    pieces[wrong] = (lo, hi, sorted(out, key=lambda s: s["start"]))
    entry.update(replaced=replaced, stopped=stopped)
