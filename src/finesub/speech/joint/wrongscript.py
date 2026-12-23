"""An answer written in a script the source language is not: what is asked again, and what happens when that fails.

MOSS Pro and Qwen take no language in the request, and either may write a stretch as a translation (MOSS Pro has
transcribed English as Japanese). `wrong_script` finds it by letters alone, so a stretch really spoken in another
language (an English song at the end) reads the same. A piece found so is settled here, for both (`settle`):

1. it is asked in another cut: a piece of HALVES_LEAST s or more as two halves, parted at a Silero pause near its
   middle, each judged on its own; a shorter one as it was (`-retry`);
2. every run after that asks each part still wrong once more (`-retry2`, `-retry3`, ...), so a rerun is a retry and
   never only reads the bad answers back -- unless the run says what to do with them (`Flaws`): then nothing more is
   asked for the script's sake;
3. a part still wrong goes to the fallback engine (`Flaws.fallback`, `--asr-fallback`), then is kept as it was
   first written (`Flaws.accept`, `--accept-flawed`), else stops the task (`WrongScriptError`).

Owner 2026-12-22: retry first, then let the user go past it, then a switch that goes past it without asking.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Collection, Sequence

from finesub.reporting import current_reporter, format_clock

from . import FALLBACK_BACKENDS, cuts

#: Languages whose transcript is in Latin script, and those whose is not; others are not checked.
LATIN = {"en", "de", "fr", "es", "it", "pt", "nl", "id", "vi"}
NON_LATIN = {"ja", "zh", "ko", "ru", "ar", "th"}
#: A piece at least this long (s) is asked again as two halves: the same audio asked again came back as wrong both
#: times it was seen, and half a piece is less to give up.
HALVES_LEAST = 120.0
#: How much of a refused answer the error quotes: enough to see whether it is a translation or what was said.
QUOTED = 60

#: Segments with absolute times, as `mosspro.segments_of` gives them.
Segments = list[dict]
#: The segments heard on [lo, hi].
Fallback = Callable[[float, float], Segments]


def checked(language: str | None) -> bool:
    """Whether answers in this source language are checked at all."""
    return (language or "").lower() in LATIN | NON_LATIN


def wrong_script(segments: Sequence[dict], language: str | None) -> bool:
    """Whether most letters are not in the script the source language is written in."""
    lang = (language or "").lower()
    if not checked(language):
        return False
    letters = _letters(segments)
    if not letters:
        return False
    latin = sum("LATIN" in unicodedata.name(ch, "") for ch in letters) / len(letters)
    return latin < 0.5 if lang in LATIN else latin > 0.5


def _letters(segments: Sequence[dict]) -> list[str]:
    return [ch for s in segments for ch in s["text"] if unicodedata.category(ch)[0] == "L"]


@dataclass(frozen=True)
class Flaws:
    """What this run does with a part no retry put right. Neither: the task stops there."""

    accept: bool = False
    fallback: Fallback | None = None
    #: The fallback's name, for the log and the messages.
    engine: str = ""

    @property
    def settled(self) -> bool:
        return self.accept or self.fallback is not None


STOP = Flaws()


class WrongScriptError(RuntimeError):
    """A piece no retry put right, and nothing in the run says to go on. Asking the stage again at once would only
    spend another request (`scheduler.run_batch` reads `retryable`); the user's rerun is the retry."""

    retryable = False


@dataclass
class Settled:
    segments: Segments
    #: The call whose answer is the whole piece's, where one is.
    name: str | None = None
    #: The parts not in the source's language as far as the retries went (kept, or another engine's): the engine's
    #: own gaps are not looked for there.
    held: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class _Part:
    lo: float
    hi: float
    name: str  # the call `segments` came from; "": the fallback engine's
    segments: Segments  # the right answer's, else the first one's
    right: bool


def settle(first: Segments, lo: float, hi: float, end: float, *, name: str, engine: str, language: str | None,
           flaws: Flaws, ask: Callable[[str, float, float], Segments], cached: Collection[str],
           pauses: Callable[[], cuts.Pauses], log: list[dict]) -> Settled:
    """The piece [lo, hi], answered in the wrong script by the call `name` (`first`; the answer stops at `end`,
    earlier than `hi` where it hit the output cap), after the retries, the fallback and the flag. `ask` makes a call
    or reads it back, `cached` names the calls this task had made before this run. Answers put together have their
    speakers named apart (`h<k>:<label>`), as `stitch` names two pieces': `relink.merge_by_voice` finds who is who."""
    log.append({"wrong_script": [round(lo, 1), round(hi, 1)]})

    def tried(base: str, a: float, b: float, seen: Segments | None) -> _Part:
        """[a, b] through its cached answers, then at most one new one. `seen`: the first answer, already known to
        be wrong (the piece itself); None: a half, whose first answer is the retry."""
        original, count = seen, 0
        while True:
            tries = count + (seen is not None)
            call = base if tries == 0 else base + "-retry" if tries == 1 else f"{base}-retry{tries}"
            new = call not in cached
            if new and count and flaws.settled:
                break
            got = ask(call, a, b)
            count += 1
            if not wrong_script(got, language):
                return _Part(a, b, call, got, True)
            original = got if original is None else original
            if new:
                break
        return _Part(a, b, base, original or [], False)

    known = [b for a, b in cuts.spans_named(cached, "h") if a == round(lo, 1) and lo < b < end]
    if end - lo < HALVES_LEAST:
        part = tried(name, lo, hi, first)
        if not part.right:  # what is kept is the first answer, which stops at `end`: the next piece goes on there
            part.hi = end
        parts = [part]
    else:
        parts = []
        if name + "-retry" in cached:  # a task from before the halves asked the whole piece again
            again = ask(name + "-retry", lo, hi)
            if not wrong_script(again, language):
                return Settled(again, name + "-retry")
            if flaws.settled and not known:
                parts = [_Part(lo, end, name, first, False)]
        if not parts:
            middle, quarter = (lo + end) / 2, (end - lo) / 4
            mid = known[0] if known else round(cuts.pause_in(pauses(), middle - quarter, middle + quarter, middle), 1)
            log.append({"halves": [round(lo, 1), mid, round(end, 1)]})
            parts = [tried(f"h-{a:.1f}-{b:.1f}", a, b, None) for a, b in ((lo, mid), (mid, end))]

    held: list[tuple[float, float]] = []
    stuck: list[_Part] = []
    for part in parts:
        if not part.right:
            held.append((part.lo, part.hi))
            if not _from_fallback(part, language, flaws, log, engine):
                stuck.append(part)
    if stuck and not flaws.accept:
        raise WrongScriptError(_stopped(stuck, engine, language, flaws))
    for part in stuck:
        log.append({"flawed": [round(part.lo, 1), round(part.hi, 1)], "why": "wrong_script"})
        current_reporter().warning(
            "asr-flawed", f"{engine} {format_clock(part.lo)}–{format_clock(part.hi)} 重试后写的仍不像 {language}，按 --accept-flawed 照收",
            impact="这一段字幕可能是另一种语言（译文），也可能原话就是；metadata 的 flawed 条目记了位置")
    if len(parts) == 1 and parts[0].name:
        return Settled(parts[0].segments, parts[0].name, held)
    together = [{**s, "speaker": s["speaker"] and f"h{k}:{s['speaker']}"}
                for k, part in enumerate(parts, start=1) for s in part.segments]
    return Settled(sorted(together, key=lambda s: s["start"]), None, held)


def _from_fallback(part: _Part, language: str | None, flaws: Flaws, log: list[dict], engine: str) -> bool:
    """Whether the fallback engine settled `part`, whose segments become its answer: in the right script, or in the
    same wrong one -- two engines hearing the same are taken at their word, and the first answer stays. What it
    raises (no key, a spent quota, the network) stops the task as it does for the main engine."""
    if flaws.fallback is None:
        return False
    span = [round(part.lo, 1), round(part.hi, 1)]
    got = flaws.fallback(part.lo, part.hi)
    if not _letters(got):
        log.append({"fallback": span, "engine": flaws.engine, "empty": True})
        current_reporter().warning(
            "asr-fallback-empty", f"{flaws.engine} 在 {format_clock(part.lo)}–{format_clock(part.hi)} 没有写出文字，没能替 {engine} 补上")
        return False
    if wrong_script(got, language):
        log.append({"fallback": span, "engine": flaws.engine, "agreed": True})
        return True
    log.append({"fallback": span, "engine": flaws.engine, "segments": len(got)})
    part.name, part.segments = "", got
    return True


def _stopped(stuck: Sequence[_Part], engine: str, language: str | None, flaws: Flaws) -> str:
    where = "; ".join(
        f"{format_clock(p.lo)}-{format_clock(p.hi)} (it wrote: {' '.join(s['text'].strip() for s in p.segments)[:QUOTED]!r})"
        for p in stuck)
    ways = ["run the task again to ask once more", "add --accept-flawed to keep what it wrote and go on"]
    if flaws.fallback is None:
        ways.append(f"add --asr-fallback {'|'.join(FALLBACK_BACKENDS)} to have another engine write that stretch")
    else:
        ways[0] = f"run it without --asr-fallback (or [asr] fallback in config.toml) to ask {engine} once more "\
                  f"({flaws.engine} wrote nothing there)"
    return (f"{engine} kept answering in a script that is not {language}'s at {where}. If that is what is said there, "
            f"nothing is wrong. Everything else is kept: {'; '.join(ways)}.")
