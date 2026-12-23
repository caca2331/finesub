"""`--asr-fallback`: another engine for the stretches MOSS Pro or Qwen kept writing in the wrong script (`wrongscript`).

The stretch is cut out as a recording of its own and transcribed as one: the fallback's own windows, repairs and
quota rules apply. Its words, each with a time and a speaker, are put together into sentences, one a segment, which is what the
engine asked first gives; times inside them come later, from the forced aligner or Silero, as for every segment.
Only the word backends: MOSS and Qwen take no language either and would fail alike.
"""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from . import FALLBACK_BACKENDS, lines, resolve_backend, retime
from .cache import fold_tally
from .model import Transcript

if TYPE_CHECKING:
    from .mosspro import SpeechSpans
    from .wrongscript import Segments

RATE = 16000
#: Its answers' place in the task's cache, one directory a stretch: apart from the first engine's, whose calls are
#: named by the same times.
DIRECTORY = "fallback"


def chosen(value: str | None) -> str | None:
    """`--asr-fallback` (resolved through `[asr] fallback`) as a backend name; None: none given."""
    if not value:
        return None
    try:
        name = resolve_backend(value)
    except ValueError:
        name = value
    if name not in FALLBACK_BACKENDS:
        raise ValueError(f"--asr-fallback must be one of {', '.join(FALLBACK_BACKENDS)} (got {value!r})")
    return name


def filler(transcribe: Callable[..., tuple[Transcript, dict]], *, speech: SpeechSpans, cache_root: Path,
           song: bool) -> Callable[[float, float], Segments]:
    """What the engine hears on [lo, hi] of the source, as segments with the source's times. `transcribe` is
    `stage.transcribe` with the engine and the run's options bound; it is given the stretch as its source. What it
    raises goes on to the caller."""
    from .mosspro import SpeechSpans

    def segments(lo: float, hi: float) -> Segments:
        lo, hi = round(lo, 1), round(hi, 1)  # as the first engine's calls are named: a rerun cuts the same samples
        pcm = speech.pcm()[int(lo * RATE):int(hi * RATE)]
        root = cache_root / DIRECTORY / f"{lo:.1f}-{hi:.1f}"
        with tempfile.TemporaryDirectory(prefix="finesub-fallback-") as scratch:
            clip = Path(scratch) / "clip.wav"
            with wave.open(str(clip), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(pcm.tobytes())
            heard = SpeechSpans(clip, pcm=pcm, song=song)
            try:
                transcript, _ = transcribe(clip, cache_root=root, duration=len(pcm) / RATE, speech=heard)
            finally:  # a stretch that failed midway has spent what it sent
                fold_tally(root, cache_root)
        found = [retime.segment(run) for run in sentences([u.as_dict() for u in transcript.units()])]
        return [{**s, "start": min(lo + s["start"], hi), "end": min(lo + s["end"], hi)} for s in found]

    return segments


def sentences(units: Sequence[dict]) -> list[list[dict]]:
    """The words in runs of one speaker, each a sentence: cut after a closing mark, at a pause a line never goes over
    (`lines.SEAM_PAUSE`), where the times jump back, and before `retime.SEG_MAX`. Not at every short pause, as
    `retime.turns` cuts for the aligner: a segment's edge is a line's edge, and people pause inside a word."""
    runs: list[list[dict]] = []
    for unit in units:
        last = runs[-1][-1] if runs else None
        if (last is None or unit.get("speaker") != last.get("speaker") or lines.sentence_closed(last["text"])
                or unit["start"] - last["end"] >= lines.SEAM_PAUSE or unit["start"] < last["start"]
                or unit["end"] - runs[-1][0]["start"] > retime.SEG_MAX):
            runs.append([])
        runs[-1].append(unit)
    return runs
