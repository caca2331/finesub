"""Fish Audio's Transcribe 2 Pro through Vercel AI Gateway: the second hearing of the words MAI2's answers mask.

Vercel refuses the option that turns Azure's profanity mask off, so an answer through it has stars (`mai2.UNMASKED`).
The audio around them goes to this model with the same key, and `mask_fill` takes the masked letters alone from what
it wrote. The answer's `segments` are characters or words with their times (an 80 ms grid, some of no length); its
speaker and sound notes are in `text` only, which is not read. Vercel takes 5 requests a minute and answers the next
with a 429 that says how long to wait; the price was 0 on 2026-12-22.
"""

from __future__ import annotations

import base64
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from finesub.api_http import CONNECT_TIMEOUT_SECONDS, api_http_client
from finesub.media.ffmpeg import extract_upload_mp3

from . import mai2, mask_fill
from .cache import CacheMiss, CallCache, audio_fingerprint
from .cuts import pauses_of, spans_named
from .mosspro import SpeechSpans

MODEL = "fish-audio/transcribe-2-pro"
#: Its answers' cache directory, beside the masked ones'.
CACHE = f"{mai2.MAI2}-masks"
#: Shorter than MAI2's: three minutes of audio took 9 s at most, and a run does not wait long for a few words.
RETRY_WAITS = (15.0, 30.0, 60.0)
MAX_RETRY_AFTER = 60.0
READ_TIMEOUT = 60.0


def _client():
    import httpx

    return api_http_client(httpx.Timeout(READ_TIMEOUT, connect=CONNECT_TIMEOUT_SECONDS))


def answer_units(answer: dict, offset: float) -> list[dict]:
    return [{"text": s["text"], "start": s["startSecond"] + offset, "end": s["endSecond"] + offset}
            for s in answer["segments"] if s["text"].strip()]


@dataclass(frozen=True)
class Caller:
    key: str
    announce: Callable[[], None] = lambda: None  # called before each request
    sleep: Callable[[float], None] = time.sleep

    def __call__(self, audio: Path) -> dict:
        body = {"audio": base64.b64encode(audio.read_bytes()).decode("ascii"), "mediaType": mai2.UPLOAD_MEDIA_TYPE,
                "providerOptions": {}}
        headers = {"Authorization": f"Bearer {self.key}", **mai2.VERCEL_HEADERS, "ai-model-id": MODEL}

        def once():
            with _client() as client:
                return client.post(mai2.VERCEL_API, headers=headers, json=body)

        self.announce()
        answer = mai2.answered(once, waits=RETRY_WAITS, sleep=self.sleep, longest=MAX_RETRY_AFTER).json()
        if not isinstance(answer.get("segments"), list) or (answer.get("text") or "").strip() and not answer["segments"]:
            raise mai2.Mai2Error(f"Fish answered without word times: {json.dumps(answer)[:2000]}")  # not cached
        answer_units(answer, 0.0)  # what does not read is not cached either
        return answer


def unmasked(units: list[dict], source: Path, *, cache_root: str | Path, total: float, speech: SpeechSpans,
             caller: Caller | None, offline: bool = False) -> tuple[list[dict], list[dict]]:
    """MAI2's units with the masked words Fish heard (`mask_fill.filled`); answers cached under
    `cache_root/mai2-masks/`. No `caller` (no Vercel key): only what is cached. Without stars nothing is read or sent."""
    if not mask_fill.slots(units):
        return units, []
    cache = CallCache(cache_root, CACHE, offline=offline,
                      identity={"provider": CACHE, "model": MODEL, "pad": mask_fill.PAD, "audio": audio_fingerprint(source)})

    def ask(lo: float, hi: float) -> list[dict]:
        name = f"m-{lo:.1f}-{hi:.1f}"
        if caller is None and cache.load(name) is None:
            raise CacheMiss(name)

        def call() -> dict:
            with tempfile.TemporaryDirectory(prefix="finesub-fish-") as tmp:
                return caller(extract_upload_mp3(source, lo, hi, Path(tmp) / "clip.mp3"))

        return answer_units(cache.fetch(name, call, seconds=hi - lo), lo)

    return mask_fill.filled(units, via="fish", name="MAI2", total=total, ask=ask,
                            pauses=lambda: pauses_of(speech.spans()), known=spans_named(cache.names(), "m"))
