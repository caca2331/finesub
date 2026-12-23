"""MAI-Transcribe-2.5 through Vercel AI Gateway, OpenRouter or the user's own Azure Speech resource.

The backend keeps the name `mai2` (`--asr mai2`, the `mai2/` cache): it is the MAI-Transcribe family, whose
model is MODEL_NAME (2.5 since 2026-12-03, on all three routes). A task with MAI-Transcribe-2 answers cached keeps
them (the cache's model change only warns), and its metadata names the cache's model and route (`stage.transcribe`).

Three request formats, two answer shapes (`answer_words` reads either):

* Vercel AI Gateway (`microsoft/<MODEL>`, routed to Azure; added 2026-11-19): JSON with the audio
  base64 in `audio`, the model in the `ai-model-id` header, word times, diarization and the locale as the
  Azure options under `providerOptions.azure`. The Azure answer comes back under
  `providerMetadata.azure`, and that part alone is returned and cached: it is the Azure route's shape.
  Key: `FINESUB_KEY_VERCEL_STT`.
* OpenRouter (`microsoft/<MODEL>`, routed to Azure): JSON with the
  audio base64 in `input_audio`, `verbose_json`, diarization as the Azure
  option under `provider.options`. Key: `FINESUB_KEY_OPENROUTER_STT`.
* Azure fast transcription: multipart, the resource's endpoint and key.

Word times and speakers; words never overlap in time (MAI2 does not mark
overlapping speech), so no turn reordering is needed. A source longer than one
call's window is cut into windows at Silero pauses (`cuts.window`: each ends
in the `cuts.REACH` s before WINDOW, the next starts 60-90 s before that end,
the previous window's words lowering the bar where they break) and stitched like Gemini's. WINDOW is 119 min, under
the 120 min a file Azure fast transcription documents. Its upload MP3 (16 kHz
mono 64 kbps) is about 57 MB, under Azure's 300 MB; base64 in Vercel's JSON,
about 76 MB, with no size limit documented: a 119-min window went through on
2026-11-20 (a 198-min source in two windows, the whole stage about 3 min).
OpenRouter refuses a request body over 50 MiB (about 82 min) with a 413, so its
windows are 50 min, 32 MB (`ROUTE_WINDOWS`, owner 2026-12-22; one went through
that day). A source whose answers were cached under another window
keeps it (`kept_window`), and a route switch reads every cached window back;
only what is not cached is cut to the new route's window where that is shorter.
A window is never halved: a 504 is a busy gateway, retried like any 5xx, and a
413 is an error.

Repair (`--asr-repair on`, `docs/joint-asr.md`「退化的修补」): MAI2 bills by audio time, so a gap Silero hears
speech in is asked of MAI2 again (`repair.reask`, as Qwen's): gaps closer than `repair.MERGE_WITHIN` as one span,
`repair.REASK_PAD` s of audio either side, out to a Silero pause (`cuts.padded`), a song alone with
`repair.SONG_PAD` s. Only the words inside a gap are
taken, less an edge that repeats the neighbours; their speakers are matched by voice, else `unknown`. What is left
masked with stars then (Vercel's answers, `UNMASKED`) is heard again by another model (`fish.unmasked`).
"""

from __future__ import annotations

import base64
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from finesub.api_http import CONNECT_TIMEOUT_SECONDS, RETRYABLE_TRANSPORT, api_http_client, retryable_status
from finesub.media.ffmpeg import extract_upload_mp3, probe_media_duration
from finesub.reporting import current_reporter

from . import MAI2, cuts
from . import repair as R
from .cache import CallCache, audio_fingerprint, recorded
from .model import Transcript, Unit, turns_from_units
from .mosspro import SpeechSpans
from .relink import VOICEPRINTS, Voiceprints
from .stitch import stitch

#: The model on every route: Azure takes MODEL_NAME, the two gateways `microsoft/<MODEL>`.
MODEL_NAME = "MAI-Transcribe-2.5"
MODEL = MODEL_NAME.lower()
GATEWAY_MODEL = f"microsoft/{MODEL}"
OPENROUTER_API = "https://openrouter.ai/api/v1/audio/transcriptions"
AZURE_PATH = "/speechtotext/transcriptions:transcribe?api-version=2025-10-15"
OPENROUTER_KEY_ENV = "FINESUB_KEY_OPENROUTER_STT"
VERCEL_API = "https://ai-gateway.vercel.sh/v4/ai/transcription-model"
VERCEL_HEADERS = {"ai-gateway-protocol-version": "0.0.1", "ai-transcription-model-specification-version": "4",
                  "ai-model-id": GATEWAY_MODEL}
VERCEL_KEY_ENV = "FINESUB_KEY_VERCEL_STT"
#: What `extract_upload_mp3` writes; the gateway takes the media type in the body, not from a file name.
UPLOAD_MEDIA_TYPE = "audio/mpeg"
#: The least overlap of two windows (`cuts.OVERLAP`), as the cached answers' identity records it.
OVERLAP = cuts.OVERLAP[0]
WINDOW = 7140.0
#: The routes that take less than WINDOW in one request.
ROUTE_WINDOWS = {"openrouter": 3000.0}
#: Azure masks what it takes for profanity by default, part of a word too: the name ピエロ came back as ピ**.
#: Vercel's gateway refuses the option (its strict Azure options have no such field), so its answers come masked and
#: `fish.py` fills them.
UNMASKED = {"profanityFilterMode": "None"}
#: The task's language forced where the experiment forced it; the rest is auto-detected.
LOCALES = {"ja": "ja"}
#: The cache directory of the repair's re-asks, beside the windows'.
REPAIR_CACHE = f"{MAI2}-repair"


class Mai2Error(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


# --- reading an answer ------------------------------------------------------------------------------------


def _speaker(value) -> str | None:
    return None if value is None else f"S{value}"


def azure_words(answer: dict, offset: float) -> list[dict]:
    """Words of a fast-transcription answer; the phrase's speaker is the word's. (Phrase times are
    sometimes all zero; word times are not.)"""
    words = []
    for phrase in answer.get("phrases", []) or []:
        speaker = _speaker(phrase.get("speaker"))
        for w in phrase.get("words", []) or []:
            start = w["offsetMilliseconds"] / 1000 + offset
            words.append({"start": start, "end": start + w["durationMilliseconds"] / 1000,
                          "speaker": speaker, "text": w["text"]})
    return words


def openrouter_words(answer: dict, offset: float) -> list[dict]:
    return [{"start": w["start"] + offset, "end": w["end"] + offset, "speaker": _speaker(w.get("speaker")),
             "text": w.get("word", "")} for w in answer.get("words") or []]


def answer_words(answer: dict, offset: float) -> list[dict]:
    """Any route's answer, read by its own shape: a source under one window has the same cache name on every
    route, so an answer cached on one is replayed on another. The cache holds Vercel's as its Azure part; a
    transcript file (`answer` of `transcribe`) may hold the gateway's whole answer, unwrapped here."""
    if "providerMetadata" in answer:
        answer = vercel_answer(answer)
    return azure_words(answer, offset) if "phrases" in answer else openrouter_words(answer, offset)


# --- calling ----------------------------------------------------------------------------------------------


def _client():
    import httpx

    return api_http_client(httpx.Timeout(1800.0, connect=CONNECT_TIMEOUT_SECONDS))


def azure_definition(locale: str | None) -> dict:
    d: dict = {"enhancedMode": {"enabled": True, "model": MODEL_NAME, "modelOptions": {"timestamps": "word"}},
               "diarization": {"enabled": True}, **UNMASKED}
    if locale:
        d["locales"] = [locale]
    return d


def openrouter_body(audio: Path, locale: str | None) -> dict:
    body: dict = {"model": GATEWAY_MODEL,
                  "input_audio": {"data": base64.b64encode(audio.read_bytes()).decode("ascii"),
                                  "format": audio.suffix.lstrip(".").lower()},
                  "response_format": "verbose_json", "timestamp_granularities": ["segment", "word"],
                  "provider": {"options": {"azure": {"diarization": {"enabled": True}, **UNMASKED}}}}
    if locale:
        body["language"] = locale.split("-")[0]
    return body


def vercel_body(audio: Path, locale: str | None) -> dict:
    """The gateway's transcription request. `locales` is a hint, as on Azure: in the smoke test English audio
    under `["ja"]` still came back English."""
    azure: dict = {"timestamps": "word", "diarization": {"enabled": True}}
    if locale:
        azure["locales"] = [locale]
    return {"audio": base64.b64encode(audio.read_bytes()).decode("ascii"), "mediaType": UPLOAD_MEDIA_TYPE,
            "providerOptions": {"azure": azure}}


def vercel_answer(answer: dict) -> dict:
    """The Azure answer inside the gateway's (`providerMetadata.azure`, `phrases` with word times). A phrase with
    text but no words is what the gateway gives when the word-time option is not passed on (its answer without
    options was one phrase, no words): an error, so it is not cached and the words never silently go missing."""
    azure = (answer.get("providerMetadata") or {}).get("azure")
    phrases = azure.get("phrases") if isinstance(azure, dict) else None
    if not isinstance(phrases, list):
        raise Mai2Error(f"Vercel answered without the Azure phrases: {json.dumps(answer)[:2000]}")
    if any((p.get("text") or "").strip() and not p.get("words") for p in phrases):
        raise Mai2Error(f"Vercel answered phrases without word times: {json.dumps(answer)[:2000]}")
    return azure


#: Seconds between attempts after a retryable status (`api_http.retryable_status`; Retry-After wins when the
#: service sends one) or no answer at all (`api_http.RETRYABLE_TRANSPORT`: a reset, a dropped proxy, a timeout).
RETRY_WAITS = (30.0, 60.0, 120.0)
MAX_RETRY_AFTER = 300.0


def answered(once: Callable[[], Any], *, waits: Sequence[float], sleep: Callable[[float], None],
             longest: float = MAX_RETRY_AFTER) -> Any:
    """The response of `once()` below 400, asked again after `waits` where a retry can help (a service's own
    Retry-After up to `longest` s); else `Mai2Error`."""
    for attempt in range(len(waits) + 1):
        try:
            r = once()
        except RETRYABLE_TRANSPORT:
            if attempt == len(waits):
                raise
            sleep(waits[attempt])
            continue
        if r.status_code < 400:
            return r
        if retryable_status(r.status_code) and attempt < len(waits):
            after = r.headers.get("Retry-After", "")
            wait = float(after) if after.replace(".", "", 1).isdigit() else waits[attempt]
            if wait > longest:
                raise Mai2Error(f"HTTP {r.status_code}: the service asks to wait {wait:.0f} s; try again later",
                                status=r.status_code)
            sleep(wait)
            continue
        raise Mai2Error(f"HTTP {r.status_code}: {r.text[:2000]}", status=r.status_code)
    raise Mai2Error("no answer after retries")


@dataclass(frozen=True)
class Caller:
    via: str  # "vercel" | "openrouter" | "azure"
    key: str
    endpoint: str | None = None  # the Azure resource, e.g. https://<name>.cognitiveservices.azure.com
    sleep: Callable[[float], None] = time.sleep

    def __call__(self, audio: Path, *, locale: str | None) -> dict:
        try:
            r = answered(lambda: self._once(audio, locale), waits=RETRY_WAITS, sleep=self.sleep)
        except Mai2Error as error:
            if error.status != 413 or self.via != "openrouter":
                raise
            raise Mai2Error(f"{error} -- the audio of one request is over what OpenRouter takes; set {VERCEL_KEY_ENV} "
                            "to go through Vercel, and run again", status=413) from error
        return vercel_answer(r.json()) if self.via == "vercel" else r.json()

    def _once(self, audio: Path, locale: str | None):
        with _client() as client:
            if self.via == "vercel":
                return client.post(VERCEL_API, headers={"Authorization": f"Bearer {self.key}", **VERCEL_HEADERS},
                                   json=vercel_body(audio, locale))
            if self.via == "openrouter":
                return client.post(OPENROUTER_API, headers={"Authorization": f"Bearer {self.key}"},
                                   json=openrouter_body(audio, locale))
            if not self.endpoint:
                raise Mai2Error("MAI2 through Azure needs the resource's endpoint")
            with audio.open("rb") as f:
                return client.post(self.endpoint.rstrip("/") + AZURE_PATH,
                                   headers={"Ocp-Apim-Subscription-Key": self.key},
                                   files={"audio": (audio.name, f), "definition": (None, json.dumps(azure_definition(locale)))})


# --- one source -------------------------------------------------------------------------------------------


def route_window(via: str) -> float:
    """The longest audio one request takes on this route."""
    return min(WINDOW, ROUTE_WINDOWS.get(via, WINDOW))


def identity(source: Path, via: str, language: str | None, window: float | None = None) -> dict:
    return {"provider": MAI2, "model": MODEL, "via": via, "window": route_window(via) if window is None else window,
            "overlap": OVERLAP, "language": language, "audio": audio_fingerprint(source)}


def kept_window(cache_root: str | Path, audio: str, via: str) -> float:
    """The window this source's cached answers were cut with, else the route's: a task keeps its own earlier
    windowing, whose call names its answers are under (an older WINDOW, or another route's)."""
    size = recorded(cache_root, MAI2, audio).get("window")
    return float(size) if isinstance(size, (int, float)) and size > 2 * R.REASK_PAD else route_window(via)


def _windows(src: Path, cache_root: str | Path, via: str, locale: str | None, total: float, caller: Caller | None,
             offline: bool, speech: SpeechSpans, kept: float) -> list[tuple[float, float, list[dict]]]:
    """(start, end, words) of each window MAI2 is asked for, each answer cached under `cache_root/mai2/`. A cached
    window is taken at the length it was cut to: `kept` (`kept_window`), or a route's, where the task changed routes
    part way. The rest is cut to `kept`, or to what this route takes where that is less."""
    cache = CallCache(cache_root, MAI2, identity=identity(src, via, locale, kept), offline=offline)
    size = min(kept, route_window(via))

    def window(start: float, end: float) -> tuple[float, float, list[dict]]:
        def ask() -> dict:
            if caller is None:
                raise Mai2Error("no MAI2 key configured")
            current_reporter().debug("mai2 call", {"start": round(start, 1), "end": round(end, 1), "via": via})
            with tempfile.TemporaryDirectory(prefix="finesub-mai2-") as tmp:
                clip = extract_upload_mp3(src, start, end, Path(tmp) / "window.mp3")
                return caller(clip, locale=locale)

        return start, end, answer_words(cache.fetch(f"w-{start:.1f}-{end:.1f}", ask, seconds=end - start), start)

    known = cuts.spans_named(cache.names(), "w")

    def cut(after: float | None, breaks: cuts.Breaks) -> tuple[tuple[float, float], bool]:
        for length in dict.fromkeys((kept, WINDOW, *ROUTE_WINDOWS.values())):
            span, last = cuts.window(0.0, total, length, (), after, known=known, cached_reach=cuts.CACHED_REACH)
            if span in known:
                return span, last
        pauses = cuts.pauses_of(speech.spans()) if total > size else ()
        return cuts.window(0.0, total, size, pauses, after, breaks=breaks)

    pieces, after, breaks = [], None, []
    while True:  # each window's start at a pause the previous window's words break at too, where one does
        (lo, hi), last = cut(after, breaks)
        pieces.append(window(lo, hi))
        if last:
            return pieces
        after, breaks = hi, cuts.word_breaks(pieces[-1][2])


def transcribe(
    source: str | Path,
    *,
    cache_root: str | Path,
    language: str | None,
    via: str,
    repair: str,
    caller: Caller | None = None,
    offline: bool = False,
    duration: float | None = None,
    speech: SpeechSpans | None = None,
    voiceprints: Voiceprints | None = None,
    answer: dict | None = None,
    unmask: Callable[..., tuple[list[dict], list[dict]]] | None = None,
) -> Transcript:
    """The source's MAI2 transcript, words by start; every call cached under `cache_root/mai2/`, the repair's
    under `cache_root/mai2-repair/`. `repair` is `--asr-repair` (`repair.MODES`). `answer`: one answer over the
    whole source from 0 s (a transcript file, `--asr-transcript`), read as a window's: no cache, no call, no repair
    (that would call). `unmask` (`fish.unmasked`, its caller bound): what fills the masked words, after the repair."""

    src = Path(source)
    locale = LOCALES.get((language or "").lower())
    total = duration if duration is not None else probe_media_duration(src)
    speech = speech or SpeechSpans(src)  # decoded on first use: by the cuts and the repair, once
    if answer is not None:  # the task's cache is neither read nor checked: what it holds is not this answer's
        pieces = [(0.0, total, answer_words(answer, 0.0))]
    else:
        kept = kept_window(cache_root, audio_fingerprint(src), via)
        pieces = _windows(src, cache_root, via, locale, total, caller, offline, speech, kept)
    units = stitch(pieces, segments=False)
    units.sort(key=lambda u: u["start"])  # words do not overlap; output order is time order
    log = [{"windows": [[round(lo, 1), round(hi, 1)] for lo, hi, _ in pieces]}] if len(pieces) > 1 else []
    voiceprints = voiceprints or VOICEPRINTS
    if R.mode(repair) != "off" and answer is None:
        repair_cache = CallCache(cache_root, REPAIR_CACHE, offline=offline,
                                 identity=dict(identity(src, via, locale, kept), provider=REPAIR_CACHE, pad=R.REASK_PAD))

        def ask(lo: float, hi: float) -> list[dict]:
            def call() -> dict:
                if caller is None:
                    raise Mai2Error("no MAI2 key configured")
                current_reporter().debug("mai2 repair call", {"start": round(lo, 1), "end": round(hi, 1), "via": via})
                with tempfile.TemporaryDirectory(prefix="finesub-mai2-") as tmp:
                    return caller(extract_upload_mp3(src, lo, hi, Path(tmp) / "span.mp3"), locale=locale)

            return answer_words(repair_cache.fetch(f"r-{lo:.1f}-{hi:.1f}", call, seconds=hi - lo), lo)

        units, fixes = R.reask(units, via="mai2", name="MAI2", total=total, ask=ask, speech=speech,
                               voiceprints=voiceprints, window=min(kept, route_window(via)),
                               known=cuts.spans_named(repair_cache.names(), "r"))
        log += fixes
        if unmask is not None:
            units, fixes = unmask(units, src, cache_root=cache_root, total=total, speech=speech, offline=offline)
            log += fixes
    return Transcript(MAI2, MODEL, total, "word", turns_from_units(Unit.from_dict(u) for u in units), log)
