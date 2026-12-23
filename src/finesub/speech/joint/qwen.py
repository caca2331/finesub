"""Qwen-Audio 3.1 ASR (`qwen-audio-3.1-asr-flash`, Alibaba Cloud Model Studio / DashScope, Beijing region).

The synchronous model takes at most 5 minutes of audio a request, so the source is cut into windows of at most
WINDOW s at Silero pauses (`cuts.window`, as MAI2's and Gemini's: each ends in the `cuts.REACH` s before WINDOW, the next
starts 60-90 s before that end, at a pause the previous window's sentences break at where one does). Each window
goes as a base64 data URI of the upload MP3 (`extract_upload_mp3`) in one request: about 12 s for a 290 s window,
where the temporary OSS upload of the 2026-11 experiment took 3-8 minutes. Windows are sent one after another, since
the next one's start reads the previous one's answer.

The answer is sentences, each one speaker's (`speaker_id`, consistent within one window only), with words whose
times abut (no pause shows inside a sentence) and whose trailing `punctuation` comes apart. Each sentence becomes
one segment (the experiment's arm QS2): the stage times its units like the MOSS backends' (Silero, or the forced
aligner with Whisper re-timing, `--asr-aligner`), so the sentence edges, which are where Qwen's times are good,
are kept. Latin text comes as sub-word pieces joined back into words (`lines.join_pieces`). Windows are stitched
like MOSS Pro's pieces (each window's labels apart, `w<k>:`), then the labels are merged by voice over the whole
source (`relink.merge_by_voice`).

Repair (`--asr-repair on`, `docs/joint-asr.md`「退化的修补」): Qwen bills by tokens, so a gap Silero hears speech
in is asked of Qwen again as MAI2's are (`repair.reask`): the words inside the gap, less an edge that repeats the
neighbours, become one segment a sentence (`segments_of`), their speakers matched by voice, else `unknown`; a song
is asked as the gap alone (SONG_PAD). The re-asks are cached under `cache_root/qwen-asr-repair/`.

A stretch written in the wrong language (a window that began in real Chinese goes on writing Chinese after the
talk turns Japanese) is found where two windows write their overlap in different languages and asked again before
the windows are stitched (`langfix`), whatever `--asr-repair` says; where that stays undecided or a call fails,
Qwen-Audio 3.0 (FALLBACK_MODEL) is asked once (`fallback`). Its answer has no `sentences`, one `sentence` with the
words and no speakers (it does no diarization): `_sentences` cuts it after sentence-end punctuation. The re-asks are
cached beside the repair's (`l-…`, 3.0's `l3-…`).

With diarization on the service ignores `language_hints` (its documentation), so the language is not sent; with
`--language` given, a window whose letters are mostly in another script is asked again in halves, then settled
(`wrongscript`, as MOSS Pro's).

A request goes on the first key of the `QWEN_ASR` pool that has not been refused in this process (`REFUSED`, as
Scribe's pool keeps it); a key refused (unauthorised, account in arrears, model not open to it) is skipped from then
on, every later source of a batch included, with one warning, and the next one takes the request. The keys bill the account per token (pay as you go): there is no daily quota to track. Which key
answered is recorded in the answer (`mosspro.KEY_FIELD`).

Why it is wired this way, and the readouts: `docs/joint-asr.md`, Qwen.
"""

from __future__ import annotations

import base64
import itertools
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from finesub import api_keys
from finesub.api_http import CONNECT_TIMEOUT_SECONDS, RETRYABLE_TRANSPORT, api_http_client, retryable_status
from finesub.media.ffmpeg import extract_upload_mp3, probe_media_duration
from finesub.reporting import current_reporter

from . import QWEN, cuts, langfix, wrongscript
from . import repair as R
from .cache import CallCache, audio_fingerprint
from .lines import join_pieces, spaced
from .model import Transcript, Unit, segment_turns
from .mosspro import KEY_FIELD, SpeechSpans
from .relink import VOICEPRINTS, Voiceprints, merge_by_voice
from .stitch import stitch
from .wrongscript import wrong_script

MODEL = "qwen-audio-3.1-asr-flash"
#: Asked once where a wrong-language stretch stays undecided or a call fails (`langfix`): another model version.
FALLBACK_MODEL = "qwen-audio-3.0-asr-flash"
API = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
#: Under the 5 minutes a request takes, with room for the MP3's frame padding.
WINDOW = 290.0
#: The least overlap of two windows (`cuts.OVERLAP`), as the cached answers' identity records it.
OVERLAP = cuts.OVERLAP[0]
#: In the message of a window the model heard no words in (HTTP 400, code CLIENT_ERROR): an empty window, not a
#: failure (the first 290 s of all five hina episodes measured: an opening jingle, no talk).
NO_WORDS = "ASR_RESPONSE_HAVE_NO_WORDS"
#: The cache directory of the repair's re-asks, beside the windows'.
REPAIR_CACHE = f"{QWEN}-repair"
#: A song's re-ask is the gap alone (`repair.reask`'s `song_pad`): with a second of talk beside it Qwen wrote the talk
#: and left the song out (the music bench: 57% of C2's song lyrics left out at 1 s, 3% at none; owner 2026-12-10).
SONG_PAD = 0.0
#: Error codes that say this key cannot be used (the rest of a 4xx is the request's fault and stops the run).
REFUSED_CODES = frozenset({"InvalidApiKey", "Arrearage", "AccessDenied", "AccessDenied.Unpurchased",
                           "Model.AccessDenied", "AllocationQuota.FreeTierOnly"})
#: Seconds between attempts after a retryable status (`api_http.retryable_status`; Retry-After wins) or no answer.
RETRY_WAITS = (30.0, 60.0, 120.0)
MAX_RETRY_AFTER = 300.0
#: The price it prints (2026-11, Beijing): CNY per million input and output tokens, and the tokens an audio hour
#: costs in a 290 s window (input 12.5 a second; output measured on Japanese talk, 4.9 a second).
CNY_PER_M_INPUT = 0.8
CNY_PER_M_OUTPUT = 2.7
INPUT_TOKENS_PER_HOUR = 45_000
OUTPUT_TOKENS_PER_HOUR = 17_500
#: What the windows' overlap adds to the audio sent: 60-90 s of every window after the first (1.26-1.30 times the
#: source on five 37-46 minute episodes).
OVERLAP_SHARE = 0.28
#: What the repair's re-asks add to the audio sent, by the survey (18 spans asked, 0.20 h over 7.2 h of 18 items).
#: The singing gate (`singing.py`) leaves these as they were: on talk it opens 0.8-2.7 more gaps an hour (two sets);
#: on the 4.7 h set, its gaps (a song is asked as the gap alone) are an estimated 0.7% more audio (no re-asks were
#: run there). A source that is mostly songs re-asks more.
REPAIR_SHARE = 0.03
#: Keys refused in this process (key id -> why): every Caller skips them, so a batch asks a refused key once.
REFUSED: dict[str, str] = {}
#: The same for FALLBACK_MODEL: a key refused for 3.0 may still be open to 3.1.
FALLBACK_REFUSED: dict[str, str] = {}
#: The punctuation after which FALLBACK_MODEL's one `sentence` is cut into sentences.
SENTENCE_ENDS = ("。", "？", "！", "?", "!", "…", ".")


class QwenAsrError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, code: str = ""):
        super().__init__(message)
        self.status, self.code = status, code


class QwenRefused(QwenAsrError):
    """The key cannot be used (REFUSED_CODES, 401, 403): the next key takes the request."""


# --- reading an answer ------------------------------------------------------------------------------------


def _sentences(answer: dict) -> list[dict]:
    """The answer's sentences; FALLBACK_MODEL's one `sentence` (no `sentences`) cut after each word whose punctuation
    ends a sentence (SENTENCE_ENDS), speakerless."""
    output = answer.get("output") or {}
    one = output.get("sentence")
    if output.get("sentences") is not None or not one:
        return output.get("sentences") or []
    words = [w for w in one.get("words") or [] if w.get("begin_time") is not None]
    if not words:
        return [one]
    out, cur = [], []
    for w in words:
        cur.append(w)
        if any(ch in SENTENCE_ENDS for ch in w.get("punctuation") or "") or w is words[-1]:
            out.append({"begin_time": cur[0]["begin_time"], "end_time": cur[-1]["end_time"], "text": "", "words": cur})
            cur = []
    return out


def _speaker(value) -> str | None:
    return None if value is None else f"S{value}"


def answer_units(answer: dict, offset: float = 0.0) -> list[dict]:
    """Word units in output order (`lines.join_pieces`, one sentence at a time), each word's trailing punctuation
    put back on it; a word without its own `speaker_id` takes its sentence's."""
    def pieces(s: dict) -> list[dict]:
        speaker = _speaker(s.get("speaker_id"))
        return [{"start": round(w["begin_time"] / 1000 + offset, 3), "end": round(w["end_time"] / 1000 + offset, 3),
                 "text": (w.get("text") or "") + (w.get("punctuation") or ""),
                 "speaker": speaker if w.get("speaker_id") is None else _speaker(w["speaker_id"])}
                for w in s.get("words") or [] if w.get("begin_time") is not None]

    return join_pieces(pieces(s) for s in _sentences(answer))


def segment_units(answer: dict, offset: float = 0.0) -> list[dict]:
    """Each sentence as one segment, its text rebuilt from its words (`answer_units`), else the sentence's text; the
    times are the sentence's."""
    out = []
    for s in _sentences(answer):
        text = _text(answer_units({"output": {"sentences": [s]}})) or (s.get("text") or "").strip()
        if text.strip():
            out.append({"start": round(s["begin_time"] / 1000 + offset, 3),
                        "end": round(s["end_time"] / 1000 + offset, 3), "text": text,
                        "speaker": _speaker(s.get("speaker_id"))})
    return out


def _text(words: Sequence[dict]) -> str:
    text = ""
    for u in words:
        text += (" " if text and spaced(text, u["text"]) else "") + u["text"]
    return text


def reask_words(answer: dict, offset: float) -> list[dict]:
    """A re-ask's words (`answer_units`), each with the index of its sentence (`sentence`), for `segments_of`."""
    return [dict(w, sentence=i) for i, s in enumerate(_sentences(answer))
            for w in answer_units({"output": {"sentences": [s]}}, offset)]


def segments_of(words: Sequence[dict]) -> list[dict]:
    """Recovered words (`reask_words`, in order) as segments: one a run of the same sentence and speaker, its times
    its first and last word's."""
    out = []
    for _, run in itertools.groupby(words, key=lambda w: (w["sentence"], w["speaker"])):
        run = list(run)
        out.append({"start": run[0]["start"], "end": run[-1]["end"], "text": _text(run), "speaker": run[0]["speaker"]})
    return out


# --- calling ----------------------------------------------------------------------------------------------


def _client():
    import httpx

    return api_http_client(httpx.Timeout(300.0, connect=CONNECT_TIMEOUT_SECONDS))


def body(audio: Path, model: str = MODEL) -> dict:
    """One window's request: the MP3 as a data URI, diarization on (the language is not sent: diarization makes the
    service ignore it; FALLBACK_MODEL does no diarization, flag or not)."""
    data = base64.b64encode(audio.read_bytes()).decode("ascii")
    return {"model": model,
            "input": {"messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": f"data:audio/mpeg;base64,{data}"}}]}]},
            "parameters": {"format": "mp3", "sample_rate": "16000", "speaker_diarization_enabled": True}}


def _error(r) -> tuple[str, str]:
    try:
        payload = r.json()
    except ValueError:
        return "", r.text[:2000]
    return str(payload.get("code") or ""), str(payload.get("message") or r.text[:2000])


@dataclass
class Caller:
    """The `QWEN_ASR` pool: a request on the first key not refused in this process (module docstring). `announce`
    is called before each request, `on_first` once before the first (the bill estimate); `model` the one asked, with
    its own `refused` table (FALLBACK_MODEL: FALLBACK_REFUSED)."""

    model: str = MODEL
    entries: Sequence[api_keys.ApiKeyEntry] | None = None
    announce: Callable[[], None] = lambda: None
    on_first: Callable[[], None] = lambda: None
    sleep: Callable[[float], None] = time.sleep
    refused: dict[str, str] = field(default_factory=lambda: REFUSED)
    _started: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def keys(self) -> Sequence[api_keys.ApiKeyEntry]:
        if self.entries is None:
            self.entries = api_keys.resolve_pool(api_keys.QWEN_ASR_POOL, api_keys.read_dotenv())
        if not self.entries:
            raise QwenAsrError(f"--asr {QWEN} needs {api_keys.POOL_SPECS[api_keys.QWEN_ASR_POOL].env_name} in .env")
        return self.entries

    def __call__(self, audio: Path) -> dict:
        keys = self.keys()
        with self._lock:
            first, self._started = not self._started, True
        if first:
            self.on_first()
        self.announce()
        for entry in keys:
            if entry.key_id in self.refused:
                continue
            try:
                return {**self._ask(entry.key, audio), KEY_FIELD: entry.label}
            except QwenRefused as error:
                self.refused[entry.key_id] = str(error)[:300]
                current_reporter().warning("qwen-key-refused",
                                           f"Qwen 的 key {entry.label} 被 {self.model} 拒了（{error.code or error.status}），"
                                           "这次运行不再拿它问这个模型", impact="改用池里的下一把 key")
        why = "; ".join(f"{e.label}: {self.refused.get(e.key_id, '')}" for e in keys)
        raise QwenAsrError(f"every {api_keys.POOL_SPECS[api_keys.QWEN_ASR_POOL].env_name} key was refused ({why})")

    def _ask(self, key: str, audio: Path) -> dict:
        request = body(audio, self.model)
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                with _client() as client:
                    r = client.post(API, headers={"Authorization": f"Bearer {key}"}, json=request)
            except RETRYABLE_TRANSPORT:
                if attempt == len(RETRY_WAITS):
                    raise
                self.sleep(RETRY_WAITS[attempt])
                continue
            if r.status_code < 400:
                return r.json()
            code, message = _error(r)
            if r.status_code == 400 and NO_WORDS in f"{code} {message}":
                return {"output": {"sentences": []}, "no_words": message[:500]}
            if r.status_code in (401, 403) or code in REFUSED_CODES:
                raise QwenRefused(f"HTTP {r.status_code} {code}: {message[:500]}", status=r.status_code, code=code)
            if retryable_status(r.status_code) and attempt < len(RETRY_WAITS):
                after = r.headers.get("Retry-After", "")
                wait = float(after) if after.replace(".", "", 1).isdigit() else RETRY_WAITS[attempt]
                if wait > MAX_RETRY_AFTER:
                    raise QwenAsrError(f"HTTP {r.status_code}: the service asks to wait {wait:.0f} s; try again later",
                                       status=r.status_code, code=code)
                self.sleep(wait)
                continue
            raise QwenAsrError(f"HTTP {r.status_code} {code}: {message}", status=r.status_code, code=code)
        raise QwenAsrError("no answer after retries")


def estimate(duration: float, repair: str = "off") -> str:
    """The bill line printed before the first request; `repair` is `--asr-repair`."""
    hours = duration / 3600 * (1 + OVERLAP_SHARE + (REPAIR_SHARE if R.mode(repair) != "off" else 0.0))
    cny = hours * (INPUT_TOKENS_PER_HOUR * CNY_PER_M_INPUT + OUTPUT_TOKENS_PER_HOUR * CNY_PER_M_OUTPUT) / 1e6
    more = (f" and about {REPAIR_SHARE:.0%} more for re-asking gaps (--asr-repair off: none)"
            if R.mode(repair) != "off" else "")
    return (f"Warning: Qwen-Audio 3.1 bills per token: {duration / 3600:.2f} h of audio, about {hours:.2f} h sent with "
            f"the windows' overlap{more}, about CNY {cny:.2f} (2026-11 price), less what is cached; a stretch "
            "written in the wrong language is asked again where one is found")


def print_estimate(duration: float, repair: str = "off") -> None:
    print(estimate(duration, repair), file=sys.stderr)  # product output


# --- one source -------------------------------------------------------------------------------------------


def identity(source: Path, language: str | None) -> dict:
    return {"provider": QWEN, "model": MODEL, "window": WINDOW, "overlap": OVERLAP, "language": language,
            "audio": audio_fingerprint(source)}


def transcribe(
    source: str | Path,
    *,
    cache_root: str | Path,
    language: str | None,
    repair: str,
    caller: Callable[[Path], dict] | None = None,
    fallback: Callable[[Path], dict] | None = None,
    offline: bool = False,
    duration: float | None = None,
    speech: SpeechSpans | None = None,
    voiceprints: Voiceprints | None = None,
    flaws: wrongscript.Flaws = wrongscript.STOP,
) -> Transcript:
    """The source's Qwen transcript (one turn per sentence, by start); every window's answer cached under
    `cache_root/qwen-asr/`, the repair's and the wrong-language re-asks' under `cache_root/qwen-asr-repair/`. `repair`
    is `--asr-repair` (`repair.MODES`; `quota` is `on`: Qwen has no daily quota); `fallback` the FALLBACK_MODEL
    caller (`langfix`), none: not asked; `flaws` what becomes of a stretch no retry put into the source's script."""
    src = Path(source)
    total = duration if duration is not None else probe_media_duration(src)
    speech = speech or SpeechSpans(src)
    cache = CallCache(cache_root, QWEN, identity=identity(src, language), offline=offline)
    log: list[dict] = []
    keys: list[list] = []

    def ask(name: str, lo: float, hi: float, cache: CallCache = cache, via=caller) -> dict:
        def call() -> dict:
            if via is None:
                raise QwenAsrError(f"--asr {QWEN}: no key configured")
            current_reporter().debug("qwen call", {"name": name, "start": round(lo, 1), "end": round(hi, 1)})
            with tempfile.TemporaryDirectory(prefix="finesub-qwen-") as tmp:
                return via(extract_upload_mp3(src, lo, hi, Path(tmp) / "window.mp3"))

        answer = cache.fetch(name, call, seconds=hi - lo)
        keys.append([name, answer.get(KEY_FIELD)])
        return answer

    def window(lo: float, hi: float) -> tuple[float, float, list[dict]]:
        name = f"w-{lo:.1f}-{hi:.1f}"
        segs = segment_units(ask(name, lo, hi), lo)
        if wrong_script(segs, language):
            segs = wrongscript.settle(
                segs, lo, hi, hi, name=name, engine="Qwen", language=language, flaws=flaws, cached=cached,
                ask=lambda call, a, b: segment_units(ask(call, a, b), a), pauses=lambda: cuts.pauses_of(speech.spans()), log=log).segments
        return lo, hi, segs

    pauses = cuts.pauses_of(speech.spans()) if total > WINDOW else []
    cached = cache.names()
    known = cuts.spans_named(cached, "w")
    pieces: list[tuple[float, float, list[dict]]] = []
    after, breaks = None, []
    while True:  # each window's start at a pause the previous window's sentences break at too, where one does
        (lo, hi), last = cuts.window(0.0, total, WINDOW, pauses, after, breaks=breaks, known=known)
        pieces.append(window(lo, hi))
        if last:
            break
        after, breaks = hi, cuts.segment_breaks(pieces[-1][2])
    again = CallCache(cache_root, REPAIR_CACHE, offline=offline,
                      identity=dict(identity(src, language), provider=REPAIR_CACHE, pad=R.REASK_PAD))
    def reask(lo: float, hi: float) -> list[dict]:
        """Qwen-Audio 3.1 on [lo, hi]; where only the fallback's answer is cached (3.1 failed there before), a
        failure, so that the cached fallback is read as on the first run instead of asking 3.1 again (or, with
        calls off, missing the cache and keeping the wrong text)."""
        name = f"l-{lo:.1f}-{hi:.1f}"
        if fallback is not None and again.load(name) is None and again.load(f"l3-{lo:.1f}-{hi:.1f}") is not None:
            raise QwenAsrError(f"{MODEL} failed on {lo:.0f}-{hi:.0f} s before; {FALLBACK_MODEL}'s answer is cached")
        return segment_units(ask(name, lo, hi, again), lo)

    log += langfix.fix(pieces, reask,
                       None if fallback is None else
                       lambda lo, hi: segment_units(ask(f"l3-{lo:.1f}-{hi:.1f}", lo, hi, again, fallback), lo))
    segs = sorted(pieces[0][2], key=lambda s: s["start"]) if len(pieces) == 1 else stitch(pieces, segments=True)
    if len(pieces) > 1:
        log.append({"windows": [[round(lo, 1), round(hi, 1)] for lo, hi, _ in pieces]})
    log.append({"keys": keys})
    merges, unknown = merge_by_voice(segs, speech.pcm, voiceprints or VOICEPRINTS, "Qwen",
                                     unmerged="，每窗的标签各自当新人")
    if unknown:
        log.append({"unknown": [list(u) for u in unknown]})
    if merges:
        log.append({"merge": [list(m) for m in merges]})
    if R.mode(repair) != "off":
        segs, fixes = R.reask(segs, via=QWEN, name="Qwen", total=total, speech=speech,
                              ask=lambda lo, hi: reask_words(ask(f"r-{lo:.1f}-{hi:.1f}", lo, hi, again), lo),
                              voiceprints=voiceprints or VOICEPRINTS, window=WINDOW,
                              known=cuts.spans_named(again.names(), "r"), shape=segments_of,
                              breaks_of=cuts.segment_breaks, song_pad=SONG_PAD)
        log += fixes
    return Transcript(QWEN, MODEL, total, "segment", segment_turns([Unit.from_dict(s) for s in segs]), log)
