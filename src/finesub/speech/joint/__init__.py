"""Joint ASR backends: one model hands back the whole transcript with its times and speakers, in place of
separation, VAD, Whisper and acoustic diarization. In the cloud: MAI2, ElevenLabs Scribe, Gemini Transcribe 1,
MOSS Pro and Qwen-Audio 3.1 ASR;
on this machine's GPU: open MOSS-Transcribe-Diarize with run-time rescues (`moss_local`), or the same model choosing
only the speakers of another backend's lines (`moss-diarization-aligner`, `moss_local.forced`).

Each provider module turns the source audio into a `model.Transcript` -- the
provider's words (or, for the two MOSS, its segments) grouped into speaker turns in
the order the provider emitted them. The cloud ones cache every call's raw answer in the
task directory (`cache.CallCache`), so a rerun spends no quota; local MOSS caches nothing (its
`-aligned.json` is the result). What happens to the turns after that (line building, timing,
overlap rules) is not here.

What each provider does and why it is wired this way: `docs/joint-asr.md`.
"""

from __future__ import annotations

import threading

LOCAL = "local"
MAI2 = "mai2"
GEMINI_TRANSCRIBE = "gemini-transcribe"
MOSS_PRO = "moss-pro"
MOSS_LOCAL = "moss-local"
SCRIBE = "scribe"
QWEN = "qwen-asr"
MOSS_DIAR_ALIGNER = "moss-diarization-aligner"

BACKENDS = (LOCAL, MAI2, GEMINI_TRANSCRIBE, MOSS_PRO, MOSS_LOCAL, SCRIBE, QWEN, MOSS_DIAR_ALIGNER)
#: Where `moss-diarization-aligner` takes its lines from (`--asr-rows`): the word backends.
ROWS_BACKENDS = (MAI2, SCRIBE, GEMINI_TRANSCRIBE)
#: Backends whose answers are checked against `--language` (`wrongscript`): what `--asr-fallback` applies to.
SCRIPT_CHECKED = (MOSS_PRO, QWEN)
#: What `--asr-fallback` may name (`fallback`): the word backends.
FALLBACK_BACKENDS = ROWS_BACKENDS
#: Backends computing on this machine's GPU: their batch items go on the GPU lane.
GPU_BACKENDS = (LOCAL, MOSS_LOCAL, MOSS_DIAR_ALIGNER)
#: Backends running local MOSS: they need its card (checked before anything is spent) and take GPU_LOCK.
LOCAL_MOSS_BACKENDS = (MOSS_LOCAL, MOSS_DIAR_ALIGNER)
#: Backends whose transcript comes in segments (segment times, one speaker each, overlapping across speakers):
#: their units are timed by Silero (S5b) or the forced aligner (S6b), and each turn is split on its own. Qwen's
#: sentences are taken as segments (its words abut, so its sentence edges are the times it gets right).
SEGMENT_BACKENDS = (MOSS_PRO, MOSS_LOCAL, QWEN)
#: Owner 2026-10-30: the short names follow the provider's current model, so a
#: newer model moves the alias instead of renaming the option. `moss` is MOSS Pro.
ALIASES = {"gemini": GEMINI_TRANSCRIBE, "moss": MOSS_PRO, "qwen": QWEN}
#: One joint model computing on the GPU at a time: the forced aligner (`--asr-aligner`, cloud items on the batch's
#: network lane) and local MOSS (the GPU lane; `moss-diarization-aligner` only around its decode, since getting its
#: lines may run the aligner, and the lock is not re-entrant).
GPU_LOCK = threading.Lock()
CHOICES = (*BACKENDS, *ALIASES)


def resolve_backend(name: str) -> str:
    """The full backend name for an option value (aliases resolved); metadata records this."""

    value = name.strip().lower()
    value = ALIASES.get(value, value)
    if value not in BACKENDS:
        raise ValueError(f"unknown ASR backend {name!r}; choose one of {', '.join(CHOICES)}")
    return value
