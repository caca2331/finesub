"""`--asr-fallback` (`speech/joint/fallback.py`): the stretch cut out, the other engine's words put together into
segments, its cache and counts, and who the option is for. When it is asked at all is `wrongscript.settle`'s
(`test_speech_joint.py`)."""

from __future__ import annotations

import wave
from dataclasses import replace

import numpy as np
import pytest

from finesub import settings
from finesub.speech.joint import fallback, mosspro
from finesub.speech.joint import stage as joint_stage
from finesub.speech.joint.cache import CallCache, audio_fingerprint, take_tally
from finesub.speech.joint.mosspro import SpeechSpans
from finesub.speech.joint.model import Transcript, Unit, turns_from_units

RATE = fallback.RATE
#: A pause inside a sentence (0.5 s), a sentence's end, a long pause (3 s) with no mark before it, another speaker.
EN = [("so", 1.0, 1.2, "A"), ("anyway.", 1.7, 2.0, "A"), ("we", 2.0, 2.2, "A"), ("go", 5.2, 5.6, "A"), ("yes", 5.8, 6.1, "B")]


@pytest.fixture
def ramp(monkeypatch):
    """600 s whose every sample tells its second, all of it voiced."""
    monkeypatch.setattr(mosspro, "_silero_spans", lambda pcm, probs=None: [(0.0, len(pcm) / RATE)])
    monkeypatch.setattr(mosspro.moss_timing, "frame_probabilities", lambda pcm, tail=False: np.ones(1, np.float32))
    return SpeechSpans("unread.wav", pcm=np.repeat(np.arange(600, dtype=np.int16), RATE))


def words(rows):
    return turns_from_units([Unit(a, b, t, s) for t, a, b, s in rows])


def test_the_stretch_is_a_recording_of_its_own_and_its_words_come_back_as_segments(ramp, tmp_path):
    seen = []

    def engine(clip, *, cache_root, duration, speech):
        with wave.open(str(clip)) as f:
            pcm = np.frombuffer(f.readframes(f.getnframes()), np.int16)
        seen.append(((f.getframerate(), f.getnchannels()), pcm[0], pcm[-1], duration, cache_root.name))
        assert np.array_equal(speech.pcm(), pcm)
        cache = CallCache(cache_root, "mai2", identity={"audio": audio_fingerprint(clip)})
        cache.fetch("w", lambda: {"ok": 1}, seconds=duration)
        return Transcript("mai2", "m", duration, "word", words(EN)), {}

    CallCache(tmp_path, "moss-pro", identity={}).fetch("s", lambda: {}, seconds=600)
    ask = fallback.filler(engine, speech=ramp, cache_root=tmp_path, song=False)
    got = ask(300.04, 420.0)
    # one speaker's sentences, each with the source's times
    assert [(s["text"], s["speaker"], round(s["start"], 1), round(s["end"], 1)) for s in got] == [
        ("so anyway.", "A", 301.0, 302.0), ("we", "A", 302.0, 302.2), ("go", "A", 305.2, 305.6), ("yes", "B", 305.8, 306.1)]
    assert seen == [((RATE, 1), 300, 419, 120.0, "300.0-420.0")]
    # asked again (a rerun): the same samples, so the answer is read back; both in the task's one count
    ask(300.0, 420.0)
    assert take_tally(tmp_path) == {"mai2": {"audio_sec": 120.0, "cached": 1, "sent": 1},
                                    "moss-pro": {"audio_sec": 600.0, "sent": 1}}


def test_a_failed_fallback_stops_the_task_and_its_requests_are_counted(ramp, tmp_path):
    def engine(clip, *, cache_root, **_):
        def refused():
            raise RuntimeError("no network")
        CallCache(cache_root, "scribe", identity={}).fetch("w", refused, seconds=1)

    with pytest.raises(RuntimeError, match="no network"):
        fallback.filler(engine, speech=ramp, cache_root=tmp_path, song=False)(0.0, 60.0)
    assert take_tally(tmp_path) == {"scribe": {"failed": 1}}


def test_words_past_the_stretch_are_held_to_it_and_none_is_nothing(ramp, tmp_path):
    rows = [("late", 58.0, 63.0, None)]
    ask = fallback.filler(lambda clip, **_: (Transcript("scribe", "m", 60, "word", words(rows)), {}), speech=ramp,
                          cache_root=tmp_path, song=False)
    assert ask(100.0, 160.0) == [{"start": 158.0, "end": 160.0, "text": "late", "speaker": None}]
    rows.clear()
    assert ask(100.0, 160.0) == []


def test_only_a_word_backend_can_be_the_fallback():
    assert (fallback.chosen("gemini"), fallback.chosen("mai2"), fallback.chosen(None)) == ("gemini-transcribe", "mai2", None)
    for name in ("qwen-asr", "moss-local", "nope"):
        with pytest.raises(ValueError, match="--asr-fallback must be one of"):
            fallback.chosen(name)


def _silence(tmp_path, monkeypatch):
    """8 s of silence, read without ffmpeg or Silero: CI's Linux job has neither."""
    from finesub.media import ffmpeg

    source = tmp_path / "talk.wav"
    with wave.open(str(source), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes(np.zeros(RATE * 8, np.int16).tobytes())
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)
    monkeypatch.setattr(ffmpeg, "decode_pcm16k", lambda src, **_: bytes(RATE * 8 * 2))
    monkeypatch.setattr(mosspro.moss_timing, "frame_probabilities",
                        lambda pcm, tail=False: np.zeros(len(pcm) // mosspro.moss_timing.HOP, np.float32))
    return source


@pytest.mark.parametrize("backend, option, config, engine", [
    ("moss-pro", None, None, None), ("moss-pro", "gemini", None, "Gemini Transcribe 1"),
    ("qwen-asr", None, "scribe", "ElevenLabs Scribe"), ("qwen-asr", "mai2", "scribe", "MAI-Transcribe-2.5"),
    ("scribe", None, "mai2", None),
])
def test_the_option_reaches_the_engines_that_check_the_language(backend, option, config, engine, tmp_path, monkeypatch):
    from finesub.stages import run_pipeline

    source = _silence(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "ASR_FALLBACK", replace(settings.ASR_FALLBACK, default=config))
    seen = []

    def transcribe(name, src, *, duration, flaws, **_):
        seen.append((flaws.engine or None, flaws.settled))
        return Transcript(name, "m", duration, "segment", words([("hello there.", 0.5, 3.0, "S01")])), {}

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    run_pipeline(source, output_path=tmp_path / "out" / "talk.srt", stage="aligned", asr=backend, language="en",
                 asr_aligner="off", asr_fallback=option)
    assert seen == [(engine, engine is not None)]


@pytest.mark.parametrize("language, option, config, said", [
    (None, "mai2", None, True), ("tr", "mai2", None, True), ("ja", "mai2", None, False), (None, None, "mai2", False)])
def test_the_option_says_when_no_language_is_checked(language, option, config, said, tmp_path, monkeypatch):
    """Given for this run and never going to be asked: said once. `[asr] fallback` is a standing preference: not."""
    from finesub.reporting import reporting_to

    from .support.fakes import WarningRecorder

    source = _silence(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "ASR_FALLBACK", replace(settings.ASR_FALLBACK, default=config))
    monkeypatch.setattr(joint_stage, "transcribe", lambda name, src, *, duration, **_: (
        Transcript(name, "m", duration, "segment", words([("hello there.", 0.5, 3.0, "S01")])), {}))
    reporter = WarningRecorder()
    with reporting_to(reporter):
        joint_stage.run(source, backend="moss-pro", output_path=tmp_path / "a.json", cache_root=tmp_path / "cloud",
                        language=language, aligner="off", fallback=option)
    assert ("asr-fallback-unchecked" in reporter.codes()) is said


def test_the_option_on_a_backend_that_checks_nothing_stops_before_any_work(tmp_path):
    from finesub.stages import run_pipeline

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x")
    for backend in ("mai2", "local"):
        with pytest.raises(ValueError, match="--asr-fallback only applies to --asr moss-pro and qwen-asr"):
            run_pipeline(source, output_path=tmp_path / "talk.srt", stage="aligned", asr=backend, asr_fallback="scribe")
    assert not list(tmp_path.glob("talk-*"))
