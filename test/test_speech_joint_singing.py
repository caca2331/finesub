"""Where a source is sung (`speech/joint/singing.py`, `SpeechSpans.sung`) and the gates that read it.

No model: the detector is a fake that says where the singing is (the conftest's says nowhere). The network itself
(`dfsmn.py`) is checked for shape only; its numbers against the package's were measured when it was ported.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import pytest

from finesub.speech.joint import mosspro, singing
from finesub.speech.joint import repair as R

SUNG_SPANS = singing.sung_spans  # the real one: collected before the conftest's fake goes in


def sings(monkeypatch, spans):
    """The detector finds `spans` (source seconds); -> how many times it ran."""
    runs = []

    def sung_spans(pcm):
        runs.append(len(pcm()))
        return list(spans)

    monkeypatch.setattr(singing, "sung_spans", sung_spans)
    return runs


def speech(mix=(), total=600.0, **kw):
    return mosspro.SpeechSpans(Path("src.flac"), list(mix), np.zeros(int(total * 16000), np.int16), **kw)


# --- the detector's output ------------------------------------------------------------------------------------


def test_spans_are_the_smoothed_frames_at_the_threshold():
    p = np.zeros(100, np.float32)
    p[10:30] = 1.0
    p[50] = 1.0  # one frame: a fifth after smoothing
    p[70:75] = singing.THRESHOLD  # a mean of THRESHOLD itself counts
    got = singing.spans_of(p)
    # the trailing mean reaches THRESHOLD on the fourth sung frame and keeps it for one frame after the last
    assert got == [(pytest.approx(0.13), pytest.approx(0.31)), (pytest.approx(0.74), pytest.approx(0.75))]
    assert singing.spans_of(np.zeros(0, np.float32)) == []
    assert singing.spans_of(np.ones(3, np.float32)) == [(0.0, pytest.approx(0.03))]  # the head: a mean of fewer


def test_cmvn_is_read_from_a_kaldi_binary_matrix(tmp_path):
    count, sums, squares = 4.0, np.array([4.0, 8.0]), np.array([8.0, 20.0])  # means 1, 2; variances 1, 1
    stats = np.array([[*sums, count], [*squares, 0.0]], "<f8")
    path = tmp_path / "cmvn.ark"
    path.write_bytes(b"\0BDM \4" + struct.pack("<i", 2) + b"\4" + struct.pack("<i", 3) + stats.tobytes())
    mean, scale = singing._cmvn(path)
    assert mean.tolist() == [1.0, 2.0] and scale.tolist() == [1.0, 1.0]
    path.write_bytes(b"\0BFM \4" + path.read_bytes()[6:])
    with pytest.raises(singing.SingingUnavailable):
        singing._cmvn(path)


def test_the_network_takes_the_checkpoints_layers():
    import torch

    from finesub.speech.joint.dfsmn import DetectModel

    args = argparse.Namespace(idim=80, R=8, M=1, H=256, P=128, N1=20, S1=1, N2=20, S2=1, odim=3, dropout=0.1)
    model = DetectModel(args).eval()
    names = set(model.state_dict())
    # the names the published checkpoint holds (strict loading would refuse any other)
    assert {"dfsmn.fc1.0.weight", "dfsmn.fsmn1.lookback_filter.weight", "dfsmn.fsmns.6.fc2.weight",
            "dfsmn.fsmns.6.fsmn.lookahead_filter.weight", "dfsmn.dnns.0.weight", "out.weight"} <= names
    assert len(names) == 45
    out = model(torch.zeros(1, 7, 80))
    assert out.shape == (1, 7, 3) and float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_a_detector_that_does_not_load_warns_once_and_finds_nothing(monkeypatch):
    monkeypatch.setattr(singing, "sung_spans", SUNG_SPANS)
    monkeypatch.setattr(singing, "_DETECTOR", None)
    monkeypatch.setattr(singing, "_FAILED", None)
    tries = []

    def unavailable():
        tries.append(1)
        raise singing.SingingUnavailable("could not fetch the FireRedVAD model")

    monkeypatch.setattr(singing, "Detector", unavailable)
    warned = []
    monkeypatch.setattr(singing, "current_reporter",
                        lambda: type("R", (), {"warning": lambda self, *a, **k: warned.append(a[0])})())
    assert singing.unavailable() is None
    assert singing.sung_spans(lambda: pytest.fail("decoded for a detector that did not load")) == []
    assert singing.sung_spans(lambda: pytest.fail("decoded for a detector that did not load")) == []
    # tried once; each source (each call) says so, a batch's later items included
    assert tries == [1] and warned == ["joint-singing", "joint-singing"] and "FireRedVAD" in singing.unavailable()


def checkpoint(directory, args, extra=None):
    """A FireRedVAD-shaped download in `directory`: AED/model.pth.tar (its `args` and weights, `extra` beside them)
    and an identity AED/cmvn.ark."""
    import torch

    from finesub.speech.joint.dfsmn import DetectModel

    aed = directory / "AED"
    aed.mkdir(parents=True)
    package = {"args": args, "model_state_dict": DetectModel(args).state_dict()}
    if extra is not None:
        package["extra"] = extra
    torch.save(package, aed / "model.pth.tar")
    stats = np.array([[*[0.0] * args.idim, 1.0], [*[1.0] * args.idim, 0.0]], "<f8")
    (aed / "cmvn.ark").write_bytes(b"\0BDM \4" + struct.pack("<i", 2) + b"\4" + struct.pack("<i", args.idim + 1)
                                   + stats.tobytes())


class Unlisted:
    """Not on the load's allow-list."""


SMALL = dict(idim=80, R=2, M=1, H=8, P=4, N1=3, S1=1, N2=2, S2=1, odim=3, dropout=0.0)


def test_the_checkpoint_loads_with_its_namespace_and_nothing_else(tmp_path, monkeypatch):
    from finesub.speech.runtime import hf_weights

    good, bad = tmp_path / "good", tmp_path / "bad"
    checkpoint(good, argparse.Namespace(**SMALL))
    checkpoint(bad, argparse.Namespace(**SMALL), extra=Unlisted())
    monkeypatch.setattr(hf_weights, "prepare_directory", lambda manifest_id: good)
    found = singing.Detector()
    assert found.probabilities(np.zeros(16000, np.int16)).shape == (98,)  # 1 + (16000 - 400) // 160
    monkeypatch.setattr(hf_weights, "prepare_directory", lambda manifest_id: bad)
    with pytest.raises(Exception, match="Unlisted|weights_only|Unsupported global"):
        singing.Detector()


def test_frames_are_the_same_in_chunks_as_whole(tmp_path, monkeypatch):
    """Chunked at CHUNK frames on Kaldi's framing (25 ms windows every 10 ms, none past the end): every frame's
    features are the ones the whole input gives (the network sees each chunk alone, as the package runs it)."""
    import torch

    detector = object.__new__(singing.Detector)
    detector._mean, detector._scale = torch.zeros(80), torch.ones(80)
    detector._model = lambda feat: feat[..., :3]  # the features themselves, the singing column one fbank bin
    pcm = (np.random.default_rng(0).standard_normal(16000 * 3) * 3000).astype(np.int16)[:47_123]
    whole = detector.probabilities(pcm)
    monkeypatch.setattr(singing, "CHUNK", 7)
    chunked = detector.probabilities(pcm)
    assert len(whole) == len(chunked) == 1 + (len(pcm) - 400) // 160
    np.testing.assert_allclose(chunked, whole, rtol=1e-5, atol=1e-4)
    assert len(detector.probabilities(np.zeros(399, np.int16))) == 0


def test_the_switch():
    assert singing.enabled("auto") and singing.enabled(" ON ") and not singing.enabled("off")
    with pytest.raises(ValueError, match="--song-rescue must be one of auto, on, off"):
        singing.enabled("yes")


# --- SpeechSpans --------------------------------------------------------------------------------------------------


def test_the_source_is_detected_once_and_off_detects_nothing(monkeypatch):
    runs = sings(monkeypatch, [(100.0, 104.0)])
    s = speech()
    assert s.sung(98.0, 106.0) == 4.0 and s.sung(300.0, 310.0) == 0.0
    assert s.sung_spans(98.0, 102.0) == [(100.0, 102.0)]
    assert runs == [600 * 16000]
    off = speech(song=False)
    assert off.sung(98.0, 106.0) == 0.0 and off.with_sung(600.0) == [] and runs == [600 * 16000]


def test_heard_is_the_mix_and_the_singing_together(monkeypatch):
    """The detector hears no talk: a gap with talk and singing holds both (neither alone, nor the larger)."""
    sings(monkeypatch, [(12.0, 20.0)])
    s = speech([(10.0, 14.0)], total=30.0)
    assert s.heard(8.0, 22.0) == 10.0 and s.voiced(8.0, 22.0) == 4.0 and s.sung(8.0, 22.0) == 8.0


def test_gemini_times_a_fill_on_the_mix_and_the_singing_together(monkeypatch):
    from finesub.speech.joint import gemini_transcribe

    sings(monkeypatch, [(12.0, 20.0)])
    s = speech([(10.0, 14.0)], total=30.0)
    monkeypatch.setattr(gemini_transcribe, "_voiced_spans", lambda pcm, a, b: [(10.0, 14.0)])
    asked = gemini_transcribe._Sung(s, 8.0, 22.0)
    assert asked.spans(None) == [(10.0, 14.0)]  # not asked yet: the mix alone
    assert asked() == 10.0 and asked.seconds == 8.0
    assert asked.spans(None) == [(10.0, 20.0)]
    assert gemini_transcribe._Sung(s, 8.0, 22.0, 0.0).spans(None) == [(10.0, 14.0)]  # asked, nothing sung


def test_with_sung_puts_the_singing_of_every_long_enough_pause_among_the_mixs_spans(monkeypatch):
    sings(monkeypatch, [(10.2, 10.8), (22.0, 25.0), (35.0, 36.0), (45.0, 52.0), (62.0, 64.0)])
    # pauses: 10-11 s (too short), 20-30 s and 40-55 s, 60-70 s (the tail); 35-36 s is under the mix's own span
    s = speech([(0.0, 10.0), (11.0, 20.0), (30.0, 40.0), (55.0, 60.0)], total=70.0)
    assert s.with_sung(70.0) == [(0.0, 10.0), (11.0, 20.0), (22.0, 25.0), (30.0, 40.0), (45.0, 52.0),
                                 (55.0, 60.0), (62.0, 64.0)]


# --- the gates ------------------------------------------------------------------------------------------------


def u(start, end, text="x"):
    return {"start": start, "end": end, "text": text, "speaker": "A"}


def test_a_gap_silero_misses_on_the_mix_opens_when_it_is_long_and_sung(monkeypatch):
    units = [u(0.0, 10.0), u(40.0, 50.0), u(55.0, 60.0), u(80.0, 90.0), u(120.0, 130.0)]
    # 1.0 s sung in 10-40, 3 s in the 50-55 gap (too short to ask), 0.9 s in 60-80; the mix opens 90-120
    sings(monkeypatch, [(15.0, 16.0), (51.0, 54.0), (65.0, 65.9)])
    found = R.gaps(units, 130.0, speech(mix=[(95.0, 110.0)]))
    assert [(round(g.start, 1), g.sung) for g in found] == [(10.3, 1.0), (90.3, 0.0)]
    assert found[0].heard == 1.0 and found[1].heard == 15.0
    assert [g.song for g in found] == [True, False]


def test_a_gap_the_mix_opens_is_a_song_when_mostly_sung(monkeypatch):
    sings(monkeypatch, [(12.0, 30.0)])
    found = R.gaps([u(0.0, 10.0), u(40.0, 50.0)], 50.0, speech(mix=[(12.0, 14.0)]))
    assert [(g.voiced, g.sung, g.song) for g in found] == [(2.0, 18.0, True)]  # 18 of 29.4 s


def test_a_song_is_reasked_apart_from_the_talk_around_it():
    talk, song, more = R.Gap(0.0, 5.0, 3.0), R.Gap(20.0, 60.0, 0.0, 30.0), R.Gap(70.0, 75.0, 3.0)
    assert [len(s[2]) for s in R.merged([talk, song, more])] == [1, 1, 1]
    assert [len(s[2]) for s in R.merged([talk, R.Gap(20.0, 25.0, 3.0), more])] == [3]


def test_too_dense_for_the_mix_is_judged_again_on_the_singing():
    text = "字" * 400  # 400 weighted characters: 16 s at 25 a second
    asked = []

    def sung():
        asked.append(1)
        return 80.2

    assert R.implausible(text, 15.9, "zh", sung=sung) is None and asked == [1]
    assert R.implausible(text, 15.9, "zh", sung=lambda: 3.0) == "too_dense"
    assert R.implausible(text, 15.9, "zh") == "too_dense"
    R.implausible("字" * 10, 15.9, "zh", sung=lambda: pytest.fail("asked although the mix is enough"))


@pytest.mark.parametrize("song_pad", [R.SONG_PAD, 0.0])
def test_a_song_is_asked_with_its_own_padding_and_talk_with_reask_pad(monkeypatch, song_pad):
    """A song: `song_pad` s either side out to a pause (0: the gap alone, Qwen); the talk beside it REASK_PAD s."""
    from .test_speech_joint_repair import FakeVoiceprints

    sings(monkeypatch, [(12.0, 38.0)])
    units = [u(0.0, 10.0), u(40.0, 50.0), u(60.0, 70.0)]
    asked = []
    _, log = R.reask(units, via="x", name="X", total=80.0, ask=lambda lo, hi: asked.append((lo, hi)) or [],
                     speech=speech(mix=[(0.0, 8.4), (8.8, 10.0), (40.0, 41.2), (41.6, 50.0), (52.0, 58.0),
                                        (60.0, 70.0)], total=80.0),
                     voiceprints=FakeVoiceprints(), window=290.0, song_pad=song_pad)
    (sung_lo, sung_hi), (talk_lo, talk_hi) = asked
    assert [e.get("song") for e in log] == [True, None]
    if song_pad:  # out to the middle of the pause within `cuts.stretch(1)` = 2 s beyond the second
        assert (sung_lo, sung_hi) == pytest.approx((8.6, 41.4))
    else:
        assert (sung_lo, sung_hi) == pytest.approx((10.3, 39.7))
    assert talk_lo <= 50.3 - R.REASK_PAD and talk_hi >= 59.7 + R.REASK_PAD - 0.01
