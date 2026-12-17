"""Gemini Transcribe 1's local repairs: the stretch written twice, stray speaker tags, collapses, word re-timing by
turns, the windows' voice merge (`speech/joint/retime.py`, `gemini_transcribe.local_fixes`). Light: the aligner,
Silero and the voiceprints are faked."""

from __future__ import annotations

import json

import numpy as np
import pytest

from finesub.speech.joint import gemini_transcribe as G
from finesub.speech.joint import moss_timing, relink
from finesub.speech.joint import retime as RT
from finesub.speech.joint import stage as joint_stage
from finesub.speech.joint import voices


def w(start, end, text, speaker="A", **more):
    return {"start": start, "end": end, "text": text, "speaker": speaker, **more}


class FakeAlign:
    """`retime.Aligner`'s shape: every segment's words spread evenly over [start, end] (shifted by `shift`), or
    None (failed) when `broken`."""

    def __init__(self, shift=0.0, broken=False):
        self.calls, self.context, self.shift, self.broken = [], [], shift, broken

    def __bool__(self):
        return not self.broken

    def __call__(self, segments, all_segments):
        self.calls.append([s["text"] for s in segments])
        self.context.append([s["text"] for s in all_segments])
        if self.broken:
            return None
        out = {}
        for k, s in enumerate(segments):
            toks = moss_timing.units_of(s["text"])
            step = (s["end"] - s["start"]) / max(len(toks), 1)
            out[k] = [{"start": s["start"] + i * step + self.shift, "end": s["start"] + (i + 1) * step + self.shift,
                       "text": t} for i, t in enumerate(toks)]
        return out


# --- text for the aligner ---------------------------------------------------------------------------------


@pytest.mark.parametrize("words, text", [
    (["He", "said,", '"Wait'], 'He said, "Wait'),
    (["well", "(actually)"], "well (actually)"),
    (["said", "(", "yes", ")"], "said (yes)"),
    (["it", "'s"], "it's"),
    (["hello", ","], "hello,"),
    (["今日は", "Thank", "you", "ね。"], "今日はThank youね。"),
    (["안녕", "하세요"], "안녕 하세요"),
    (["what?", "I"], "what? I"),
])
def test_words_are_joined_by_their_characters_not_the_language(words, text):
    assert RT.joined([{"text": t} for t in words]) == text


# --- turns ------------------------------------------------------------------------------------------------


def test_turns_cut_at_silero_silences_not_inside_speech():
    units = [w(k * 0.4, k * 0.4 + 0.4, "あ") for k in range(5)]
    speech = [(0.0, 0.9), (1.4, 2.0)]  # a silence 0.9-1.4: the cut is before the first word starting after 1.15
    assert RT.turns(units, RT.silences(speech)) == [(0, 3), (3, 5)]
    assert RT.turns(units, []) == [(0, 5)]


def test_a_jump_back_in_the_models_times_starts_a_turn_and_no_segment_is_inverted():
    units = [w(10, 10.5, "a"), w(10.5, 11, "b"), w(8, 8.5, "c"), w(8.5, 9, "d")]
    cuts = RT.turns(units, [])
    assert cuts == [(0, 2), (2, 4)]
    assert all(s["start"] < s["end"] for s in (RT.segment(units[i:j]) for i, j in cuts))
    assert RT.segment([w(10, 10.5, "a"), w(8, 8.5, "b")]) == {"start": 8, "end": 10.5, "text": "a b", "speaker": "A"}


def test_turns_cut_at_the_models_own_gaps_speaker_changes_and_seg_max():
    units = [w(0, 1, "a"), w(1, 2, "b"), w(2.5, 3, "c"), w(3, 4, "d", "B")]
    assert RT.turns(units, []) == [(0, 2), (2, 3), (3, 4)]
    long = [w(k, k + 1, "x") for k in range(40)]
    assert [j - i for i, j in RT.turns(long, [])] == [30, 10]


# --- head clamp -------------------------------------------------------------------------------------------


def test_words_the_aligner_starts_before_the_turn_are_spread_from_its_start():
    new = [w(0.5, 0.6, "a"), w(0.6, 0.7, "b"), w(2.0, 2.5, "c")]
    got = RT.clamped(new, 1.0)
    assert got[0]["start"] == 1.0 and got[1]["end"] <= got[2]["start"] == 2.0
    assert all(u["end"] - u["start"] >= RT.MIN_WORD - 1e-9 for u in got[:2])
    assert RT.clamped([w(1.0, 1.2, "a")], 1.0) == [w(1.0, 1.2, "a")]


# --- re-timing --------------------------------------------------------------------------------------------


def test_every_turn_goes_to_the_aligner_in_one_call_and_keeps_nospk():
    units = [w(0, 1, "one", None, nospk=True), w(1, 2, "two", None, nospk=True), w(5, 6, "three", "B")]
    align = FakeAlign()
    got, entry = RT.retimed(units, speech=[(0, 2), (5, 6)], align=align)
    assert len(align.calls) == 1 and align.calls[0] == ["one two", "three"]
    assert [u["text"] for u in got] == ["one", "two", "three"]
    assert [u.get("nospk") for u in got] == [True, True, None] and got[2]["speaker"] == "B"
    assert entry == {"repair": "retimed", "turns": 2, "aligned": 2}


def test_without_the_aligner_or_once_it_failed_every_turn_is_timed_by_silero(monkeypatch):
    warped = []
    monkeypatch.setattr(moss_timing, "warp", lambda seg, spans: warped.append(seg["text"]) or
                        [dict(start=seg["start"], end=seg["end"], text=seg["text"])])
    units = [w(0, 1, "one"), w(5, 6, "two", "B")]
    for align in (FakeAlign(broken=True), RT.Aligner(None, lambda: None)):
        warped.clear()
        got, entry = RT.retimed(units, speech=[(0, 6)], align=align)
        assert warped == ["one", "two"] and entry["aligned"] == 0


def test_nospk_survives_the_silero_fallback():
    units = [w(0, 1, "one", None, nospk=True), w(1, 2, "two", None, nospk=True)]
    got, _ = RT.retimed(units, speech=[(0, 2)], align=FakeAlign(broken=True))
    assert [u.get("nospk") for u in got] == [True, True]


def test_the_aligner_fails_once_warns_once_and_is_off_for_the_rest(monkeypatch):
    from finesub.reporting import current_reporter
    from finesub.speech.joint import aligner

    warned, tries = [], []
    monkeypatch.setattr(current_reporter(), "warning", lambda *a, **k: warned.append(a))

    def boom(*a, **k):
        tries.append((k["device"], k["gated"]))  # Gemini's calls: a gate family of their own on a card
        raise RuntimeError("no model")

    monkeypatch.setattr(aligner, "aligned_units", boom)
    use = joint_stage.AlignerUse(device="cpu")
    align = RT.Aligner(use, lambda: np.zeros(16000, np.int16))
    assert align([{"start": 0, "end": 1, "text": "a"}], []) is None
    assert align([{"start": 0, "end": 1, "text": "a"}], []) is None
    assert tries == [("cpu", True)] and len(warned) == 1 and align.timing == "S5b" and align.error == "no model"


# --- collapse ---------------------------------------------------------------------------------------------


def collapse_case():
    """Ten characters squeezed into 0.2 s at 10 s, then nothing until 15 s, where the next turn starts."""
    return [w(0, 1, "before"), *[w(10 + k * 0.02, 10.02 + k * 0.02, "字") for k in range(10)], w(15, 16, "after", "B")]


def test_a_collapse_is_moved_forward_into_its_hole_and_aligned_with_its_context():
    units = collapse_case()
    align = FakeAlign()
    got, log = RT.collapsed(units, total=20, speech=[(10, 15)], align=align)
    moved = [u for u in got if u["text"] == "字"]
    assert moved[0]["start"] == pytest.approx(10) and moved[-1]["end"] == pytest.approx(15)
    assert [u["text"] for u in got][0] == "before" and got[-1]["text"] == "after"  # output order kept
    assert log[0]["via"] == "aligner" and len(align.calls) == 1
    # the aligner hears the collapse with CONTEXT_WORDS of the model's words either side
    assert align.context[0][1:] == ["before", "after"]


def test_a_collapse_with_a_short_or_quiet_hole_stays():
    units = collapse_case()
    units[-1] = w(10.5, 11, "after", "B")  # the hole is 0.5 s
    assert RT.collapsed(units, total=20, speech=[(10, 15)], align=FakeAlign())[0] == units
    # five characters against 5 s of speech in the hole: under SPREAD_RATE a second of speech
    quiet = [w(0, 1, "before"), *[w(10 + k * 0.02, 10.02 + k * 0.02, "字") for k in range(5)], w(15, 16, "after", "B")]
    got, log = RT.collapsed(quiet, total=20, speech=[(10, 15)], align=FakeAlign())
    assert got == quiet and log[0]["skipped"] == "sparse"


def test_a_collapse_the_aligner_cannot_time_is_spread_by_silero(monkeypatch):
    monkeypatch.setattr(moss_timing, "warp", lambda seg, spans: [dict(start=seg["start"], end=seg["end"], text="字")])
    got, log = RT.collapsed(collapse_case(), total=20, speech=[(10, 15)], align=FakeAlign(broken=True))
    assert log[0]["via"] == "silero" and [u["text"] for u in got].count("字") == 1


def test_two_speakers_in_one_collapse_share_its_hole_by_characters():
    units = [*[w(10 + k * 0.02, 10.02 + k * 0.02, "字", "A") for k in range(10)],
             *[w(10.2 + k * 0.02, 10.22 + k * 0.02, "字", "B") for k in range(10)], w(20, 21, "after", "C")]
    got, log = RT.collapsed(units, total=30, speech=[(10, 20)], align=FakeAlign())
    assert [e["span"] for e in log] == [[10.0, 15.0], [15.0, 20.0]]
    assert {u["speaker"] for u in got if u["start"] < 15} == {"A"}


def test_a_later_run_that_is_earlier_does_not_swallow_the_turn_between():
    """The model writes by speaker: B's collapse comes after A's ordinary words in output order but lies before
    them in time; grouped by time alone, A's words would move with it."""
    a_run = [w(10 + k * 0.02, 10.02 + k * 0.02, "字", "A") for k in range(10)]
    ordinary = [w(30, 31, "ordinary", "A"), w(31, 32, "words", "A")]
    b_run = [w(10.25 + k * 0.02, 10.27 + k * 0.02, "字", "B") for k in range(10)]
    assert RT.groups([*a_run, *ordinary, *b_run]) == [(0, 10), (12, 22)]


def test_a_collapse_keeps_nospk():
    units = [w(0, 1, "before"), *[w(10 + k * 0.02, 10.02 + k * 0.02, "字", None, nospk=True) for k in range(10)],
             w(15, 16, "after", "B")]
    got, _ = RT.collapsed(units, total=20, speech=[(10, 15)], align=FakeAlign())
    assert all(u.get("nospk") for u in got if u["text"] == "字")


# --- the backend's own ------------------------------------------------------------------------------------


def test_a_stretch_written_twice_is_dropped_and_another_speakers_backchannel_stays():
    first = [w(20 + k, 21 + k, f"word{k}") for k in range(10)]
    again = [w(20 + k, 21 + k, f"word{k}") for k in range(8)]
    kept, log = G.repass([*first, *again, w(30, 31, "on")])
    assert [u["text"] for u in kept] == [*(f"word{k}" for k in range(10)), "on"] and log[0]["words"] == 8
    backchannel = [w(20 + k, 21 + k, f"word{k}") for k in range(10)] + [w(12, 12.5, "uh-huh", "B")]
    assert G.repass(backchannel)[0] == backchannel


def test_stray_speaker_tags_are_dropped():
    assert [u["text"] for u in G.unstrayed([w(0, 1, "hi"), w(1, 2, "spk:2"), w(2, 3, "there")])] == ["hi", "there"]


class Speech:
    def probs(self):
        return np.ones(10)

    def pcm(self):
        return np.zeros(160, np.int16)


def test_local_fixes_merge_the_windows_labels_by_voice_only_when_asked(monkeypatch):
    monkeypatch.setattr(moss_timing, "speech_spans", lambda probs: [(0, 10)])
    asked = []

    def merge(blocks, audio, prints, backend, theta):
        asked.append(theta)
        return [("w1:spk:0", "w0:spk:0", 0.95)], []

    monkeypatch.setattr(relink, "merge_by_voice", merge)
    units = [w(0, 2, "hello", "w0:spk:0"), w(2, 2.1, "spk:1", "w0:spk:0"), w(6, 8, "again", "w1:spk:0")]
    got, log = G.local_fixes([dict(u) for u in units], total=10, speech=Speech(), align=FakeAlign(),
                             voiceprints=None, merge_voices=True)
    assert asked == [G.MERGE_THETA] and {u["speaker"] for u in got} == {"w0:spk:0"}
    assert [e["repair"] for e in log] == ["stray_tag", "retimed", "voice_merge"]
    got, _ = G.local_fixes([dict(u) for u in units], total=10, speech=Speech(), align=FakeAlign(),
                           voiceprints=None, merge_voices=False)
    assert asked == [G.MERGE_THETA] and {u["speaker"] for u in got} == {"w0:spk:0", "w1:spk:0"}


# --- the stage ----------------------------------------------------------------------------------------------


def answer(words):
    return {"status": "completed", "steps": [{"content": [{"annotations": [
        {"type": "word_info", "start_offset": f"{a}s", "end_offset": f"{b}s", "speaker": s, "text": t}
        for a, b, t, s in words]}]}]}


def test_a_gemini_transcript_file_is_repaired_locally_without_a_voice_merge(tmp_path, monkeypatch):
    seen = {}

    def fixes(units, *, total, speech, align, voiceprints, merge_voices):
        seen.update(texts=[u["text"] for u in units], merge=merge_voices)
        return units, [{"repair": "retimed", "turns": 1, "aligned": 0}]

    monkeypatch.setattr(G, "local_fixes", fixes)
    units = [w(0, 1, "hi", "1"), w(1, 2, "there", "1")]
    log = []
    got = joint_stage._gemini_file_fixed(units, log, tmp_path / "x.wav", duration=8.0, aligner=None,
                                         speech=Speech(), song=False)
    assert got == units and seen == {"texts": ["hi", "there"], "merge": False}
    assert log[-1] == {"timing": "S5b"}


def test_a_gemini_transcript_file_with_no_words_stops_before_the_audio_is_read(tmp_path, monkeypatch):
    from finesub.media import ffmpeg
    from finesub.speech.joint import moss_local

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    empty = tmp_path / "gemini.json"
    empty.write_text(json.dumps(answer([])), encoding="utf-8")
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)
    monkeypatch.setattr(moss_local, "unusable_reason", lambda backend, tier, dev: None)
    monkeypatch.setattr(G, "local_fixes", lambda *a, **k: pytest.fail("repaired an empty answer"))
    with pytest.raises(joint_stage.JointAsrError, match="holds no gemini-transcribe words"):
        joint_stage.run(source, backend="moss-diarization-aligner", output_path=tmp_path / "a.json",
                        cache_root=tmp_path / "c", language="en", rows="gemini-transcribe", transcript=empty)


def test_combined_mode_asks_gemini_for_no_voice_merge(tmp_path, monkeypatch):
    got = {}

    def transcribe(source, **k):
        got["merge"] = k["merge_voices"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(G, "transcribe", transcribe)
    for forced, merge in ((True, False), (False, True)):
        with pytest.raises(RuntimeError, match="stop here"):
            joint_stage._transcribed_lines("gemini-transcribe", tmp_path / "x.wav", cache_root=tmp_path, language="en",
                                           duration=8.0, params=None, repair="on", aligner=None, gpu_tier=None,
                                           device=None, speech=Speech(), song=False, forced=forced)
        assert got["merge"] is merge


def test_a_task_made_by_a_removed_backend_says_so_before_any_stage(tmp_path):
    aligned, stable = tmp_path / "x-aligned.json", tmp_path / "x-stable.json"
    aligned.write_text(json.dumps({"metadata": {"joint_asr": {"backend": "gemini-35t"}}}), encoding="utf-8")
    with pytest.raises(joint_stage.JointAsrError, match="no longer exists"):
        joint_stage.task_backend(stable, aligned, None)
    stable.write_text(json.dumps({"segments": [], "metadata": {"joint_asr": {"backend": "gemini-35t"}}}),
                      encoding="utf-8")
    with pytest.raises(ValueError, match="no longer exists"):
        voices.ensure(stable, None, warn=lambda m: None)


def test_the_aligner_leaves_out_a_segment_with_no_audio_and_aligns_the_rest(monkeypatch):
    from finesub.speech.joint import aligner

    seen = []
    monkeypatch.setattr(aligner, "_kept", lambda unit: unit)  # transformers' rule: [asr] only
    monkeypatch.setattr(aligner, "_aligned", lambda segments, todo, *a: seen.append(todo) or {})
    segments = [{"start": 0.0, "end": 1.0, "text": "one"}, {"start": 12.0, "end": 13.0, "text": "late"}]
    aligner.aligned_units(segments, all_segments=segments, pcm16k=np.zeros(16000 * 10, np.int16), device="cpu")
    assert seen == [[0]]
