"""`moss-diarization-aligner`'s voice marks (`moss_local.voice_marks`): which lines are marked low and what their
alternative is, scored on fake voiceprints; and how the mark travels to the speaker judge (the joint rows'
`extras["voice"]`; a joined cue drops it: `test_speech_joint_diar_aligner`)."""

from __future__ import annotations

import json

import numpy as np

from finesub.speech.diarization.stage import write_joint_rows
from finesub.speech.joint import lines as L
from finesub.speech.joint.model import UNKNOWN_SPEAKER
from finesub.speech.joint.moss_local import voice_marks as V
from finesub.speech.joint.stitch import stitch

A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def lines_of(n, seconds=2.0):
    return [{"start": 3.0 * i, "end": 3.0 * i + seconds, "text": f"t{i}"} for i in range(n)]


def part(lo, hi, picks):
    return {"lo": lo, "hi": hi, "kv": None, "rows": [{"row": i, "pick": p, "cands": {}} for i, p in picks.items()]}


def one(n):
    """Every line kept from the only part."""
    return {i: 0 for i in range(n)}


def test_a_line_that_sounds_like_the_other_pick_is_marked_with_that_pick_s_label():
    lines = lines_of(6)
    picks = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    vecs = {0: A, 1: A, 2: B, 3: B, 4: B, 5: B}  # line 2: picked 0, sounds like pick 1
    speakers = ["S01", "S01", "S01", "S02", "S02", "S02"]
    got = V.scored(lines, [part(0, 20, picks)], speakers, one(6), vecs, {i: 5.0 for i in vecs})
    assert got == {2: "S02"}


def test_no_mark_on_a_short_line_on_its_own_label_or_on_the_unknown_speaker():
    picks = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    vecs = {0: A, 1: A, 2: B, 3: B, 4: B, 5: B}
    clean = {i: 5.0 for i in vecs}
    short = lines_of(6)
    short[2]["end"] = short[2]["start"] + 0.8
    assert V.scored(short, [part(0, 20, picks)], ["S01"] * 3 + ["S02"] * 3, one(6), vecs, clean) == {}
    # the parts' picks were linked into one person: the alternative is the line's own label
    assert V.scored(lines_of(6), [part(0, 20, picks)], ["S01"] * 6, one(6), vecs, clean) == {}
    unknown = ["S01"] * 3 + [UNKNOWN_SPEAKER] * 3
    assert V.scored(lines_of(6), [part(0, 20, picks)], unknown, one(6), vecs, clean) == {}


def test_a_pick_with_too_little_clean_voice_has_no_centroid():
    picks = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    vecs = {0: A, 1: A, 2: B, 3: B, 4: B, 5: B}
    speakers = ["S01"] * 3 + ["S02"] * 3
    thin = {0: 1.0, 1: 1.0, 2: 5.0, 3: 5.0, 4: 5.0, 5: 5.0}  # pick 0 without line 2: 2 s, under MIN_LABEL
    assert V.scored(lines_of(6), [part(0, 20, picks)], speakers, one(6), vecs, thin) == {}


def test_a_line_is_scored_in_the_part_its_label_was_kept_from():
    lines = lines_of(8)
    picks = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 0, 7: 1}
    vecs = {i: A if p == 0 else B for i, p in picks.items()}
    vecs[6] = B  # sounds like pick 1 in the first part; in the second its pick has no other voice
    speakers = ["S01"] * 3 + ["S02"] * 3 + ["S01", "S02"]
    first = part(0.0, 21.0, picks)
    second = part(18.0, 30.0, {6: 0, 7: 1, 3: 1, 4: 1, 5: 1})
    clean = {i: 5.0 for i in vecs}
    kept = {**one(6), 6: 0, 7: 1}
    assert V.scored(lines, [first, second], speakers, kept, vecs, clean) == {6: "S02"}
    # the hand-over gave line 6 to the second part (a pause away from the midpoint): scored there, not marked
    assert V.scored(lines, [first, second], speakers, {**kept, 6: 1}, vecs, clean) == {}
    # an empty part (no line inside it) between them changes nothing
    assert V.scored(lines, [first, part(21.0, 22.0, {}), second], speakers, {**kept, 7: 2}, vecs, clean) == {6: "S02"}
    # a line no part kept is not scored
    assert V.scored(lines, [first, second], speakers, {k: v for k, v in kept.items() if k != 6}, vecs, clean) == {}


def test_the_stitched_units_say_which_part_kept_each_line():
    # the forced decode's units, as `label_rows` builds them: one line set, each line in every part it lies inside
    first = [{"row": i, "start": 3.0 * i, "end": 3.0 * i + 2, "speaker": "0", "part": 0} for i in range(8)]
    second = [{"row": i, "start": 3.0 * i, "end": 3.0 * i + 2, "speaker": "1", "part": 2} for i in range(5, 12)]
    got = {u["row"]: u["part"] for u in stitch([(0.0, 24.0, first), (15.0, 36.0, second)], segments=False,
                                                orphans="row")}
    assert set(got) == set(range(12)) and got[0] == 0 and got[11] == 2


def test_the_joint_rows_give_the_judge_the_alternative_as_its_track(tmp_path):
    lines = [{"start": 0.0, "end": 2.0, "text": "a", "line_speaker": "S01"},
             {"start": 3.0, "end": 5.0, "text": "b", "line_speaker": "S01",
              L.SPEAKER_VOICE: {"tier": "low", "alternative": "S02"}},
             {"start": 6.0, "end": 8.0, "text": "c", "line_speaker": "S02"},
             {"start": 9.0, "end": 11.0, "text": "d", "line_speaker": "S02",
              L.SPEAKER_VOICE: {"tier": "low", "alternative": "S09"}}]
    stable = tmp_path / "t-stable.json"
    stable.write_text(json.dumps({"segments": lines}), encoding="utf-8")
    rows = json.loads(write_joint_rows(stable, backend="moss-diarization-aligner", model="m").read_text(
        encoding="utf-8"))["rows"]
    extras = [row["speaker"] for row in rows]
    assert "voice" not in extras[0] and "voice" not in extras[2]
    # S02 is first heard after the marked line, and still its track is the one the line names
    assert extras[1]["voice"] == {"tier": "low", "alternative": 1}
    assert extras[3]["voice"] == {"tier": "low"}, "a label no line has: the mark without its alternative"



class _Speech:
    @staticmethod
    def pcm():
        return np.zeros(16000, dtype=np.int16)


class _Prints:
    def __init__(self, embed):
        self.asked, self._embed = 0, embed

    def embed(self):
        self.asked += 1
        return self._embed


def test_label_rows_marks_nothing_for_one_label_or_without_the_model_and_warns_when_scoring_fails(monkeypatch):
    from finesub import reporting
    from finesub.speech.joint import moss_local, relink

    from .support.fakes import WarningCodeRecorder

    said: list[str] = []
    monkeypatch.setattr(reporting, "current_reporter", lambda: WarningCodeRecorder(said))
    lines = lines_of(2)
    two = [{"row": 0, "speaker": "0", "part": 0}, {"row": 1, "speaker": "1", "part": 0}]
    prints = _Prints(None)
    monkeypatch.setattr(relink, "VOICEPRINTS_CUDA", prints)
    assert moss_local._voice_marks(lines, [], [{**u, "speaker": "0"} for u in two], _Speech()) == {}
    assert prints.asked == 0, "one person: the voiceprint model is not even asked for"
    assert moss_local._voice_marks(lines, [], two, _Speech()) == {} and prints.asked == 1 and said == []

    def broken(*args):
        raise ValueError("boom")

    monkeypatch.setattr(relink, "VOICEPRINTS_CUDA", _Prints(object()))
    monkeypatch.setattr(V, "marks", broken)
    assert moss_local._voice_marks(lines, [], two, _Speech()) == {}
    assert said == ["moss-diar-voice-marks"]
