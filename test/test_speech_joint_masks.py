"""A word the service masked with stars is speech: it keeps its time, its line and its place in the text."""

from __future__ import annotations

import pytest

from finesub.speech.joint import aligner, masks, sbd
from finesub.speech.joint import lines as L
from finesub.speech.postprocessing import segmentation as seg


def units(*spelled, speaker="A"):
    return [{"start": s, "end": e, "text": t, "speaker": speaker} for t, s, e in spelled]


def test_a_masked_unit_with_time_is_a_word_and_one_without_is_a_mark():
    words = L.dp_words(units(("ピ", 0.0, 0.1), ("*", 0.1, 0.2), ("＊", 0.2, 0.3), ("か", 0.3, 0.4), ("*", 0.4, 0.4)), duration=9)
    assert [(w["word"], w["start"], w["end"]) for w in words] == [
        ("ピ", 0.0, 0.1), ("*", 0.1, 0.2), ("＊", 0.2, 0.3), ("か*", 0.3, 0.4)]
    assert not any(w["space_before"] for w in words)


def test_a_whole_masked_word_is_spaced_like_a_latin_one():
    words = L.dp_words(units(("the", 0.0, 0.1), ("****", 0.1, 0.4), ("is", 0.4, 0.5), ("****.", 0.9, 1.2), ("****", 1.3, 1.5)),
                       duration=9)
    assert [w["word"] for w in words] == ["the", "****", "is", "****.", "****"]
    assert [w["space_before"] for w in words] == [False, True, True, True, True]


@pytest.mark.parametrize("masked, real", [("**", "くそ"), ("ピ**", "ピエロ")])
def test_masked_lines_have_the_times_of_the_lines_the_words_would_make(masked, real):
    def lines(text):
        spelled, t = [], 0.0
        for part in ("まずいですわ。", text, "ー。", "そうですね。"):
            for ch in part:
                spelled.append((ch, t, t if ch == "。" else t + 0.1))
                t += 0.0 if ch == "。" else 0.1
            t += 0.9 if part.endswith("。") else 0.0
        got, _ = L.word_lines(units(*spelled), duration=60, params=seg.SplitParams(), language="ja")
        return got

    a, b = lines(masked), lines(real)
    assert [(x["start"], x["end"]) for x in a] == [(x["start"], x["end"]) for x in b]
    assert [x["text"].replace(masked, real) for x in a] == [x["text"] for x in b]


def test_text_without_word_times_gives_a_run_of_stars_its_own_unit():
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    assert L.units_of("まずい。**ー。") == ["ま", "ず", "い。", "**", "ー。"]
    assert L.units_of("ピ**が") == ["ピ", "**", "が"]
    text = "あのピ**が来た。**！"
    timed = [dict(u, start=float(k), end=k + 0.5) for k, u in enumerate(units(*((t, 0, 0) for t in L.units_of(text))))]
    got = [g["text"] for g in L.groups(timed, text, language="ja")]
    assert "".join(got) == text and any(g.startswith("ピ**") for g in got)  # not cut inside the word
    assert got[-1] == "**！"  # after a mark, a word of its own


def test_the_aligner_leaves_a_masked_word_the_time_between_its_neighbours():
    got = [{"start": 0.0, "end": 1.0, "text": "ピ"}, {"text": "**"}, {"text": "、"}, {"start": 1.4, "end": 2.0, "text": "が"}]
    aligner._fill(got)
    assert (got[1]["start"], got[1]["end"]) == (1.0, 1.4)
    assert got[2]["start"] == got[2]["end"] == 1.4


def test_the_boundary_model_reads_a_stand_in_not_a_hole():
    seen = {}

    class Model:
        def tokenize(self, text):
            seen["text"] = text
            return list(range(len(text))), [(k, k + 1) for k in range(len(text))]

        def probabilities(self, ids):
            return [0.0] * (len(ids) - 1) + [1.0]

    words = [{"word": w} for w in ("わ。", "*", "*")]
    sbd.sentence_ends(Model(), words)
    assert seen["text"] == "わ" + masks.STAND_IN * 2
    assert [w[seg.SENTENCE_END_BONUS_KEY] for w in words] == [0.0, 0.0, sbd.WEIGHT]


@pytest.mark.parametrize("text, mask", [("**", True), ("****.", True), ("f***", False), ("ピ**", False), ("。", False), ("", False)])
def test_a_mask_is_stars_and_marks_only(text, mask):
    assert masks.is_mask(text) is mask
