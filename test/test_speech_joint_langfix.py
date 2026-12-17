"""Wrong-language stretches in windowed answers (`speech.joint.langfix`, `docs/joint-asr.md`「写错语言的段」)."""

from __future__ import annotations

import pytest

from finesub.speech.joint import langfix as L
from finesub.speech.joint.cache import CacheMiss

JA = "今日はいい天気ですね本当に"  # 13 letters, kana 7
ZH = "今天天气很好真的不错呢"  # 11 letters
EN = "what a lovely day today"


def seg(start, text, speaker="S0", length=6.0):
    return {"start": float(start), "end": float(start) + length, "text": text, "speaker": speaker}


STARTS = range(0, 600, 10)  # a sentence every 10 s, 6 s long


def truth(lang):
    """A backend that writes each sentence in its real language `lang(start)`: its segments for [lo, hi]."""
    def ask(lo, hi):
        asked.append((lo, hi))
        return [seg(s, lang(s)) for s in STARTS if lo <= s + 3 < hi]
    asked: list = []
    ask.asked = asked
    return ask


def window(lo, hi, lang):
    return (float(lo), float(hi), [seg(s, lang(s)) for s in STARTS if lo <= s + 3 < hi])


@pytest.fixture
def warnings(monkeypatch):
    said = []

    class Reporter:
        def warning(self, code, message, **kw):
            said.append((code, message))

    monkeypatch.setattr(L, "current_reporter", lambda: Reporter())
    return said


# --- classing ------------------------------------------------------------------------------------------------


def test_scripts_class_the_text_and_mixed_or_short_text_is_not_judged():
    assert L.written(JA) == "ja" and L.written(ZH) == "zh" and L.written(EN) == "latin"
    assert L.written("인사드립니다") == "ko"
    assert L.written("人々都来到这里") == "zh"  # 々 is a han letter, not another script
    assert L.written("abc") is None  # under 4 letters
    assert L.written("今天我们来讲 machine learning 的东西") is None  # mixed: no script at 80 %
    assert L.written("привет друзья мои 你好") is None  # a tenth in another script
    assert L.written(JA, L.LEAST) is None and L.written(JA + JA, L.LEAST) == "ja"


def test_a_vote_needs_some_letters_and_a_clear_majority():
    assert L.voted([seg(0, JA)]) == "ja"
    assert L.voted([seg(0, "今日は")]) is None  # one short sentence
    assert L.voted([seg(0, JA), seg(10, ZH)]) is None  # about even
    assert L.voted([seg(0, JA), seg(10, JA), seg(20, JA), seg(40, ZH)]) is None  # 39 of 50: under 80 %
    assert L.voted([seg(0, JA)] * 5 + [seg(40, "你好")]) == "ja"


def test_windows_disagree_sentence_by_sentence_where_the_same_talk_is_classed_apart():
    left = [seg(200, ZH), seg(210, ZH), seg(220, JA), seg(230, JA), seg(240, JA)]
    right = [seg(200, ZH), seg(210, ZH), seg(220, ZH), seg(230, ZH), seg(240, ZH)]
    assert L.conflict(left, right, 200.0, 250.0) == ("ja", "zh", 220.0, 246.0)  # the agreed Chinese is not asked
    assert L.conflict(left[:3], right[:3], 200.0, 250.0) is None  # one sentence each: under LEAST letters
    assert L.conflict(left, left, 200.0, 250.0) is None
    grazing = [seg(220, ZH), seg(225.7, JA), seg(231.7, JA), seg(237.7, JA)]  # 0.3 s into the right's first
    right = [seg(220, ZH), seg(226, ZH), seg(232, ZH), seg(238, ZH)]
    assert L.conflict(grazing, right, 220.0, 250.0) == ("ja", "zh", 225.7, 244.0)  # the graze is not the same talk
    # a wrong stretch ending inside the overlap: the right window's overlap is mostly Japanese, still found
    left = [seg(s, JA) for s in range(210, 290, 10)]
    right = [seg(s, ZH if s < 240 else JA) for s in range(210, 290, 10)]
    assert L.written(L._text(right), L.LEAST) == "ja" and L.conflict(left, right, 210.0, 290.0) == (
        "ja", "zh", 210.0, 236.0)


def test_groups_cut_only_where_nobody_talks_and_walk_either_way():
    segs = [seg(0, JA), seg(10, JA), seg(20, JA, length=15.0), seg(30, JA, "S1"), seg(40, JA), seg(50, JA)]
    parts = L.clusters(segs)
    assert [len(p) for p in parts] == [1, 1, 2, 1, 1]  # 20-35 and 30-36 overlap: kept together
    forward = L.groups(parts, True)
    assert [[s["start"] for s in g] for g in forward] == [[0.0, 10.0], [20.0, 30.0, 40.0], [50.0]]
    backward = L.groups(parts, False)
    assert [[s["start"] for s in g] for g in backward] == [[50.0, 40.0], [20.0, 30.0, 10.0], [0.0]]
    assert L.groups([[seg(0, JA, length=45.0)], [seg(50, JA)]], True) == [[seg(0, JA, length=45.0)], [seg(50, JA)]]


def test_a_groups_audio_reaches_into_the_gaps_beside_it_a_second_at_most_inside_the_window():
    segs = [seg(0, JA), seg(10, JA), seg(16.5, JA)]
    assert L.edges([segs[1]], segs, 0.0, 100.0) == (9.0, 16.25)  # 4 s gap before: 1 s; 0.5 s gap after: its middle
    assert L.edges([segs[0]], segs, 0.5, 100.0) == (0.5, 7.0)


# --- fixing --------------------------------------------------------------------------------------------------


def real(s):  # a Japanese programme with a real Chinese clip at 200-240 s
    return ZH if 200 <= s < 240 else JA


def test_a_window_that_goes_on_in_the_clips_language_is_found_voted_and_walked_from_where_it_disagrees(warnings):
    inertia = lambda s: ZH if s < 330 else JA  # noqa: E731 -- the right window keeps writing Chinese until 330 s
    pieces = [window(0, 290, real), window(210, 500, inertia), window(420, 600, real)]
    ask = truth(real)
    log = L.fix(pieces, ask)
    entry = log[0]["language"]
    assert entry["written"] == ["ja", "zh"] and entry["wrong"] == 1 and entry["asked"] == "ja"
    assert entry["vote"] == [240.0, 286.0]  # the real Chinese both windows agree on is not asked
    assert ask.asked[0] == (240.0, 286.0)
    assert entry["replaced"] == [[239.0, 267.0], [269.0, 297.0], [299.0, 327.0]]
    assert entry["stopped"] == "original not in zh" and len(ask.asked) == 4  # 330 s on was right: no call
    fixed = pieces[1][2]
    assert [s["text"] for s in fixed] == [real(s) for s in STARTS if 210 <= s + 3 < 500]  # the clip kept
    assert {s["speaker"] for s in fixed if 240 <= s["start"] < 330} == {"c1:S0", "c2:S0", "c3:S0"}
    assert len(log) == 1 and not warnings


def test_audio_really_in_two_languages_is_left_alone_and_costs_nothing():
    pieces = [window(0, 290, real), window(210, 500, real)]
    ask = truth(real)
    assert L.fix(pieces, ask) == [] and ask.asked == []


def test_the_walk_stops_where_the_re_ask_agrees_with_the_original():
    clip = lambda s: ZH if 200 <= s < 260 else JA  # noqa: E731 -- a real Chinese clip at 200-260 s
    pieces = [window(0, 290, lambda s: ZH if s >= 200 else JA), window(210, 500, clip)]  # the left one goes on
    entry = L.fix(pieces, truth(clip))[0]["language"]
    assert entry["wrong"] == 0 and entry["stopped"] == "re-ask agrees with the original"
    assert entry["replaced"] == [[259.0, 287.0]]  # the walk went back to the real clip and left it
    assert [s["text"] for s in pieces[0][2]] == [clip(s) for s in STARTS if s + 3 < 290]


def test_a_group_where_the_language_really_changes_is_replaced_and_ends_the_walk():
    wrong = lambda s: ZH  # noqa: E731
    pieces = [window(0, 290, wrong), window(210, 500, real)]
    entry = L.fix(pieces, truth(real))[0]["language"]
    assert entry["stopped"] == "language changes inside" and entry["replaced"][-1][0] < 240 < entry["replaced"][-1][1]


def test_a_third_language_inside_the_wrong_window_counts_and_a_group_half_wrong_is_asked():
    lang = lambda s: EN if 330 <= s < 360 else JA  # noqa: E731 -- English at 330-360 s, Japanese around it
    pieces = [window(0, 290, lang), window(210, 500, lambda s: ZH if s < 400 else JA)]
    entry = L.fix(pieces, truth(lang))[0]["language"]
    assert entry["wrong"] == 1 and entry["stopped"] == "original not in zh"
    assert [s["text"] for s in pieces[1][2]] == [lang(s) for s in STARTS if 210 <= s + 3 < 500]  # 390 s fixed too


def test_a_left_window_fixed_has_the_pair_to_its_left_compared_again():
    pieces = [window(0, 290, lambda s: ZH if s >= 100 else JA), window(210, 500, lambda s: ZH),
              window(420, 600, lambda s: JA)]
    log = L.fix(pieces, truth(lambda s: JA))
    assert [e["language"]["wrong"] for e in log] == [1, 0]
    assert all(s["text"] == JA for _, _, segs in pieces for s in segs)


def test_an_undecided_vote_asks_the_fallback_and_without_one_changes_nothing_and_warns(warnings):
    inertia = lambda s: ZH if s < 330 else JA  # noqa: E731
    mixed = lambda lo, hi: [seg(lo, JA), seg(lo + 10, ZH)]  # noqa: E731 -- half and half
    pieces = [window(0, 290, real), window(210, 500, inertia)]
    before = [list(p[2]) for p in pieces]
    entry = L.fix(pieces, mixed)[0]["language"]
    assert entry["gave_up"] == "undecided" and [p[2] for p in pieces] == before
    assert warnings and warnings[0][0] == "language-unsure"
    fallback = truth(real)
    entry = L.fix(pieces, mixed, fallback)[0]["language"]
    assert entry["wrong"] == 1 and entry["fallback"][0] == [240.0, 286.0] and "gave_up" not in entry


def test_a_failed_group_call_tries_the_fallback_once_then_keeps_the_original():
    inertia = lambda s: ZH if s < 330 else JA  # noqa: E731
    good = truth(real)

    def flaky(lo, hi):
        if len(good.asked) >= 2:
            raise RuntimeError("HTTP 500")
        return good(lo, hi)

    pieces = [window(0, 290, real), window(210, 500, inertia)]
    entry = L.fix(pieces, flaky)[0]["language"]
    assert len(entry["replaced"]) == 1 and entry["stopped"] == "call failed" and "HTTP 500" in entry["gave_up"]
    pieces = [window(0, 290, real), window(210, 500, inertia)]
    good.asked.clear()
    entry = L.fix(pieces, flaky, truth(real))[0]["language"]
    assert len(entry["replaced"]) == 3 and "gave_up" not in entry and len(entry["fallback"]) == 2


def test_a_re_ask_not_cached_with_calls_off_stops_that_pair_without_the_fallback(warnings):
    def miss(lo, hi):
        raise CacheMiss("l-1-2")

    pieces = [window(0, 290, real), window(210, 500, lambda s: ZH if s < 330 else JA)]
    entry = L.fix(pieces, miss, lambda lo, hi: pytest.fail("fallback asked"))[0]["language"]
    assert entry["stopped"] == "not cached (calls off)" and not warnings


def test_two_groups_with_nothing_to_judge_stop_the_walk():
    inertia = lambda s: ZH if s < 400 else JA  # noqa: E731
    music = truth(lambda s: "♪" if s >= 270 else real(s))
    pieces = [window(0, 290, real), window(210, 500, inertia)]
    entry = L.fix(pieces, music)[0]["language"]
    assert entry["stopped"] == "nothing to judge" and len(entry["replaced"]) == 1


def test_real_talk_right_against_the_wrong_stretch_does_not_stop_the_walk_at_its_first_group():
    starts = [round(i * 6.0 + 0.004, 3) for i in range(100)]  # back to back, no pause, times to the millisecond
    clip = lambda s: ZH if 200 <= s < 240 else JA  # noqa: E731

    def window_(lo, hi, lang, shift=0.0):
        return (lo, hi, [seg(s + shift, lang(s)) for s in starts if lo <= s + 3 < hi])

    def ask(lo, hi):
        return [seg(s, clip(s)) for s in starts if lo <= s + 3 < hi]

    # the left window's times run 0.3 s early: its first Japanese sentence grazes the right's last real Chinese one
    pieces = [window_(0.0, 290.0, clip, -0.3), window_(210.0, 500.0, lambda s: ZH if s < 330 else JA)]
    entry = L.fix(pieces, ask)[0]["language"]
    assert entry["wrong"] == 1 and entry["stopped"] == "original not in zh"
    assert [s["text"] for s in pieces[1][2]] == [clip(s) for s in starts if 210 <= s + 3 < 500]


def test_a_wrong_stretch_that_ends_inside_the_overlap_is_found_and_fixed():
    pieces = [window(0, 290, lambda s: JA), window(210, 500, lambda s: ZH if s < 250 else JA)]
    entry = L.fix(pieces, truth(lambda s: JA))[0]["language"]
    assert entry["wrong"] == 1 and entry["replaced"]
    assert all(s["text"] == JA for _, _, segs in pieces for s in segs)
