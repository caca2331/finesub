"""The media check (`finesub.llm.side_tracks.media_check`): `media` lines that break the rule's own premise, and the fuse on the
retries for it. The speaker judge's retry is in `test_llm_side_track_judge.py`."""

from __future__ import annotations

from finesub.llm.side_tracks.media_check import (
    FUSE_WINDOWS,
    TRIGGER_LINES,
    Fuse,
    Line,
    check_window,
    media_retry_failed,
    script_test,
    similar,
    task_view,
)
from finesub.llm.side_tracks.tracks import SideItem, SideTrack, SideTracks


def tracks(items, *, language="zh", audio="present"):
    return SideTracks((SideTrack("t", "media", "user", "节目字幕", language, audio,
                                 tuple(SideItem(start, end, text) for start, end, text in items)),))


def line(n, start, text, voices="s1", length=2.0):
    return Line(str(n), start, start + length, text, tuple(voices.split("+")))


def test_similar_reads_through_script_forms_punctuation_and_containment():
    assert similar("這個遊戲。", "这个游戏") == 1.0
    assert similar("流萤、藿藿都会加强", "流萤藿藿都会迎来加强") >= 0.6
    assert similar("都会迎来加强", "流萤、藿藿、希儿与瓦尔特都会迎来加强") >= 0.75, "contained, 4 characters or more"
    assert similar("加强", "流萤都会迎来加强") < 0.6, "too short to count as contained"
    assert similar("", "x") == 0.0


def test_the_track_language_is_told_by_script_only():
    zh_in_ja = script_test("ja", ["zh"])
    assert zh_in_ja("这个游戏很好玩") and not zh_in_ja("このゲーム面白い")
    assert zh_in_ja("本当"), "kanji alone reads as Chinese: it only spares the line"
    assert zh_in_ja("这个game很好玩"), "an English word does not move it"
    ja_in_zh = script_test("zh-Hans", ["ja-JP"])
    assert ja_in_zh("このゲーム") and not ja_in_zh("这个游戏")
    assert script_test("en", ["fr"]) is None, "two Latin-script languages are not told apart"
    assert script_test("ja", ["ja"]) is None and script_test(None, ["zh"]) is None


def streamer_task():
    """s12 interprets a Chinese programme in Japanese; s7 is the programme's host, its lines verbatim on the track.
    A third of s12's lines are led by s7 (the host louder), as on the real material."""
    items, segments = [], []
    for n in range(30):
        start = n * 10.0
        items.append((start, start + 3, f"主持人说的第{n}句话很长"))
        segments.append(line(2 * n + 1, start, f"主持人说的第{n}句话很长", voices="s7"))
        voices = "s7+s12" if n % 3 == 0 else "s12"  # the host's voice under some of the streamer's lines
        segments.append(line(2 * n + 2, start + 4, f"司会が{n}番目の話をしています", voices=voices, length=4.0))
    return segments, tracks(items)


def test_the_streamer_is_the_task_s_longest_voice_over_lines_that_are_neither_like_the_track_nor_in_its_language():
    segments, side = streamer_task()
    view = task_view(segments, side, "ja")
    assert view is not None and view.streamer == "s12", "by speaking time over all the voices a line holds, not by who leads it"
    assert task_view(segments, tracks([], audio="absent"), "ja") is None, "no track whose sound is heard"
    assert task_view([], side, "ja") is None


def test_a_window_triggers_on_enough_streamer_lines_called_media():
    segments, side = streamer_task()
    view = task_view(segments, side, "ja")
    core = [s.id for s in segments]
    programme = [s.id for s in segments if s.voices == ("s7",)]
    streamer = [s.id for s in segments if s.voices != ("s7",)]
    clean = check_window(view, core, programme)
    assert clean.violations == () and not clean.triggered
    flipped = check_window(view, core, programme + streamer[:TRIGGER_LINES])
    assert len(flipped.violations) == TRIGGER_LINES and flipped.triggered
    few = check_window(view, core, programme + streamer[:TRIGGER_LINES - 1])
    assert not few.triggered
    outside = check_window(view, core[:20], programme + streamer)
    assert len(outside.violations) == 10 and outside.media_lines == 20, "only the window's own lines count"


def test_the_share_gate_and_what_spares_a_line():
    segments, side = streamer_task()
    view = task_view(segments, side, "ja")
    many = [line(100 + n, 400 + n * 3, f"主持人第{n}句", voices="s7") for n in range(40)]
    view = task_view(segments + many, side, "ja")
    streamer = [s.id for s in segments if s.voices != ("s7",)][:TRIGGER_LINES]
    check = check_window(view, [s.id for s in segments + many], streamer + [s.id for s in many])
    assert len(check.violations) == TRIGGER_LINES and not check.triggered, "under a quarter of the media lines"
    # a streamer line written in the track's language, or verbatim and on time, is no violation
    spoken = [line(1, 0.0, "主持人说的第0句话很长", voices="s12"), line(2, 10.0, "这一句是中文", voices="s12")]
    view = task_view(segments + spoken[1:], side, "ja")
    assert check_window(view, ["2"], ["2"]).violations == ()
    late = line(500, 2.5, "主持人说的第0句话很长", voices="s12")
    view = task_view(segments + [late], side, "ja")
    assert check_window(view, ["500"], ["500"]).violations == (), "Chinese text is the track's language"


def test_a_resumed_task_counts_the_retries_that_lowered_nothing():
    lowered = {"media_check": {"retried": True, "original": {"violations": ["1"] * 12},
                               "retry": {"violations": ["1"] * 3}}}
    same = {"media_check": {"retried": True, "original": {"violations": ["1"] * 12},
                            "retry": {"violations": ["1"] * 12}}}
    failed = {"media_check": {"retried": True, "original": {"violations": ["1"] * 12}, "retry_error": "x: y"}}
    stopped = {"media_check": {"retried": True, "original": {}, "retry_error": "stopped: the day's quota"}}
    assert [media_retry_failed(r) for r in (lowered, same, failed, stopped, {}, {"media_check": {}})] == [
        False, True, True, False, False, False]


def test_a_row_s_own_voices_are_its_acoustic_tracks_leader_first():
    from finesub.llm.side_tracks.media_check import own_voices
    from finesub.speech.diarization.labels import speaker_of

    assert own_voices(speaker_of({"speaker": {"track": 12, "tracks": [12, 7], "block": 0}})) == ("s12", "s7")
    assert own_voices(speaker_of({"speaker": {"track": 3, "block": 0}})) == ("s3",)


def test_the_fuse_closes_after_retries_that_lowered_nothing_and_says_so_once():
    fuse = Fuse(FUSE_WINDOWS - 1)
    assert fuse.open() and not fuse.note(lowered=True), "a retry that lowered the count is not counted"
    assert fuse.note(lowered=False) and not fuse.open()
    assert not fuse.note(lowered=False), "closed once"
