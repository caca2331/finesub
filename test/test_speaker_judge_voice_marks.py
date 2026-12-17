"""A row's voiceprint confidence in the speaker judge's prompt (`extras["voice"]`, from `moss-diarization-aligner`'s
`moss_local.voice_marks`): the cell's brackets, the alternative on the stage, and the note. Only the low tier shows."""

from __future__ import annotations

from finesub.llm.stages.speaker_judge import prompt, windows

from .support.speaker_judge import segments_of, speaker


def voiced(tier, alternative=None):
    payload = speaker(0)
    payload["voice"] = {"tier": tier, **({"alternative": alternative} if alternative is not None else {})}
    return payload


def window_of(specs):
    rows = prompt.rows_of(segments_of(specs))
    return rows, windows.JudgeWindow("0001", "0001", 0, len(rows))


def prompts(specs, *, marks=True):
    rows, window = window_of(specs)
    return prompt.judge_prompt(rows, window, title="t", summary="", cast=[], marks=marks,
                               profile=prompt.profiles(rows, window), shape=True)


def test_the_cell_shows_a_low_mark_and_its_alternative_and_no_other_tier():
    rows, _ = window_of([(voiced("low", 2), 2, "a"), (voiced("low"), 2, "b"), (voiced("mid", 2), 2, "c"),
                         (voiced("high", 2), 2, "d"), (speaker(0), 2, "e")])
    assert [prompt.cell(row, marks=True) for row in rows] == [
        "s0（声纹置信度低，像 s2）", "s0（声纹置信度低）", "s0", "s0", "s0"]
    assert [prompt.cell(row, marks=False) for row in rows] == ["s0"] * 5


def test_a_low_rows_alternative_is_on_the_stage():
    rows, _ = window_of([(voiced("low", 2), 2, "a"), (voiced("mid", 3), 2, "b")])
    assert prompt.cell_tracks(rows[0], marks=True) == [0, 2]
    assert prompt.cell_tracks(rows[1], marks=True) == [0]
    assert prompt.cell_tracks(rows[0], marks=False) == [0]


def test_the_note_shows_only_where_a_shown_row_is_marked():
    marked, _, _ = prompts([(voiced("low", 1), 2, "a"), (speaker(1), 2, "b")])
    plain, _, _ = prompts([(speaker(0), 2, "a"), (speaker(1), 2, "b")])
    mid_only, _, _ = prompts([(voiced("mid", 1), 2, "a"), (speaker(1), 2, "b")])
    assert "- 声纹置信度低：这一行的声音更像另一条轨（「像 s5」就是更像 s5）。" in marked
    assert "「低」加上这点倾向就算改的明确理由" in marked
    assert "偏低" not in marked and "中：" not in marked and "$" not in marked
    assert "声纹" not in plain + mid_only
    assert "声学层对这一行没把握" not in marked, "the acoustic marks note is not borrowed"


def test_without_voice_marks_the_prompt_is_unchanged_by_them():
    specs = [(speaker(0), 2, "a"), (speaker(1, mark={"tier": "low", "alternative": 0}), 2, "b")]
    marked, user, _ = prompts(specs)
    assert "声学层对这一行没把握" in marked and "（低，备选 s0）" in user, "the acoustic marks still render"
    assert "声纹" not in marked + user
    hidden, hidden_user, _ = prompts([(voiced("low", 1), 2, "a"), (speaker(1), 2, "b")], marks=False)
    assert "声纹" not in hidden + hidden_user


def test_a_row_marked_low_is_no_voice_sample_of_its_track():
    rows, window = window_of([(voiced("low", 1), 2, "a"), (speaker(1), 2, "b"), (speaker(0), 2, "c"),
                              (speaker(1), 2, "d")])
    samples = prompt.profiles(rows, window).samples
    assert samples[0] == [2] and samples[1] == [1, 3]
