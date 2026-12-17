"""The speaker judge reads the task's side tracks and names each row's category (`docs/llm_harness_behavior/side-tracks.md`
「裁判读旁轨」); the correction then writes `media` only on the lines it marked."""

from __future__ import annotations

import dataclasses
import json
import re

from finesub.llm.side_tracks import tracks as side_tracks
from finesub.llm.chunking import Seam, SubtitleSegment, render_window_segments_as_csv
from finesub.llm.client import LLMCallResult
from finesub.llm.output_protocol import KIND_MEDIA, KIND_SUB, validate_correction_window_output
from finesub.llm.prompt_compose import load_prompt_template
from finesub.llm.prompt_tables import prompt_phrases
from finesub.llm.prompt_variants import resolve_variant
from finesub.llm.stages.speaker_judge import answers, prompt
from finesub.speech.diarization import judgments as jd
from finesub.speech.diarization import product as pr

from .test_llm_side_tracks import _labelled_prompt, _labelled_window, _reply, _track, _tracks
from .test_speaker_judge_stage import FakeClient, run, segments_of, speaker

WORDS = prompt_phrases("speaker_judge_side")


# --- the judge's prompt and reply -------------------------------------------------------------------------------


def test_every_category_the_prompt_names_is_one_the_reader_reads():
    section = load_prompt_template(prompt.SIDE_TEMPLATE)
    for cat, written in WORDS["cats"].items():
        assert f'`"{written}"`' in section and answers.cat_of(written) == cat
    assert set(WORDS["cats"]) == set(jd.CATS)


def test_a_category_is_read_through_its_spellings_and_a_missing_one_reads_as_unclear():
    for written, cat in (("次要·媒体", jd.CAT_MEDIA), ("次要・媒体", jd.CAT_MEDIA), ("次要媒体", jd.CAT_MEDIA),
                         ("媒体", jd.CAT_MEDIA), (" 主要 ", jd.CAT_MAIN), ("次要-现场", jd.CAT_ONSITE)):
        assert answers.cat_of(written) == cat, written
    assert answers.cat_of("次要") is None and answers.cat_of(3) is None
    reply = "<judge>\n" + "\n".join(json.dumps(row, ensure_ascii=False) for row in (
        {"id": "q1", "track": "keep", "cat": "主要", "why": "w"},
        {"id": "q2", "track": "keep", "cat": "旁白", "why": "w"},
        {"id": "q3", "track": "keep", "why": "w"})) + "\n</judge>"
    read = answers.parse_cats(reply, ["q1", "q2", "q3"])
    assert read.cats == {"1": jd.CAT_MAIN, "2": jd.CAT_UNCLEAR, "3": jd.CAT_UNCLEAR} and read.unread == ["2", "3"]


def window_rows():
    rows = prompt.rows_of(segments_of([(speaker(1), 2, f"line {i}") for i in range(1, 7)]))
    return rows, prompt.JudgeWindow("0001", "0001", 1, 5)


def test_the_judge_prompt_gains_the_section_the_field_and_the_block_only_with_the_tracks():
    rows, window = window_rows()
    common = dict(title="t", summary="", cast=[], marks=False, profile=prompt.profiles(rows, window))
    tracks = _tracks(_track(items=[(5.0, 6.0, "ここはどこ"), (500.0, 501.0, "遠い")]))
    plain_system, plain_user, ids = prompt.judge_prompt(rows, window, **common)
    assert "cat" not in plain_system and "<side_tracks>" not in plain_user
    system, user, side_ids = prompt.judge_prompt(rows, window, side=tracks, **common)
    assert side_ids == ids and "## 旁轨与类别" in system and WORDS["cat_field"] in system
    assert "说明写着是译文的轨，换成这一行用原声的语言" in system, "a translation track's media lines are its originals"
    assert WORDS["heard"] not in system and WORDS["heard_fields"] not in system and WORDS["unheard"] in system
    block = re.search(r"<side_tracks>\n(.*?)\n</side_tracks>", user, re.S).group(1)
    assert "5.0|6.0||ここはどこ" in block and "遠い" not in block, "on the task's seconds, as the rows are shown"
    assert user.endswith(f"两个块{WORDS['cat_reminder']}。\n") or WORDS["cat_reminder"] in user
    layout = prompt.audio_layout(rows, window, prompt.profiles(rows, window).samples)
    heard, heard_user, _ = prompt.judge_prompt(rows, window, side=tracks, audio=layout, shape=True, **common)
    assert WORDS["heard"] in heard and WORDS["heard_fields"] in heard and WORDS["unheard"] not in heard
    shown = 5.0 - layout.origin + layout.offset
    assert f"{shown:.1f}|" in heard_user.split("<side_tracks>", 1)[1], "on the audio file's seconds, as the rows are"
    assert WORDS["heard_partial"] not in heard


def test_a_partial_track_is_judged_as_a_heard_one_whose_faint_residue_vetoes_nothing():
    rows, window = window_rows()
    common = dict(title="t", summary="", cast=[], marks=False, profile=prompt.profiles(rows, window))
    tracks = _tracks(_track(audio="partial", items=[(5.0, 6.0, "ここはどこ")]))
    assert tracks.media_heard
    layout = prompt.audio_layout(rows, window, prompt.profiles(rows, window).samples)
    heard, heard_user, _ = prompt.judge_prompt(rows, window, side=tracks, audio=layout, shape=True, **common)
    assert WORDS["heard"] + WORDS["heard_partial"] in heard
    assert side_tracks.render_window_tracks(tracks, 0.0, 10.0).splitlines()[0].endswith(
        "（日语；录音里这部作品的声音大多已去掉，可能还有残留）。来源与可信度：电影的官方字幕")
    text, _user, _ids = prompt.judge_prompt(rows, window, side=tracks, **common)
    assert WORDS["heard_partial"] not in text, "without the sound there is nothing to veto with"


def test_a_cloud_judge_shown_the_person_table_reads_the_tracks_too():
    rows, window = window_rows()
    common = dict(title="t", summary="", cast=[], marks=False, profile=prompt.profiles(rows, window), people="人物表")
    tracks = _tracks(_track(items=[(5.0, 6.0, "ここはどこ")]))
    plain_system, plain_user, _ = prompt.judge_prompt(rows, window, **common)
    assert "旁轨与类别" not in plain_system and "<side_tracks>" not in plain_user
    for prepared in (False, True):
        system, user, _ = prompt.judge_prompt(rows, window, side=tracks, prepared=prepared, **common)
        assert "## 旁轨与类别" in system and WORDS["cat_field"] in system
        assert "<side_tracks>" in user and user.rstrip().endswith(f"{WORDS['cat_reminder']}。")


# --- the run: categories in the sidecar, the media check on the judge's window --------------------------------


def programme_task(tmp_path, count=30):
    """s12 interprets a Chinese programme in Japanese; s7 is the programme, its lines verbatim on the track."""
    specs, items = [], []
    for i in range(1, count + 1):
        if i % 2:
            specs.append((speaker(7), 2, f"主持人说的第{i}句话很长"))
            items.append((2.0 * i, 2.0 * i + 2, f"主持人说的第{i}句话很长"))
        else:
            specs.append((speaker(12), 2, f"司会が{i}番目の話をしています"))
    stable = tmp_path / "clip-stable.json"
    stable.write_text(json.dumps({"segments": segments_of(specs)}, ensure_ascii=False), encoding="utf-8")
    tracks = side_tracks.parse({"schema_version": 2, "tracks": [
        {**_track(items=items), "language": "zh"}]})
    return stable, tracks


class CatClient(FakeClient):
    """Keeps every row's track and names its category: `media` for the rows `media(ids)` returns, per call."""

    def __init__(self, *media_rows):
        super().__init__()
        self.media_rows, self.kwargs, self.users = list(media_rows), [], []

    def complete(self, role, messages, **kwargs):
        self.kwargs.append(kwargs)
        self.users.append(messages[1]["content"])
        ids = re.findall(r"▶ (q\d+) ", messages[1]["content"])
        media = self.media_rows.pop(0)(ids)
        content = "<judge>\n" + "\n".join(json.dumps(
            {"id": i, "track": "keep", "cat": "次要·媒体" if i in media else "主要", "why": "w"}, ensure_ascii=False)
            for i in ids) + "\n</judge>"
        return LLMCallResult(content=content, role=role, model="fake", fallback_used=False, raw_response={})


def odd(ids):
    return {i for i in ids if int(i[1:]) % 2}


def test_the_sidecar_keeps_each_row_s_category_and_the_product_marks_the_media_lines(tmp_path):
    stable, tracks = programme_task(tmp_path)
    client = CatClient(odd)
    report = run(stable, client, tmp_path, cut=((1, 30),), side_tracks=tracks, source_language="ja")
    assert report.failed == 0 and len(client.kwargs) == 1 and "<side_tracks>" in client.users[0]
    [window] = json.loads(jd.sidecar_path(stable).read_text(encoding="utf-8"))["windows"]
    assert window["cats"]["1"] == jd.CAT_MEDIA and window["cats"]["2"] == jd.CAT_MAIN
    assert window["media_check"]["violations"] == [] and "retried" not in window["media_check"]
    layer = pr.read_product(stable)
    assert layer.media_lines() == {str(i) for i in range(1, 31, 2)}


def test_a_window_that_calls_the_streamer_media_is_asked_again_fresh_and_keeps_the_cleaner_answer(tmp_path, reported):
    stable, tracks = programme_task(tmp_path)
    client = CatClient(lambda ids: set(ids), odd)
    run(stable, client, tmp_path, cut=((1, 30),), side_tracks=tracks, source_language="ja")
    assert len(client.kwargs) == 2 and client.kwargs[1].get("fresh_session") is True
    [window] = json.loads(jd.sidecar_path(stable).read_text(encoding="utf-8"))["windows"]
    check = window["media_check"]
    assert check["retried"] and check["chosen"] == "retry" and check["streamer"] == "s12"
    assert len(check["original"]["violations"]) == 15 and check["violations"] == []
    assert window["cats"]["2"] == jd.CAT_MAIN and "side-tracks-media-suspect" not in reported.codes()
    assert window["redo"]["signals"] == ["media_suspect"] and window["redo"]["chosen"] == "retry"


def test_a_window_still_suspect_after_the_retry_warns(tmp_path, reported):
    stable, tracks = programme_task(tmp_path)
    run(stable, CatClient(lambda ids: set(ids), lambda ids: set(ids)), tmp_path, cut=((1, 30),),
        side_tracks=tracks, source_language="ja")
    assert reported.codes() == ["side-tracks-media-suspect"] and "重问后仍是这样" in reported.joined()


def test_a_unit_judged_without_the_tracks_is_owed_once_they_are_read(tmp_path):
    stable, tracks = programme_task(tmp_path)
    run(stable, CatClient(odd), tmp_path, cut=((1, 30),), side_tracks=None)
    [window] = json.loads(jd.sidecar_path(stable).read_text(encoding="utf-8"))["windows"]
    assert "cats" not in window
    client = CatClient(odd)
    report = run(stable, client, tmp_path, cut=((1, 30),), side_tracks=tracks, source_language="ja")
    assert len(client.kwargs) == 1 and report.reused == 0, "a verdict without categories would stand with no media line in it"
    again = CatClient()
    assert run(stable, again, tmp_path, cut=((1, 30),), side_tracks=tracks).reused == 1 and not again.kwargs


def test_a_unit_judged_on_other_tracks_is_judged_again(tmp_path):
    """An offset put right (or another file) changes what the media lines are: the verdict on the old tracks is owed."""
    stable, tracks = programme_task(tmp_path)
    run(stable, CatClient(odd), tmp_path, cut=((1, 30),), side_tracks=tracks, source_language="ja")
    [track] = tracks.tracks
    moved = side_tracks.SideTracks((dataclasses.replace(track, items=tuple(dataclasses.replace(i, start=i.start + 1, end=i.end + 1)
                                                               for i in track.items)),))
    client = CatClient(odd)
    report = run(stable, client, tmp_path, cut=((1, 30),), side_tracks=moved, source_language="ja")
    assert len(client.kwargs) == 1 and report.reused == 0
    [window] = json.loads(jd.sidecar_path(stable).read_text(encoding="utf-8"))["windows"]
    assert window["side_tracks"] == side_tracks.digest(moved) != side_tracks.digest(tracks)


def test_the_fuse_counts_only_the_retries_made_on_these_very_tracks(tmp_path, reported):
    """A unit judged on other tracks is judged again: its old retry must not close the fuse before it is."""
    from finesub.llm.stages.speaker_judge import run as judge_run

    stable, tracks = programme_task(tmp_path)
    run(stable, CatClient(lambda ids: set(ids), lambda ids: set(ids)), tmp_path, cut=((1, 30),), side_tracks=tracks,
        source_language="ja")
    entries = json.loads(jd.sidecar_path(stable).read_text(encoding="utf-8"))["windows"]
    segments = judge_run.read_rows(stable)
    rows, ids = judge_run.rows_of(segments), jd.segment_ids(segments)
    [track] = tracks.tracks
    moved = side_tracks.SideTracks((dataclasses.replace(track, items=tuple(
        dataclasses.replace(i, start=i.start + 1, end=i.end + 1) for i in track.items)),))
    assert judge_run._side(tracks, rows, entries, ids, "ja").fuse.failed == 1
    assert judge_run._side(moved, rows, entries, ids, "ja").fuse.failed == 0


def test_a_second_half_and_an_inserted_line_carry_their_own_category():
    rows = [{"id": "1", "start": 0.0, "end": 2.0, "text": "a b",
             "words": [{"word": "a", "start": 0.0, "end": 1.0}, {"word": " b", "start": 1.0, "end": 2.0}],
             "speaker": speaker(1)},
            {"id": "2", "start": 5.0, "end": 6.0, "text": "c", "speaker": speaker(1)}]
    judgments = jd.Judgments(moved={}, halves={"1": (1, 2)}, cats={"1": jd.CAT_MAIN, "2": jd.CAT_MAIN},
                             half_cats={"1": jd.CAT_MEDIA},
                             inserts=(jd.Inserted("2", "d", 2, (6.0, 7.0), (6.0, 7.0), jd.CAT_MEDIA),))
    layer = pr.product(rows, judgments)
    assert [line.id for line in layer.lines] == ["1", "1b", "2", "2i"]
    assert layer.media_lines() == {"1b", "2i"}


# --- the correction ------------------------------------------------------------------------------------------


def marked_window(*, media=(False, True)):
    window = _labelled_window(_tracks())
    return dataclasses.replace(window, segments=[dataclasses.replace(segment, media=flag)
                                                 for segment, flag in zip(window.segments, media)])


def test_the_window_shows_the_media_cell_and_the_prompt_follows_it():
    window = marked_window()
    assert render_window_segments_as_csv(window).splitlines()[1].endswith("|换人|是|ここはどこ")
    system, user = _labelled_prompt(_tracks())
    words = prompt_phrases("side_tracks")
    assert "local_id|start|duration|gap|turn|媒体|text" in user and words["media_item"] in system
    assert load_prompt_template("fragment_side_tracks_present_v1.md").strip() in system
    assert words["media_type_reminder"] in user and words["media_type_clause"] in system


def test_a_media_row_stands_only_on_lines_the_judge_marked():
    variant = resolve_variant("capableC")
    reply = _reply("media|1|えっと|嗯|high|", "media|2|ここはどこ|这是哪里|high|")
    result = validate_correction_window_output(reply, marked_window(), variant=variant)
    assert result.ok and [row.kind for row in result.segments] == [KIND_SUB, KIND_MEDIA]
    assert any("not every source is marked" in warning for warning in result.warnings)
    merged = validate_correction_window_output(_reply("media|1,2|えっと ここはどこ|嗯 这是哪里|high|"),
                                               marked_window(), variant=variant)
    assert [row.kind for row in merged.segments] == [KIND_SUB], "one unmarked source is enough"


def test_pass_1_never_joins_a_marked_line_with_an_unmarked_one():
    from finesub.llm.stages.three_pass import _different

    lines = [SubtitleSegment("1", 0.0, 1.0, "a", seam=Seam.NONE, media=True),
             SubtitleSegment("2", 1.0, 2.0, "b", seam=Seam.NONE),
             SubtitleSegment("3", 2.0, 3.0, "c", seam=Seam.NONE)]
    layer = pr.product([{"id": s.id, "start": s.start, "end": s.end, "text": s.text, "speaker": speaker(1)}
                        for s in lines], None)
    different = _different(layer, lines, media=True)
    assert different("1", "2") and not different("2", "3")
    assert not _different(layer, lines)("1", "2"), "K: the marks are not read"
