"""Side tracks (旁轨, `finesub.llm.side_tracks`): the file, the converter, what a window is shown and weighs,
the `media` row type, the display switch and the task's eligibility (plan: side-track, phase 1)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from finesub.llm.side_tracks import tracks as side_tracks
from finesub.llm.chunking import (
    SubtitleSegment,
    SubtitleWindow,
    plan_correction_windows,
    render_window_side_tracks,
    split_window_in_half,
)
from finesub.llm.correction_mode import PassChoice, record_choice, recorded_choice
from finesub.llm.output_protocol import (
    KIND_MEDIA,
    KIND_SUB,
    TranslatedCsvSegment,
    subtitle_rows,
    subtitle_rows_on_disk,
    validate_correction_output_text,
    validate_correction_window_output,
)
from finesub.llm.prompt_compose import load_prompt_template
from finesub.llm.prompt_constants import Thresholds
from finesub.llm.prompt_variants import resolve_variant
from finesub.llm.prompts import build_correction_csv_messages
from finesub.llm.side_tracks.tracks import SideTrackError, SideTracks
from finesub.llm.token_budget import CorrectionBudget


class Counter:
    source = "test"

    def count_text(self, text: str) -> int:
        return max(1, len(text or "") // 2)

    def count_texts(self, texts) -> int:
        return sum(self.count_text(text) for text in texts)

    def count_audio_seconds(self, seconds: float) -> int:
        return 0


def _track(audio: str = "present", items=((1.0, 2.0, "ここはどこ"),), **fields) -> dict:
    return {"id": "film", "kind": "media", "source": "user", "label": "主播在看的电影", "language": "ja",
            "audio": audio, "reliability": "电影的官方字幕", "items": [{"start": a, "end": b, "text": t} for a, b, t in items], **fields}


def _tracks(*tracks: dict) -> SideTracks:
    return side_tracks.parse({"schema_version": 2, "tracks": list(tracks) or [_track()]})


# --- the file -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    ({"audio": None}, "no default"),
    ({"audio": "removed"}, "'present', 'absent' or 'partial'"),
    ({"kind": "chat"}, "chat track has no audio"),
    ({"kind": "film"}, "kind 'film'"),
    ({"label": ""}, "label"),
    ({"reliability": None}, "reliability"),
    ({"reliability": " "}, "reliability"),
])
def test_a_track_must_say_what_it_is_and_whether_the_recording_carries_it(change, message):
    track = {**_track(), **change}
    with pytest.raises(SideTrackError, match=message):
        _tracks(track)


def test_the_file_is_versioned_its_ids_unique_and_its_items_sorted_with_empty_ones_dropped():
    with pytest.raises(SideTrackError, match="schema_version 1 is no longer read: add a 'reliability'"):
        side_tracks.parse({"schema_version": 1, "tracks": [_track()]})
    with pytest.raises(SideTrackError, match="schema_version must be 2"):
        side_tracks.parse({"schema_version": 3, "tracks": [_track()]})
    with pytest.raises(SideTrackError, match="repeat"):
        _tracks(_track(), _track())
    with pytest.raises(SideTrackError, match="ends before"):
        _tracks(_track(items=[(2.0, 1.0, "x")]))
    tracks = _tracks(_track(items=[(5.0, 6.0, "後"), (1.0, 2.0, "前"), (3.0, 4.0, " ")]))
    assert [item.text for item in tracks.tracks[0].items] == ["前", "後"]
    assert side_tracks.parse(side_tracks.to_payload(tracks)) == tracks


def test_installing_keeps_the_same_tracks_and_refuses_other_ones(tmp_path):
    stable = tmp_path / "ep-stable.json"
    given = tmp_path / "given.json"
    given.write_text(json.dumps({"schema_version": 2, "tracks": [_track()]}), encoding="utf-8")
    target = side_tracks.install(given, stable)
    assert target == tmp_path / "ep-side-tracks.json" == side_tracks.path_beside(stable)
    assert side_tracks.install(given, stable) == target
    given.write_text(json.dumps({"schema_version": 2, "tracks": [_track(audio="absent")]}), encoding="utf-8")
    with pytest.raises(SideTrackError, match="already holds other side tracks"):
        side_tracks.install(given, stable)


# --- the converter ------------------------------------------------------------------------------------------


def test_ass_drawing_mode_is_not_read_as_text(tmp_path):
    from finesub.llm.side_tracks.tracks import read_subtitles

    head = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    ass = tmp_path / "drawn.ass"
    ass.write_text(head
                   + "Dialogue: 0,0:00:01.00,0:00:02.00,Sign,,0,0,0,,{\\an7\\pos(10,10)\\p1}m 0 0 l 100 0 100 100 0 100\n"
                   + "Dialogue: 0,0:00:03.00,0:00:04.00,Sign,,0,0,0,,{\\p2}m 0 0 l 5 5{\\p0}看板{\\pbo3}文字\n"
                   + "Dialogue: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,{\\pos(1,2)}普通的一行\n",
                   encoding="utf-8")
    assert [(item.start, item.text) for item in read_subtitles(ass)] == [(3.0, "看板文字"), (5.0, "普通的一行")]


def test_add_reads_srt_vtt_and_ass_onto_the_task_timeline(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,500\nこんにちは\n\n2\n00:00:03,000 --> 00:00:04,000\n \n\n"
                   "3\n00:00:05,000 --> 00:00:06,000\nまた\n\n4\n00:00:07,000 --> 00:00:08,000\n", encoding="utf-8")
    vtt = tmp_path / "b.vtt"
    vtt.write_text("WEBVTT\n\n00:01.000 --> 00:02.000\n<i>やあ</i>\n", encoding="utf-8")
    ass = tmp_path / "c.ass"
    ass.write_text("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                   "Dialogue: 0,0:00:03.50,0:00:04.00,Default,男,0,0,0,,{\\b1}一行目\\N二行目, まだ\n",
                   encoding="utf-8")
    file = tmp_path / "ep-side-tracks.json"
    assert side_tracks.main(["add", str(file), str(srt), "--id", "a", "--label", "电影", "--language", "ja",
                             "--audio", "present", "--reliability", "官方字幕", "--offset", "10"]) == 0
    side_tracks.add_track(file, vtt, track_id="b", label="节目", language="ja", audio="absent", reliability="r")
    tracks = side_tracks.add_track(file, ass, track_id="c", label="动画", language="ja", audio="absent",
                                   reliability="字幕组")
    a, b, c = tracks.tracks
    assert (a.items[0].start, a.items[0].end, a.source) == (11.0, 12.5, "user")
    assert [item.text for item in a.items] == ["こんにちは", "また"], "a cue with no text carries nothing: dropped"
    assert (b.items[0].start, b.items[0].text) == (1.0, "やあ")
    assert (c.items[0].start, c.items[0].text, c.items[0].speaker) == (3.5, "一行目\n二行目, まだ", "男")
    with pytest.raises(SideTrackError, match="repeat"):
        side_tracks.add_track(file, srt, track_id="a", label="x", language="ja", audio="present", reliability="r")
    bare = tmp_path / "d.ass"
    bare.write_text("[Events]\nFormat: Layer, Style, Text\nDialogue: 0,Default,なに\n", encoding="utf-8")
    common = ["--id", "d", "--label", "x", "--language", "ja", "--audio", "absent", "--reliability", "r"]
    with pytest.raises(SystemExit):  # a media track says where it came from and how far it holds: no default
        side_tracks.main(["add", str(file), str(srt), "--id", "e", "--label", "x", "--language", "ja",
                          "--audio", "absent"])
    for given in (bare, tmp_path / "missing.srt"):  # a file that does not read is one line, not a traceback
        assert side_tracks.main(["add", str(file), str(given), *common]) == 2


# --- what a window is shown and weighs ----------------------------------------------------------------------


def _segments() -> list[SubtitleSegment]:
    return [SubtitleSegment("1", 10.0, 11.0, "えっと"), SubtitleSegment("2", 11.2, 12.0, "ここはどこ")]


def _window(tracks: SideTracks | None) -> SubtitleWindow:
    [window] = plan_correction_windows(_segments(), counter=Counter(), side_tracks=tracks)
    return dataclasses.replace(window, length_scale=1.0)


def test_a_window_shows_the_items_its_clip_overlaps_timed_from_the_clip():
    tracks = _tracks(_track(items=[(11.0, 12.0, "ここはどこ"), (500.0, 501.0, "遠い")]))
    window = _window(tracks)
    shown = render_window_side_tracks(window)
    assert "主播在看的电影" in shown and "ここはどこ" in shown and "遠い" not in shown
    assert f"{11.0 - window.clip_start:.1f}|" in shown
    empty = _window(_tracks(_track(items=[(500.0, 501.0, "遠い")])))
    assert render_window_side_tracks(empty).endswith(side_tracks.prompt_phrases("side_tracks")["no_items"])
    # an item that only touches the clip's start is outside it
    touching = _window(_tracks(_track(items=[(window.clip_start - 2.0, window.clip_start, "前の回")])))
    assert render_window_side_tracks(touching).endswith(side_tracks.prompt_phrases("side_tracks")["no_items"])


def test_side_tracks_weigh_in_full_on_the_input_never_on_the_output_and_a_third_on_the_guard():
    budget = CorrectionBudget(input_tokens=100, subtitle_input_tokens=40, estimated_output_tokens=50,
                              token_counter_source="t", side_track_tokens=10)
    assert budget.guard_tokens == 44 == side_tracks.guard_tokens(40, 10)
    bare, with_tracks = _window(None), _window(_tracks(_track(items=[(11.0, 12.0, "ここはどこ" * 20)])))
    assert with_tracks.budget.side_track_tokens > 0 and bare.budget.side_track_tokens == 0
    assert with_tracks.budget.estimated_output_tokens == bare.budget.estimated_output_tokens
    assert with_tracks.budget.input_tokens >= bare.budget.input_tokens + with_tracks.budget.side_track_tokens


def test_the_window_hash_changes_with_the_tracks_and_a_task_without_them_hashes_as_before():
    from finesub.llm.stages.correction.commit import _window_input_hash

    bare = _window(None)
    far = _window(_tracks(_track(items=[(500.0, 501.0, "遠い")])))
    near = _window(_tracks(_track(items=[(11.0, 12.0, "ここはどこ")])))
    heard = _window(_tracks(_track(audio="absent", items=[(11.0, 12.0, "ここはどこ")])))
    hashes = {_window_input_hash(window) for window in (bare, far, near, heard)}
    assert len(hashes) == 4, "an empty slice is still a window shown the rules; `audio` is in the header"
    assert _window_input_hash(dataclasses.replace(near, side_tracks=None)) == _window_input_hash(bare)


# --- the prompt -----------------------------------------------------------------------------------------------


def _prompt(tracks: SideTracks | None, **kwargs) -> tuple[str, str]:
    system, user = (message["content"] for message in build_correction_csv_messages(window=_window(tracks),
                                                                                    **kwargs))
    return str(system), str(user)


def test_the_prompt_carries_the_rules_and_the_block_only_with_side_tracks():
    system, user = _prompt(None)
    assert "<side_tracks>" not in user and "旁轨" not in system
    present_system, present_user = _labelled_prompt(_tracks())
    assert "<side_tracks>" in present_user and "ここはどこ" in present_user
    assert "`media`" in present_system
    unlabelled_system, unlabelled_user = _prompt(_tracks())
    assert "<side_tracks>" in unlabelled_user and "`media`" not in unlabelled_system, \
        "without speaker labels no line is the media's (such a task is refused when it starts)"
    absent_system, absent_user = _prompt(_tracks(_track(audio="absent")))
    assert "<side_tracks>" in absent_user
    assert "`media`" not in absent_system, "no line can be the media itself when its sound is not in the recording"
    from finesub.llm.prompt_compose import side_tracks_trust_rules

    trust = side_tracks_trust_rules()
    assert trust in present_system and trust in absent_system and "$" not in present_system
    assert "按旁轨是作品的原话还是译文分三种用法（说明写了是哪种的照说明" in present_system, \
        "a track's own description says whether it is the work's own words or a translation; language only by default"
    assert "轨是译文的，它不是原话，原话照听到的写" in present_system
    assert "（日语；录音里有这部作品的声音）。来源与可信度：电影的官方字幕" in present_user, "each track says how far it holds"
    both = _tracks(_track(), {**_track(audio="absent"), "id": "show"})
    both_system, _ = _prompt(both)
    assert present_system.split("旁轨", 1)[1] != both_system.split("旁轨", 1)[1]
    partial_clause = side_tracks.prompt_phrases("side_tracks")["partial_clause"]
    assert partial_clause not in present_system
    partial_system, _ = _labelled_prompt(_tracks(_track(audio="partial")))
    assert "`media`" in partial_system and partial_clause in partial_system, "the residue is written as heard sound is"


def _labelled_window(tracks: SideTracks | None) -> SubtitleWindow:
    """A window of a task with speaker labels; the judge marked the second line the media's own."""
    from finesub.llm.chunking import Seam

    labelled = [dataclasses.replace(_segments()[0], seam=Seam.NONE),
                dataclasses.replace(_segments()[1], seam=Seam.CHANGE, media=True)]
    [window] = plan_correction_windows(labelled, counter=Counter(), side_tracks=tracks)
    return dataclasses.replace(window, length_scale=1.0)


def _labelled_prompt(tracks: SideTracks | None, **kwargs) -> tuple[str, str]:
    system, user = (message["content"] for message in build_correction_csv_messages(
        window=_labelled_window(tracks), **kwargs))
    return str(system), str(user)


def test_the_media_column_shows_only_with_speaker_labels_and_a_track_whose_sound_is_heard():
    system, user = _labelled_prompt(_tracks())
    assert "local_id|start|duration|gap|turn|媒体|text" in user and "|换人|是|ここはどこ" in user
    from finesub.llm.routing.profiles import DEFAULT_PROFILE

    text_only, _ = _labelled_prompt(_tracks(), profile=dataclasses.replace(DEFAULT_PROFILE, correction_media="text"))
    clause = load_prompt_template("fragment_side_tracks_present_v1.md").strip()
    assert clause in system and clause in text_only, "the judge marked the lines: one rule with or without audio"
    for tracks in (None, _tracks(_track(audio="absent"))):
        system, user = _labelled_prompt(tracks)
        assert "媒体|" not in user and "`媒体`" not in system
    system, user = _prompt(_tracks())  # a track whose sound is heard, no speaker labels
    assert "媒体|" not in user and "`媒体`" not in system


# --- the `media` row ----------------------------------------------------------------------------------------

SIX = "type|position|corrected_text|translation|conf|note"


def _reply(*rows: str) -> str:
    return f"<translated>\n{SIX}\n" + "\n".join(rows) + "\n</translated>"


def test_a_media_row_is_accepted_only_on_a_marked_line_where_a_heard_track_is_judged():
    source = [_segments()[0], dataclasses.replace(_segments()[1], media=True)]
    reply = _reply("sub|1|えっと|嗯|high|", "media|2|ここはどこ|这是哪里|high|")
    variant = resolve_variant("capableC")
    accepted = validate_correction_output_text(reply, source, variant=variant, thresholds=Thresholds.at(1.0),
                                               accept_media=True)
    assert accepted.ok, accepted.errors
    assert [row.kind for row in accepted.segments] == [KIND_SUB, KIND_MEDIA]
    refused = validate_correction_output_text(reply, source, variant=variant, thresholds=Thresholds.at(1.0))
    assert [row.kind for row in refused.segments] == [KIND_SUB, KIND_SUB]
    window_reply = _reply("sub|1|えっと|嗯|high|", "media|2|ここはどこ|这是哪里|high|")
    for window, kind in ((_labelled_window(_tracks()), KIND_MEDIA), (_window(_tracks()), KIND_SUB),
                         (_labelled_window(_tracks(_track(audio="absent"))), KIND_SUB)):
        result = validate_correction_window_output(window_reply, window, variant=variant)
        assert result.segments[-1].kind == kind, "media only where a heard track is judged, with speaker labels"
    unmarked = validate_correction_output_text(reply, _segments(), variant=variant, thresholds=Thresholds.at(1.0),
                                               accept_media=True)
    assert unmarked.segments[-1].kind == KIND_SUB and "marked 媒体" in unmarked.warnings[-1]


def _row(kind: str, translation: str = "x") -> TranslatedCsvSegment:
    return TranslatedCsvSegment(source_ids=("1",), start=0.0, end=1.0, corrected_text="x",
                                translation=translation, kind=kind)


def test_a_hidden_media_row_leaves_the_subtitle_and_the_disk_says_whether_it_was_hidden():
    rows = [_row(KIND_SUB), _row(KIND_MEDIA), _row(KIND_SUB, translation="")]
    assert subtitle_rows(rows) == rows[:2]
    assert subtitle_rows(rows, hide_media=True) == rows[:1]
    assert subtitle_rows_on_disk(rows, 2) == rows[:2]
    assert subtitle_rows_on_disk(rows, 1) == rows[:1]
    assert subtitle_rows_on_disk(rows, 3) is None


# --- the display switch -------------------------------------------------------------------------------------


def _styles(monkeypatch, entries):
    from finesub.llm.knowledge import style

    monkeypatch.setattr(style, "load_style_entries", lambda _root, names: [e for e in entries if e[0] in names])


def _style(value: str) -> str:
    return f"## 档案\n[作者] 某组\n[背景媒体台词] {value}\n\n## 约定\n- 口语\n"


def test_the_switch_reads_the_first_style_that_says_and_warns_on_disagreement_or_unknown_values(monkeypatch,
                                                                                                 reported):
    _styles(monkeypatch, [("a", _style("不显示")), ("b", _style("显示")), ("c", _style("隐藏")),
                          ("d", "## 档案\n[作者] 某组\n")])
    assert not side_tracks.media_lines_hidden(None, ["a"])
    assert not side_tracks.media_lines_hidden("kb", [])
    assert not side_tracks.media_lines_hidden("kb", ["d"])
    assert side_tracks.media_lines_hidden("kb", ["d", "a", "b"])
    assert not side_tracks.media_lines_hidden("kb", ["c"])
    assert reported.codes() == ["style-media-lines-stacked", "style-media-lines-unknown"]


# --- eligibility ------------------------------------------------------------------------------------------


def test_eligibility_is_quality_and_translating_and_is_recorded_with_the_task(tmp_path):
    from finesub.llm.routing.profiles import resolve_profile

    quality = resolve_profile("text", "local", "quality", "serial")
    assert side_tracks.usable(quality)
    assert not side_tracks.usable(dataclasses.replace(quality, difficulty="capable"))
    assert not side_tracks.usable(dataclasses.replace(quality, correct_only=True))
    record_choice(tmp_path, PassChoice("single", False, side_tracks=True))
    assert recorded_choice(tmp_path).side_tracks
    record_choice(tmp_path, PassChoice("single", False))
    assert not recorded_choice(tmp_path).side_tracks


# --- the guard wherever a window is (re)planned -------------------------------------------------------------


def test_a_resumed_window_whose_side_tracks_push_it_past_the_cap_is_split_for_quality():
    from finesub.llm.routing.profiles import DEFAULT_LIMITS
    from finesub.llm.stages.correction.run import _RefitEnvelope

    envelope = _RefitEnvelope(limits=DEFAULT_LIMITS, output_csv_limit=10 ** 6, quality_csv_limit=100, source="t")
    budget = CorrectionBudget(input_tokens=1000, subtitle_input_tokens=80, estimated_output_tokens=100,
                              token_counter_source="t", side_track_tokens=90)
    window = dataclasses.replace(_window(None), budget=budget)
    assert envelope.failures(window) == ["quality_cap"]
    window = dataclasses.replace(window, budget=dataclasses.replace(budget, side_track_tokens=0))
    assert envelope.failures(window) == []
    # a plan made for another model: the audio a call of this one holds
    seconds = int(window.clip_end - window.clip_start)
    assert dataclasses.replace(envelope, audio_seconds_limit=seconds - 1).failures(window) == ["audio_envelope"]
    assert dataclasses.replace(envelope, audio_seconds_limit=seconds + 1).failures(window) == []


def test_the_refit_envelope_takes_the_audio_limit_only_where_windows_hear():
    from finesub.llm.routing.profiles import DEFAULT_LIMITS, resolve_profile
    from finesub.llm.stages.correction.run import _RefitEnvelope

    limits = dataclasses.replace(DEFAULT_LIMITS, max_audio_seconds=1380)
    for media, expected in (("audio", 1380), ("video", 1380), ("text", 0)):
        assert _RefitEnvelope.of(resolve_profile(media, "local", "quality"), limits, None).audio_seconds_limit == expected


def test_fast_mode_weighs_the_side_tracks_at_a_third_against_the_cap(tmp_path):
    from finesub.llm.routing.profiles import resolve_profile
    from finesub.llm.stages.plan import decide_fast_mode

    stable = tmp_path / "ep-stable.json"
    stable.write_text(json.dumps({"segments": [{"id": "1", "start": 10.0, "end": 11.0, "text": "えっと"},
                                               {"id": "2", "start": 11.2, "end": 12.0, "text": "ここはどこ"}]}),
                      encoding="utf-8")
    common = dict(stable_json=stable, fast="auto", profile=resolve_profile("audio", "local", "quality"),
                  knowledge_root=tmp_path / "kb", knowledge_enabled=False, token_counter=Counter(),
                  max_window_subtitle_tokens=200)
    assert decide_fast_mode(**common).enabled
    dense = decide_fast_mode(**common, side_tracks=_tracks(_track(items=[(10.0, 12.0, "あ" * 3000)])))
    assert not dense.enabled and "side tracks at a third" in dense.reason


def test_planning_weighs_only_the_items_inside_the_run():
    """A whole film's subtitles beside a short clip (`add --offset -600`): the rest of the film cuts no window."""
    segments = [SubtitleSegment(str(i), 10.0 * i, 10.0 * i + 2.0, f"行{i}。") for i in range(1, 9)]
    inside = _track(items=[(15.0, 16.0, "ここはどこ")])
    whole = _track(items=[(-500.0, -499.0, "あ" * 3000), (15.0, 16.0, "ここはどこ"), (900.0, 901.0, "い" * 3000)])
    plan = dict(counter=Counter(), max_window_subtitle_tokens=200)
    assert len(plan_correction_windows(segments, side_tracks=_tracks(whole), **plan)) == len(
        plan_correction_windows(segments, side_tracks=_tracks(inside), **plan)) == 1


def test_both_halves_of_a_split_window_carry_their_own_slice_of_the_tracks():
    segments = [SubtitleSegment(str(i), 10.0 * i, 10.0 * i + 2.0, f"行{i}。") for i in range(1, 9)]
    tracks = _tracks(_track(items=[(10.0, 11.0, "前半"), (80.0, 81.0, "後半")]))
    [window] = plan_correction_windows(segments, counter=Counter(), side_tracks=tracks)
    first, second = split_window_in_half(window, counter=Counter(), global_first_id="1", global_last_id="8")
    assert first.side_tracks is tracks and second.side_tracks is tracks
    assert "前半" in render_window_side_tracks(first) and "前半" not in render_window_side_tracks(second)
    assert "後半" in render_window_side_tracks(second) and "後半" not in render_window_side_tracks(first)
    assert first.budget.side_track_tokens > 0 and second.budget.side_track_tokens > 0


# --- the preparation task (plan phase 2) -----------------------------------------------------------------------


def _chat() -> dict:
    return {"id": "chat", "kind": "chat", "source": "youtube", "label": "弹幕", "language": "ja",
            "items": [{"start": 15.0, "text": "草"}]}


def _research_windows():
    """Two windows over the eight lines `test_planning_weighs_only_the_items_inside_the_run` uses (10–82 s)."""
    from types import SimpleNamespace
    segments = [SubtitleSegment(str(i), 10.0 * i, 10.0 * i + 2.0, f"行{i}。") for i in range(1, 9)]
    return segments, [SimpleNamespace(chunk_id="0001", segments=segments[:5]),
                      SimpleNamespace(chunk_id="0002", segments=segments[3:])]


def test_the_preparation_task_reads_each_media_item_once_within_a_minute_of_the_run():
    from finesub.llm.research import research_side_tracks, side_track_stretches

    segments, windows = _research_windows()
    # The second window's own lines start at 60 s (lines 4 and 5 are the first one's); the run ends at 82 s.
    assert side_track_stretches(segments, windows) == {"0001": (-50.0, 60.0), "0002": (60.0, 142.0)}
    tracks = _tracks(_track(items=[(-60.0, -59.0, "前の前"), (-40.0, -39.0, "前"), (59.0, 61.0, "境"),
                                   (60.0, 61.0, "後"), (141.0, 143.0, "終"), (142.0, 143.0, "外")]), _chat())
    first, second = research_side_tracks(tracks, -50.0, 60.0), research_side_tracks(tracks, 60.0, 142.0)
    assert "前" in first and "境" in first and "前の前" not in first and "後" not in first
    assert "後" in second and "終" in second and "外" not in second and "境" not in second
    assert "草" not in first + second and "弹幕" not in first + second
    assert first.startswith("轨 1：主播在看的电影") and "|-40.0|" not in first and "-40.0|-39.0||前" in first
    assert research_side_tracks(tracks, 200.0, 300.0) == "" and research_side_tracks(None, 0.0, 99.0) == ""
    assert research_side_tracks(_tracks(_chat()), 0.0, 99.0) == ""


def test_a_window_weighs_a_third_of_its_media_items_against_the_preparation_chunk_cap():
    from finesub.llm.research import plan_research_chunks

    _segments_, windows = _research_windows()
    plan = dict(count_tokens=lambda text: 10, max_tokens=25)
    assert len(plan_research_chunks(windows, **plan)) == 1
    assert len(plan_research_chunks(windows, **plan, side_track_tokens={"0002": 6})) == 2


def test_the_prompt_gives_the_media_tracks_after_the_transcript_only_when_there_are_some():
    from finesub.llm.prepare_prompts import build_prepare_task_messages

    plain = build_prepare_task_messages(transcript="1|行。")[1]["content"]
    given = build_prepare_task_messages(transcript="1|行。", side_tracks="轨 1：电影\n1.0|2.0||台词")[1]["content"]
    assert "<side_tracks>" not in plain and "旁轨" not in plain
    assert given.index("</transcript>") < given.index("<side_tracks>") < given.index("最后提醒")
    from finesub.llm.prompt_compose import side_tracks_trust_rules

    assert side_tracks_trust_rules() in given and "$" not in given, "the same trust rules as the correction's"
    assert given.replace(given[given.index("\n主播正在看"):given.index("</side_tracks>\n") + 15], "") == plain


def _research_run(tmp_path, monkeypatch, tracks, *, chunks: bool = False):
    """`run_research_stage` over two windows with a stub preparation task; returns what each call was given."""
    from finesub.llm import research
    from finesub.llm.routing.profiles import resolve_profile
    from finesub.llm.stages import prepare_task

    segments = [SubtitleSegment(str(i), 10.0 * i, 10.0 * i + 2.0, f"行{i}。") for i in range(1, 9)]
    stable = tmp_path / "x-stable.json"
    stable.write_text(json.dumps({"segments": [{"id": s.id, "start": s.start, "end": s.end, "text": s.text}
                                               for s in segments]}), encoding="utf-8")
    [whole] = plan_correction_windows(segments, counter=Counter())
    halves = split_window_in_half(whole, counter=Counter(), global_first_id="1", global_last_id="8")
    monkeypatch.setattr(research, "plan_correction_windows", lambda *a, **k: list(halves))
    monkeypatch.setattr(research, "research_transcript_cap", lambda profile: 1 if chunks else 0)
    calls: list[dict] = []

    def stub(**kwargs):
        calls.append(kwargs)
        return {"context_pack": {"general_context": {}, "window_contexts": []}}

    monkeypatch.setattr(prepare_task, "run_prepare_task", stub)
    research.run_research_stage(stable_json=stable, context_path=tmp_path / "x-research-context.json",
                                knowledge_enabled=False, token_counter=Counter(),
                                profile=resolve_profile("audio", "local", "quality"), side_tracks=tracks)
    planning = json.loads((tmp_path / "x-research-context.json").read_text(encoding="utf-8"))["planning"]
    return calls, planning


def test_the_preparation_task_is_given_its_chunks_share_of_the_media_tracks_and_records_what_it_read(
        tmp_path, monkeypatch):
    from finesub.llm.research import research_side_tracks_hash

    tracks = _tracks(_track(items=[(12.0, 13.0, "最初"), (75.0, 76.0, "最後")]), _chat())
    [call], planning = _research_run(tmp_path, monkeypatch, tracks)
    assert "最初" in call["side_tracks"] and "最後" in call["side_tracks"] and "草" not in call["side_tracks"]
    assert planning["side_tracks_hash"] == research_side_tracks_hash(tracks) != ""
    assert research_side_tracks_hash(_tracks(_chat())) == research_side_tracks_hash(None) == ""

    first, second = _research_run(tmp_path, monkeypatch, tracks, chunks=True)[0]
    assert "最初" in first["side_tracks"] and "最後" not in first["side_tracks"]
    assert "最後" in second["side_tracks"] and "最初" not in second["side_tracks"]
    [bare], planning = _research_run(tmp_path, monkeypatch, None)
    assert "side_tracks" not in bare and planning["side_tracks_hash"] == ""


def test_a_stored_preparation_read_under_other_tracks_is_reused_with_a_warning(tmp_path):
    from finesub import reporting
    from finesub.llm import correction_translation as ct

    class Warnings(reporting.NullReporter):
        def __init__(self) -> None:
            self.codes: list[str] = []

        def warning(self, code, message, *, impact="", action="") -> None:
            self.codes.append(code)

    path = tmp_path / "x-research-context.json"
    planning = {"stable_json_hash": "a", "extra_info_hash": "b", "test_profile": False,
                "research_semantics_id": "local", "side_tracks_hash": ""}
    path.write_text(json.dumps({"planning": planning, "context_pack": {"general_context": {}, "window_contexts": []}}),
                    encoding="utf-8")
    seen = Warnings()
    with reporting.reporting_to(seen):
        assert ct._load_reusable_research_context(path, expected_planning=planning) is not None
        assert seen.codes == []
        assert ct._load_reusable_research_context(path, expected_planning={**planning, "side_tracks_hash": "c"})
    assert seen.codes == ["research-side-tracks-changed"]


def test_the_knowledge_update_reads_track_driven_differences_as_no_mishearing_only_when_a_block_has_them():
    from finesub.llm.prompts import build_knowledge_update_messages

    def system(side_track: bool) -> str:
        messages = build_knowledge_update_messages(refined=False, task_summary="s", window_packs="w",
                                                   side_track=side_track)
        return next(m["content"] for m in messages if m["role"] == "system")

    assert "据旁轨" in system(True) and "据旁轨" not in system(False)


# --- a heard track needs speaker labels ---------------------------------------------------------------------


def _track_file(tmp_path, audio: str):
    path = tmp_path / f"{audio}.json"
    path.write_text(json.dumps({"schema_version": 2, "tracks": [_track(audio=audio)]}), encoding="utf-8")
    return path


def test_a_heard_track_on_a_run_without_the_speaker_judge_is_refused_before_it_runs(tmp_path):
    from finesub.llm.routing.profiles import resolve_profile
    from finesub.pipeline import _refuse_a_heard_side_track_without_the_judge as refuse

    quality = resolve_profile("text", "local", "quality", "serial")
    heard = {"side_track": str(_track_file(tmp_path, "present")), "asr": "local"}
    for diarize, asr in (("off", "local"), ("acoustics", "local"), ("off", "moss-pro")):
        with pytest.raises(ValueError, match="needs the speaker judge"):
            refuse("a.wav", {**heard, "asr": asr}, quality, diarize)
    refuse("a.wav", heard, quality, "judge-text")
    refuse("a.wav", heard, quality, "judge-audio")
    refuse("a.wav", {**heard, "side_track": str(_track_file(tmp_path, "absent"))}, quality, "off")
    refuse("a.wav", heard, dataclasses.replace(quality, difficulty="capable"), "off")  # side tracks unused there


def test_the_correction_refuses_a_heard_track_without_speaker_labels_or_the_judge(tmp_path):
    from types import SimpleNamespace

    from finesub.llm import correction_translation as ct
    from finesub.llm.correction_request import CorrectionRequestError

    def request(labelled, judge):
        stable = tmp_path / f"{labelled}-{judge}-stable.json"
        row = {"start": 0.0, "end": 1.0, "text": "a", **({"speaker": {"track": 1, "block": 0}} if labelled else {})}
        stable.write_text(json.dumps({"segments": [row]}), encoding="utf-8")
        return SimpleNamespace(stable_json=str(stable), side_track=_track_file(tmp_path, "present"), mode="run",
                               speaker_judge=judge)

    for labelled, judge, why in ((False, "text", "没有说话人标签"), (True, "off", "--speaker-judge")):
        with pytest.raises(CorrectionRequestError, match=why):
            ct._task_side_tracks(request(labelled, judge), SimpleNamespace(side_tracks=True))
    assert ct._task_side_tracks(request(True, "text"), SimpleNamespace(side_tracks=True)).media_heard


def test_a_task_that_may_not_use_side_tracks_says_so_and_keeps_none(tmp_path):
    """Kept, the file would warn on every resume and stand in the way of a fixed one given on the reopened task."""
    from types import SimpleNamespace

    from finesub import reporting
    from finesub.llm import correction_translation as ct

    class Warnings(reporting.NullReporter):
        def __init__(self) -> None:
            self.codes: list[str] = []

        def warning(self, code, message, *, impact="", action="") -> None:
            self.codes.append(code)

    stable = tmp_path / "x-stable.json"
    request = SimpleNamespace(stable_json=str(stable), side_track=_track_file(tmp_path, "absent"), mode="run",
                              speaker_judge="off")
    seen = Warnings()
    with reporting.reporting_to(seen):
        assert ct._task_side_tracks(request, SimpleNamespace(side_tracks=False)) is None
    assert seen.codes == ["side-tracks-unused"] and not side_tracks.path_beside(stable).exists()


def test_the_usage_names_the_command_the_user_ran(monkeypatch, capsys):
    """Installed, the package runs as `finesub side-tracks` (`finesub_bootstrap.shell`); a checkout has no `finesub` on
    PATH and runs the package (its `__main__`)."""
    import runpy
    import sys

    from finesub import paths
    from finesub_bootstrap.shell import COMMANDS_BY_NAME

    package = side_tracks.__package__
    assert COMMANDS_BY_NAME["side-tracks"].runtime_module == package
    for root, expected in ((None, "finesub side-tracks"), (Path("."), f"python -m {package}")):
        monkeypatch.setattr(paths, "own_checkout_root", lambda root=root: root)
        with pytest.raises(SystemExit):
            side_tracks.main(["--help"])
        assert capsys.readouterr().out.startswith(f"usage: {expected} ")
    monkeypatch.setattr(sys, "argv", [package, "--help"])
    with pytest.raises(SystemExit):
        runpy.run_module(package, run_name="__main__")
    assert capsys.readouterr().out.startswith(f"usage: {expected} ")
