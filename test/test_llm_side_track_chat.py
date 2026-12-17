"""Chat tracks (弹幕, `side_tracks.KIND_CHAT`, `side_track_chat`): the file, the three sources, the filtering, what
a window is shown, the prompt by the kinds of track, and the speaker judge reading media
tracks only (plan: side-track, phase 4a)."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from finesub.llm.side_tracks import chat as side_track_chat, tracks as side_tracks
from finesub.llm.chunking import plan_correction_windows, render_window_side_tracks
from finesub.llm.prompt_tables import prompt_phrases
from finesub.llm.side_tracks.tracks import SideItem, SideTrackError

from .test_llm_side_tracks import Counter, _prompt, _segments, _track, _tracks, _window

WORDS = prompt_phrases("side_tracks")


def _chat(items=((11.0, "電柱取物語"),), **fields) -> dict:
    return {"id": "chat", "kind": "chat", "source": "youtube", "label": "直播时观众的弹幕", "language": "ja",
            "items": [{"start": start, "text": text} for start, text in items], **fields}


# --- the file -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    ({"audio": "absent"}, "no audio"),
    ({"language": ""}, "language"),
    ({"items": [{"start": 1.0, "end": 2.0, "text": "x"}]}, "only a start"),
    ({"items": [{"start": 1.0, "text": "x", "count": 0}]}, "count"),
    ({"reliability": "观众打的字"}, "no reliability"),
])
def test_a_chat_track_has_no_audio_and_its_items_only_a_start(change, message):
    with pytest.raises(SideTrackError, match=message):
        _tracks(_chat() | change)


def test_a_chat_item_round_trips_without_an_end_and_the_agent_payload_keeps_it():
    from finesub.llm.agent.agent_validators import deserialize_window, serialize_window

    tracks = _tracks(_track(), _chat(items=()) | {"items": [
        {"start": 11.0, "text": "草生える", "author": "@a", "count": 3},
        {"start": 10.5, "text": "", "paid": "¥500"}, {"start": 12.0, "text": " "}]})
    chat = tracks.tracks[1]
    assert [(item.start, item.end, item.count, item.paid) for item in chat.items] == [
        (10.5, None, 1, "¥500"), (11.0, None, 3, "")], "sorted; an empty comment dropped unless it is paid"
    payload = side_tracks.to_payload(tracks)
    assert "audio" not in payload["tracks"][1] and "end" not in payload["tracks"][1]["items"][0]
    assert side_tracks.parse(payload) == tracks
    window = _window(tracks)
    assert deserialize_window(serialize_window(window)).side_tracks == window.side_tracks.clipped(
        window.clip_start, window.clip_end)
    assert tracks.audios == {"present"} and tracks.media_only().tracks == tracks.tracks[:1]
    assert _tracks(_chat()).media_only() is None and not _tracks(_chat()).media_heard


# --- the sources ---------------------------------------------------------------------------------------------


def _action(offset_ms: int, renderer: str, **body) -> str:
    return json.dumps({"replayChatItemAction": {"actions": [{"addChatItemAction": {"item": {renderer: body}}}],
                                                "videoOffsetTimeMsec": str(offset_ms)}}, ensure_ascii=False)


def test_a_youtube_live_chat_reads_text_super_chats_and_both_emoji_shapes_and_drops_the_pre_stream(tmp_path):
    lines = [
        _action(0, "liveChatTextMessageRenderer", message={"runs": [{"text": "待機"}]},
                authorName={"simpleText": "@early"}),
        _action(-5000, "liveChatTextMessageRenderer", message={"runs": [{"text": "前"}]}),
        _action(12345, "liveChatTextMessageRenderer", authorName={"simpleText": "@viewer"}, message={"runs": [
            {"text": "にんじん"}, {"emoji": {"emojiId": "UC/x", "shortcuts": [":_にんじん:"], "isCustomEmoji": True}},
            {"emoji": {"emojiId": "😂", "shortcuts": [":face-with-tears-of-joy:"]}},
            {"emoji": {"emojiId": "👏🏻"}}, {"text": "かわいい"}]}),
        _action(20000, "liveChatPaidMessageRenderer", authorName={"simpleText": "@fan"},
                purchaseAmountText={"simpleText": "¥1,000"}),
        _action(21000, "liveChatPlaceholderItemRenderer"),
        json.dumps({"replayChatItemAction": {"actions": [{"addLiveChatTickerItemAction": {"item": {}}}],
                                             "videoOffsetTimeMsec": "21500"}}),
    ]
    path = tmp_path / "x.live_chat.json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    done = side_track_chat.convert(path, offset=-10.0)
    assert done.read == 2, "a comment at 0 ms or before is the pre-stream chat YouTube pins there"
    assert [(item.start, item.text, item.author, item.paid) for item in done.items] == [
        (pytest.approx(2.345), "にんじんかわいい", "@viewer", ""), (10.0, "", "@fan", "¥1,000")]


def test_a_bilibili_danmaku_xml_reads_seconds_from_the_video_start(tmp_path):
    path = tmp_path / "x.xml"
    path.write_text('<?xml version="1.0" encoding="UTF-8"?><i><d p="12.5,1,25,16777215,0,0,abc,1">好耶</d>'
                    '<d p="3.25,1,25,16777215,0,0,def,2">前排</d></i>', encoding="utf-8")
    assert [(item.start, item.text) for item in side_track_chat.convert(path).items] == [(3.25, "前排"),
                                                                                          (12.5, "好耶")]


def test_an_author_prefixed_srt_splits_the_name_and_drops_the_chat_pinned_at_zero_and_before_the_offset(tmp_path):
    path = tmp_path / "comment.srt"
    path.write_text("1\n00:00:00,000 --> 00:00:01,000\n@early: 待機\n\n"
                    "2\n00:09:50,000 --> 00:09:51,000\n@a: 間に合った\n\n"
                    "3\n00:10:05,000 --> 00:10:06,000\n@せいちゃん: こんばんは:_mya:\n\n"
                    "4\n00:10:07,000 --> 00:10:08,000\n名前なし\n", encoding="utf-8")
    done = side_track_chat.convert(path, offset=-600.0)
    assert (done.read, done.before_start) == (3, 1)
    assert [(item.start, item.author, item.text) for item in done.items] == [(5.0, "@せいちゃん", "こんばんは"),
                                                                             (7.0, "", "名前なし")]


# --- filtering and the cap -----------------------------------------------------------------------------------


def test_emoji_go_before_identical_comments_merge_keeping_the_first_ones_time_and_author(tmp_path):
    items = [SideItem(1.0, None, "かわいい:_heart:", author="@a"), SideItem(2.0, None, "かわいい", author="@b"),
             SideItem(59.9, None, "かわいい", author="@c"), SideItem(60.0, None, "かわいい", author="@d"),
             SideItem(3.0, None, "ｗｗｗ"), SideItem(4.0, None, "草"), SideItem(5.0, None, "888！！"),
             SideItem(6.0, None, ":_kusa::_kusa:"), SideItem(7.0, None, "草生える"),
             SideItem(8.0, None, "www", paid="¥200"), SideItem(9.0, None, "あ" * 120)]
    merged, folded = side_track_chat._merge(
        [dataclasses.replace(item, text=side_track_chat.clean(item.text)) for item in items
         if item.paid or not side_track_chat.flooding(side_track_chat.clean(item.text))])
    shown = [(item.start, item.author, item.count, item.text[:4]) for item in merged]
    assert shown == [(1.0, "@a", 3, "かわいい"), (7.0, "", 1, "草生える"), (8.0, "", 1, "www"),
                     (9.0, "", 1, "ああああ"), (60.0, "@d", 1, "かわいい")], "a bucket ends at 60 s; SC kept"
    assert folded == 2 and merged[3].text == "あ" * side_track_chat.MAX_CHARS + side_track_chat.ELLIPSIS


def test_neither_converting_nor_reading_caps_a_dense_chat_track(tmp_path):
    """Which comments a window is shown is condensation's, per task (`chat_condense`): the file keeps every one."""
    lines = "".join(f"{k + 1}\n00:00:{k // 2:02d},{500 * (k % 2):03d} --> 00:00:59,000\n@v{k}: c{k}\n\n"
                    for k in range(2, 62))
    srt = tmp_path / "comment.srt"
    srt.write_text(lines, encoding="utf-8")
    done = side_track_chat.convert(srt)
    assert len(done.items) == 60, "one minute, sixty different comments: all kept"
    path = tmp_path / "ep-side-tracks.json"
    path.write_text(json.dumps({"schema_version": 2, "tracks": [_chat(items=[(index * 0.5 + 1, f"c{index}")
                                                                              for index in range(60)])]}),
                    encoding="utf-8")
    assert len(side_tracks.load(path).tracks[0].items) == 60


def test_the_command_adds_a_chat_track_and_refuses_audio_on_it(tmp_path, capsys):
    srt = tmp_path / "comment.srt"
    srt.write_text("1\n00:00:12,000 --> 00:00:13,000\n@a: こんばんは\n", encoding="utf-8")
    file = tmp_path / "ep-side-tracks.json"
    base = ["add", str(file), str(srt), "--id", "chat", "--label", "弹幕", "--language", "ja", "--kind", "chat"]
    with pytest.raises(SystemExit):
        side_tracks.main([*base, "--audio", "absent"])
    with pytest.raises(SystemExit):
        side_tracks.main([*base, "--reliability", "观众打的字"])
    assert side_tracks.main(base) == 0 and "1 items" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        side_tracks.main(["add", str(file), str(srt), "--id", "m", "--label", "x", "--language", "ja"])
    assert side_tracks.load(file).tracks[0].items[0].author == "@a"


# --- what a window is shown and weighs ---------------------------------------------------------------------------


def test_a_window_shows_chat_from_a_minute_before_its_clip_to_half_a_minute_after_on_its_own_seconds():
    clip = _window(None)
    start, end = clip.clip_start, clip.clip_end
    before, after = side_tracks.CHAT_BEFORE, side_tracks.CHAT_AFTER
    items = [(start - before - 0.1, "早すぎ"), (start - before, "ぎりぎり前"), (end + after - 0.1, "ぎりぎり後"),
             (end + after, "遅すぎ")]
    window = _window(_tracks(_chat(items=items) | {"items": [
        {"start": at, "text": text, **({"author": "@a", "count": 2} if text == "ぎりぎり前" else {})}
        for at, text in items] + [{"start": start + 1.0, "text": "応援", "paid": "¥500", "author": "@fan-x7k"}]}))
    shown = render_window_side_tracks(window)
    assert "早すぎ" not in shown and "遅すぎ" not in shown
    assert f"{-before:.1f}||2|ぎりぎり前" in shown, "a negative second, before the clip; no author but a Super Chat's"
    assert f"1.0|fan||{WORDS['paid_mark'].format(amount='¥500')}応援" in shown, "without the @ and the handle's suffix"
    assert WORDS["chat_csv_header"] in shown and "观众弹幕" in shown.split("\n", 1)[0]
    assert side_tracks.item_rows(window.side_tracks)[0][1] == "0.0|||早すぎ"


def test_the_window_hash_changes_with_the_chat_slice():
    from finesub.llm.stages.correction.commit import _window_input_hash

    near, far = _window(_tracks(_chat())), _window(_tracks(_chat(items=((900.0, "遠い"),))))
    assert _window_input_hash(near) != _window_input_hash(far) != _window_input_hash(_window(None))


# --- the prompt ---------------------------------------------------------------------------------------------


def _rules(system: str) -> list[str]:
    section = system.split("旁轨（`<side_tracks>`）：", 1)[1]
    return re.findall(r"^(\d+)\. ", section.split("\n\n", 1)[0], re.M)


def test_a_chat_only_task_has_the_heading_the_chat_rules_and_contiguous_numbers():
    system, user = _prompt(_tracks(_chat()), task_update_feedback=True)
    assert "旁轨（`<side_tracks>`）：" in system and WORDS["chat_opening"] in system
    assert _rules(system) == [str(number) for number in range(1, len(_rules(system)) + 1)]
    assert "行的 `type`" not in system and "start|end|speaker|text" not in system
    assert system.count("弹幕：") == 3 and WORDS["not_instructions_chat"] in system and WORDS["feedback_rule"] in system
    assert WORDS["inventory_chat"] in system and WORDS["inventory"] not in system
    assert "观众弹幕" in user.split("<side_tracks>", 1)[1]


def test_media_and_chat_show_both_paragraphs_with_contiguous_numbers_and_media_alone_reads_as_before():
    both, _ = _prompt(_tracks(_track(audio="absent"), _chat()))
    assert WORDS["chat_opening_after_media"] in both and "start|end|speaker|text" in both
    assert "行的 `type`" in both and WORDS["not_instructions_both"] in both
    assert WORDS["inventory"] in both and WORDS["inventory_chat"] in both
    numbers = _rules(both)
    assert numbers == [str(number) for number in range(1, len(numbers) + 1)] and len(numbers) == 9
    media, _ = _prompt(_tracks(_track(audio="absent")), task_update_feedback=True)
    assert _rules(media) == ["1", "2", "3", "4", "5", "6", "7"] and "弹幕" not in media
    assert f"6. {WORDS['not_instructions_media']}\n7. {WORDS['feedback_rule']}" in media


# --- the speaker judge -------------------------------------------------------------------------------------------


def test_the_speaker_judge_reads_the_media_tracks_only():
    from finesub.llm.stages.speaker_judge.task import _media_tracks

    mixed = _tracks(_track(), _chat(items=((11.0, "弹幕だけ"),)))
    [window] = plan_correction_windows(_segments(), counter=Counter(), side_tracks=mixed)
    assert _media_tracks([window]).tracks == mixed.tracks[:1]
    [chat_only] = plan_correction_windows(_segments(), counter=Counter(), side_tracks=_tracks(_chat()))
    assert _media_tracks([chat_only]) is None and _media_tracks([]) is None


def test_only_a_super_chat_shows_its_author_and_only_a_youtube_handle_loses_its_at_and_suffix():
    paid = dict(paid="¥500")
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="@viewer-j5h")) == ""
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="@viewer-j5h", **paid)) == "viewer"
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="@マホイップRX", **paid)) == "マホイップRX"
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="bili-abc", **paid)) == "bili-abc"
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="@-yut", **paid)) == "-yut"
    assert side_tracks.shown_author(SideItem(0.0, None, "x", author="", **paid)) == ""
