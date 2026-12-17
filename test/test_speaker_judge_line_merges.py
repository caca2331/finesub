"""The speaker judge's merge step on a cloud task's pass 1 (`docs/llm_harness_behavior/speaker-judge-cloud.md`
「跨插话合并与规则 cue 的拆回」): the prompt (the section, `／` at a rule cue's seams), reading `<merges>` and `<splits>`
(fail-soft, `merges_unread`, the structural checks), the sidecar fields, the product layer's cuts and merges, `judge-audio`'s
priority, and resume over older units."""

from __future__ import annotations

import json
from dataclasses import replace

from finesub.llm.stages.speaker_judge import prompt as P
from finesub.llm.stages.speaker_judge import run as R
from finesub.llm.stages.speaker_judge.windows import JudgeWindow
from finesub.subtitles.stable_rows import read_rows

#: (label, pieces): each piece (text, start, end); a row of two pieces is a rule cue around the rows between
ROWS = [
    ("A", [("あのね", 0.0, 0.8)]),
    ("A", [("今日は", 1.0, 1.6), ("晴れだね", 2.2, 3.0)]),   # q2: a rule cue around q3
    ("B", [("うん", 1.7, 2.1)]),
    ("A", [("それでさ", 3.2, 3.8)]),                          # q4: X
    ("B", [("へえ", 3.9, 4.2)]),                              # q5: M
    ("A", [("明日も行こう", 4.3, 5.0)]),                      # q6: Y
    ("B", [("いいね", 5.2, 5.8)]),
    ("A", [("じゃあ", 6.0, 6.5)]),
]


def cloud_segments(rows=ROWS):
    tracks: dict[str, int] = {}
    segments = []
    for index, (label, pieces) in enumerate(rows, start=1):
        words, cue = [], []
        for text, start, end in pieces:
            cue.append({"word": len(words), "start": start, "end": end, "speaker": label})
            half = (start + end) / 2
            words += [{"word": text[:len(text) // 2], "start": start, "end": half},
                      {"word": text[len(text) // 2:], "start": half, "end": end}]
        track = tracks.setdefault(label, len(tracks))
        segments.append({"id": str(index), "start": pieces[0][1], "end": pieces[-1][2],
                         "text": "".join(text for text, _, _ in pieces), "line_speaker": label, "words": words,
                         "speaker": {"track": track, "tracks": [track], "block": 0, "labels": [], "joint_speaker": label},
                         **({"cue_pieces": cue} if len(cue) > 1 else {})})
    return segments


def write_cloud(tmp_path, rows=ROWS):
    path = tmp_path / "clip-stable.json"
    path.write_text(json.dumps({"segments": cloud_segments(rows), "metadata": {"joint_asr": {"backend": "mai2"}}},
                               ensure_ascii=False), encoding="utf-8")
    return path


def built(rows, *, shape=True, heard=False):
    window = JudgeWindow("0001", "0001", 0, len(rows))
    return R.unit_prompt(rows, window, R.JudgeInputs("t"), tracks=(), carried=(), heard=heard, shape=shape,
                         correct_only=False, segment=1)


# --- the prompt ------------------------------------------------------------------------------------------------

def test_a_cloud_task_s_pass_1_gets_the_merge_step_and_sees_the_rule_s_seams(tmp_path):
    rows = P.rows_of(read_rows(write_cloud(tmp_path)))
    assert rows[1].pieces == ("今日は", "晴れだね") and rows[0].pieces == ()
    for heard in (False, True):  # judge-text and judge-audio alike
        unit = built(rows, heard=heard)
        assert unit.merging
        assert unit.system.count("## 跨插话合并") == 1 and "要做三件事：" in unit.system
        assert "`<merges>`、`<splits>` 五个块" in unit.system
        assert "|今日は／晴れだね" in unit.user and "|あのね" in unit.user
        assert unit.user.rstrip("\n").endswith("最后照「跨插话合并」一节输出 `<merges>`、`<splits>` 两个块。")


def test_no_merge_step_without_the_shape_or_on_a_local_task_s_rows(tmp_path):
    rows = P.rows_of(read_rows(write_cloud(tmp_path)))
    alone = built(rows, shape=False)
    assert not alone.merging and "跨插话合并" not in alone.system + alone.user
    assert "|今日は晴れだね" in alone.user, "no seam shown where the judge cannot cut it"
    local = [replace(row, group_key=None) for row in rows]
    shaped = built(local)
    assert not shaped.merging and "跨插话合并" not in shaped.system and "／" not in shaped.user


# --- reading the two blocks -------------------------------------------------------------------------------------

from finesub.llm.stages.speaker_judge import merge_step as M  # noqa: E402
from finesub.llm.stages.speaker_judge.answers import Verdict  # noqa: E402

IDS = [f"q{n}" for n in range(1, 9)]


def reply(merges=None, splits=None):
    out = "<judge>\n</judge>\n<tracks>\n</tracks>\n<people>\n</people>"
    if merges is not None:
        out += "\n<merges>\n" + "\n".join(merges) + "\n</merges>"
    if splits is not None:
        out += "\n<splits>\n" + "\n".join(splits) + "\n</splits>"
    return out


def test_a_reply_without_merges_is_unread_and_takes_nothing():
    """The experiment's degenerate tail: `</judge>` and then junk, no `<merges>`."""
    got = M.parse_merge_step("<judge>\n</judge>\n<tool_call>x</tool_call>", IDS, {0, 1})
    assert got.unread and not got.merges and not got.splits
    assert not M.parse_merge_step(reply([]), IDS, {0, 1}).unread, "an empty block is an answer: nothing to merge"


def test_the_split_column_reads_keep_a_track_a_candidate_and_a_new_track():
    got = M.parse_merge_step(reply([], ["q2|1|keep|a", "2|1|s1|b", "q2|1|p1|c", "q2|1|@店员|d", "q2|1|s7|e",
                                        "q2|x|keep|f", "q99|1|keep|g"]), IDS, {0, 1}, {1: "c:Ema"})
    assert [split.second for split in got.splits] == [None, Verdict("track", track=1), Verdict("new", label="p1"),
                                                      Verdict("new", label="店员")]
    assert got.implied == {"@p1": "c:Ema"}
    assert [item.get("why") for item in got.ignored] == ["right part 's7'", "names no judged row and seam",
                                                         "names no judged row and seam"]


def test_a_new_track_named_past_int_s_reach_is_one_line_not_the_reply():
    huge = "9" * 5000  # int() refuses a string this long
    got = M.parse_merge_step(reply([], [f"q2|1|@p{huge}|a", "q2|1|@p1|b"]), IDS, {0, 1}, {1: "c:Ema"})
    assert not got.unread and len(got.splits) == 2 and got.implied == {"@p1": "c:Ema"}

def test_a_repair_round_reads_the_merge_blocks_of_the_reply_it_started_from():
    first = reply(["q4|q6|x"], [])
    assert M.source("<judge>\n</judge>", first) == first
    assert M.source(reply([]), first) == first, "a repair's own blocks, an empty one too, replace nothing"
    assert M.source(reply([]), None) == reply([]), "outside a round of repairs the reply itself"


def test_a_cut_names_a_real_seam_of_a_row_not_dropped_once(tmp_path):
    rows = P.rows_of(read_rows(write_cloud(tmp_path)))
    unit = JudgeWindow("0001", "0001", 0, len(rows))
    splits = [M.CueSplit("2", 1, None, "a"), M.CueSplit("2", 2, None, "b"), M.CueSplit("4", 1, None, "c"),
              M.CueSplit("2", 1, Verdict("track", track=1), "d")]
    placed, refused = M.placed_cue_splits(rows, unit, splits, {}, {})
    assert placed == [{"row": "2", "seam": 1, "from": 0, "why": "a"}]
    assert [item["why"] for item in refused] == ["seam named again", "no such seam", "no such seam"]
    assert M.placed_cue_splits(rows, unit, splits[:1], {"2": {"act": "drop"}}, {})[1][0]["why"] == "the row is dropped"


def merged(rows_spec, merges, *, edited=(), acts=None, scale=1.0, tmp_path):
    rows = P.rows_of(read_rows(write_cloud(tmp_path, rows_spec)))
    return M.placed_merges(rows, JudgeWindow("0001", "0001", 0, len(rows)), [M.LineMerge(x, y, "") for x, y in merges],
                           acts or {}, set(edited), scale=scale)


def test_merges_too_close_too_far_apart_too_late_or_too_long_are_set_aside(tmp_path):
    placed, refused = merged(ROWS, [("4", "6"), ("4", "5"), ("1", "6"), ("2", "4")], tmp_path=tmp_path)
    assert placed == [{"x": "2", "y": "4", "why": ""}, {"x": "4", "y": "6", "why": ""}], "a rule cue merges on"
    assert [item["why"] for item in refused] == ["adjacent or too far", "adjacent or too far"]
    late = [("A", [("あ", 0.0, 1.0)]), ("B", [("う", 1.1, 1.5)]), ("A", [("い", 4.1, 5.0)])]
    assert merged(late, [("1", "3")], tmp_path=tmp_path)[1][0]["why"] == "hole"
    long = [("A", [("あ" * 20, 0.0, 3.0)]), ("B", [("う", 3.1, 3.5)]), ("A", [("い" * 10, 3.6, 5.0)])]
    assert merged(long, [("1", "3")], tmp_path=tmp_path)[1][0]["why"] == "too long"
    assert merged(long, [("1", "3")], scale=1.2, tmp_path=tmp_path)[0], "the task's length ratio scales the cap"
    slow = [("A", [("あ", 0.0, 3.0)]), ("B", [("う", 3.1, 3.5)]), ("A", [("い", 3.6, 8.5)])]
    assert merged(slow, [("1", "3")], tmp_path=tmp_path)[1][0]["why"] == "too long"


def test_a_line_is_x_once_and_y_once_the_first_wins_and_a_chain_is_checked_whole(tmp_path):
    chain = [("A", [("あ", 0.0, 1.0)]), ("B", [("う", 1.1, 1.5)]), ("A", [("い", 1.6, 2.0)]),
             ("B", [("え", 2.1, 2.5)]), ("A", [("お", 2.6, 3.0)])]
    placed, refused = merged(chain, [("1", "3"), ("3", "5"), ("1", "5")], tmp_path=tmp_path)
    assert placed == [{"x": "1", "y": "3", "why": ""}, {"x": "3", "y": "5", "why": ""}]
    assert refused == [{"row": "1", "act": "merge", "with": "5", "why": "one line in two merges"}]
    long = [("A", [("あ" * 12, 0.0, 1.0)]), ("B", [("う", 1.1, 1.5)]), ("A", [("い" * 12, 1.6, 2.0)]),
            ("B", [("え", 2.1, 2.5)]), ("A", [("お" * 12, 2.6, 3.0)])]
    placed, refused = merged(long, [("1", "3"), ("3", "5")], tmp_path=tmp_path)
    assert not placed and [item["why"] for item in refused] == ["too long", "too long"]


def test_a_line_named_y_twice_is_merged_once_the_first_wins(tmp_path):
    rows = [("A", [("あ", 0.0, 1.0)]), ("A", [("い", 1.1, 1.5)]), ("B", [("う", 1.6, 2.0)]),
            ("B", [("え", 2.1, 2.5)]), ("A", [("お", 2.6, 3.0)])]
    placed, refused = merged(rows, [("1", "5"), ("2", "5")], tmp_path=tmp_path)
    assert placed == [{"x": "1", "y": "5", "why": ""}]
    assert refused == [{"row": "2", "act": "merge", "with": "5", "why": "one line in two merges"}]


def test_a_merge_touching_a_dropped_cut_or_filled_row_is_set_aside(tmp_path):
    assert merged(ROWS, [("4", "6")], acts={"6": {"act": "drop"}}, tmp_path=tmp_path)[1][0]["why"] == "a dropped row"
    assert merged(ROWS, [("4", "6")], edited={"4"}, tmp_path=tmp_path)[1][0]["why"] == "a row cut or filled"


def test_on_judge_audio_a_cut_at_a_seam_wins_over_the_split_and_fill_by_ear(tmp_path):
    from finesub.llm.stages.speaker_judge import answers

    segments = read_rows(write_cloud(tmp_path))
    rows = P.rows_of(segments)
    unit = JudgeWindow("0001", "0001", 0, len(rows))
    verdicts = {row: Verdict("keep") for row in IDS}
    split = {"2": answers.Split("今日", Verdict("track", track=1))}
    placed, refused = R._placed_splits(segments, rows, unit, verdicts, {}, split, {}, seamed={"2"})
    assert not placed and refused == [{"row": "2", "act": "split", "why": R.SEAMED}]
    placed, refused = R._placed_fills(rows, {}, {"2": "ねえ今日は晴れだね"}, set(), {"2"})
    assert not placed and refused == [{"row": "2", "act": "fill", "why": R.SEAMED}]


# --- a run, the sidecar, the lines after the judge, resume ---------------------------------------------------------

from finesub.speech.diarization import judgments as jd  # noqa: E402
from finesub.speech.diarization.product import product  # noqa: E402

from .support.speaker_judge import FakeClient, run  # noqa: E402


def judging(merges=None, splits=None, tail=""):
    def judge(ids):
        body = "\n".join(json.dumps({"id": i, "track": "keep", "why": "w"}) for i in ids)
        return (f"<judge>\n{body}\n</judge>" + tail if merges is None
                else reply(merges, splits).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>"))
    return judge


def sidecar_units(stable):
    return json.loads(stable.with_name("clip-speaker-judge.json").read_text(encoding="utf-8"))["windows"]


def test_the_report_counts_the_merges_set_aside_by_reason(tmp_path):
    """`merges_refused` (telemetry counts it by reason): the same merge named twice is set aside once."""
    stable = write_cloud(tmp_path)
    report = run(stable, FakeClient(judge=judging(["q4|q6|a", "q4|q6|b"])), tmp_path, cut=((1, 8),),
                 shape=jd.SHAPE_TRACKED, parallel=1)
    assert report.judged == 1 and report.merges_refused == {"one line in two merges": 1}


def judged_lines(stable):
    made = product(read_rows(stable), jd.read_judgments(stable))
    return made, [(line.id, line.part, line.row["start"], line.row["end"], line.row["text"]) for line in made.lines]


def test_a_run_keeps_the_merges_and_cuts_and_the_lines_after_the_judge_make_them(tmp_path):
    stable = write_cloud(tmp_path)
    report = run(stable, FakeClient(judge=judging(["q4|q6|接着说"], ["q2|1|keep|拆开"])), tmp_path, cut=((1, 8),),
                 shape=jd.SHAPE_TRACKED, parallel=1)
    assert report.judged == 1 and report.merges_unread == 0
    unit, = sidecar_units(stable)
    assert unit[jd.LINE_MERGES] == [{"x": "4", "y": "6", "why": "接着说"}]
    assert unit[jd.CUE_SPLITS] == [{"row": "2", "seam": 1, "from": 0, "why": "拆开"}]
    made, lines = judged_lines(stable)
    # the cut parts are the rule's own rows again: their texts and times
    assert lines[1:3] == [("2", "first", 1.0, 1.6, "今日は"), ("2b", "second", 2.2, 3.0, "晴れだね")]
    assert ("4", "whole", 3.2, 5.0, "それでさ明日も行こう") in lines and "6" not in [line[0] for line in lines]
    assert made.absorbed == {"6": "4"}


def test_a_cut_s_right_part_on_another_track_or_a_new_one(tmp_path):
    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging([], ["q2|1|s1|B 说的"])), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED,
        parallel=1)
    made, _ = judged_lines(stable)
    assert made.speakers()["2b"].track == 1 and "2" not in jd.read_judgments(stable).moved
    (tmp_path / "new").mkdir()
    stable = write_cloud(tmp_path / "new")
    run(stable, FakeClient(judge=judging([], ["q2|1|@店员|别人"])), tmp_path / "new", cut=((1, 8),),
        shape=jd.SHAPE_TRACKED, parallel=1)
    judged = jd.read_judgments(stable)
    assert judged.cue_splits["2"][0][1] in judged.new_tracks


def test_a_degenerate_reply_merges_and_cuts_nothing_and_is_not_repaired(tmp_path):
    stable = write_cloud(tmp_path)
    client = FakeClient(judge=judging(tail="\n<tool_call>junk</tool_call>"))
    report = run(stable, client, tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED, parallel=1)
    assert len(client.calls) == 1 and report.merges_unread == 1
    unit, = sidecar_units(stable)
    assert unit["merges_unread"] and unit[jd.LINE_MERGES] == [] and unit[jd.CUE_SPLITS] == []
    assert judged_lines(stable)[1][1] == ("2", "whole", 1.0, 3.0, "今日は晴れだね"), "the rule's cue stays joined"


def test_units_judged_before_the_merge_step_merge_nothing_and_resume_warns_once(tmp_path):
    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging(["q4|q6|x"], ["q2|1|keep|y"])), tmp_path, cut=((1, 4), (5, 8)),
        shape=jd.SHAPE_TRACKED, parallel=1)
    path = stable.with_name("clip-speaker-judge.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    for unit in payload["windows"]:
        unit.pop(jd.LINE_MERGES), unit.pop(jd.CUE_SPLITS)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    warned = []
    client = FakeClient()
    run(stable, client, tmp_path, cut=((1, 4), (5, 8)), shape=jd.SHAPE_TRACKED, parallel=1, warn=warned.append)
    assert client.calls == [] and len([w for w in warned if "跨插话合并" in w]) == 1
    judged = jd.read_judgments(stable)
    assert not judged.cue_splits and not judged.line_merges


def test_a_sidecar_s_merge_fields_must_read():
    entry = {"key": "k", "results": [], jd.CUE_SPLITS: [{"row": "2", "seam": 0}]}
    assert not jd._well_formed_cue_splits(entry[jd.CUE_SPLITS])
    assert jd._well_formed_cue_splits([{"row": "2", "seam": 1, "track": 1}])
    assert not jd._well_formed_line_merges([{"x": "1"}]) and jd._well_formed_line_merges([{"x": "1", "y": "3"}])


def test_the_correction_reads_the_merged_line_in_x_s_window_and_y_in_none(tmp_path):
    from finesub.llm.chunking import load_product_segments, product_windows

    from .support.speaker_judge import correction

    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging(["q4|q6|x"], ["q2|1|keep|y"])), tmp_path, cut=((1, 8),),
        shape=jd.SHAPE_TRACKED, parallel=1)
    segments, layer = load_product_segments(stable)
    windows = product_windows(correction((1, 4), (5, 8)), segments, layer)
    assert [line.id for line in windows[0].segments] == ["1", "2", "2b", "3", "4"]
    assert [line.id for line in windows[1].segments] == ["5", "7", "8"]
    assert windows[0].segments[-1].text == "それでさ明日も行こう"


def test_the_judge_layer_still_reads_a_merged_away_row_with_its_own_speaker(tmp_path):
    from finesub.llm.chunking import load_segments_from_stable_json

    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging(["q4|q6|x"], [])), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED,
        parallel=1)
    made, _ = judged_lines(stable)
    assert "6" in made.absorbed and "6" not in made.speakers()
    rows = load_segments_from_stable_json(stable)
    assert [row.id for row in rows] == [str(n) for n in range(1, 9)]
    assert made.row_speakers()["6"] == made.row_speakers()["4"]


def test_research_ranges_ending_on_a_merged_away_row_still_place(tmp_path):
    from finesub.llm.prompts import ContextPack

    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging(["q4|q6|x"], ["q2|1|keep|y"])), tmp_path, cut=((1, 8),),
        shape=jd.SHAPE_TRACKED, parallel=1)
    made, _ = judged_lines(stable)
    order = made.reading_order()
    assert order == ["1", "2", "2b", "3", "4", "5", "6", "7", "8"]
    pack = ContextPack.from_dict({
        "general_context": {"c01": {"global_summary": "前段"}, "c02": {"global_summary": "后段"}},
        "general_chunks": [{"chunk_id": "c01", "first_source_id": "1", "last_source_id": "6"},
                           {"chunk_id": "c02", "first_source_id": "7", "last_source_id": "8"}],
        "window_contexts": [{"window_id": "w", "first_source_id": "5", "last_source_id": "6", "context": "五六"}],
    }).with_source_order(order)
    assert pack._spans() is not None
    assert pack.window_context_for_source_ids(["5", "7"]) == "五六"


def test_a_merged_line_shows_to_its_last_line_s_end_over_an_interjection_of_its_own_group_key(tmp_path):
    """X, the interjection and Y all on the transcription's A, the judge moving the interjection to B and merging X
    and Y: the merged line is on screen until Y's end in the final SRT, the interjection with it (the post-process
    keeps lines of one group key apart in time, so the two must not share one)."""
    from finesub.llm import chunking
    from finesub.llm.output_protocol import TranslatedCsvSegment
    from finesub.llm.stages.correction.run import _write_products
    from finesub.subtitles.model import parse_srt

    rows = [*ROWS[:4], ("A", [("へえ", 3.9, 4.2)]), *ROWS[5:]]

    def judge(ids):
        body = "\n".join(json.dumps({"id": i, "track": "s1" if i == "q5" else "keep", "why": "w"}) for i in ids)
        return reply(["q4|q6|接着说"], []).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")

    stable = write_cloud(tmp_path, rows)
    run(stable, FakeClient(judge=judge), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED, parallel=1)
    lines, layer = chunking.load_product_segments(stable)
    assert layer.absorbed == {"6": "4"} and layer.speakers()["5"].track == 1
    rendered = [TranslatedCsvSegment((line.id,), line.start, line.end, line.text, line.text) for line in lines]
    _write_products(rendered, tmp_path / "x.srt", "", None, lines, postprocess_profile=0, audio_end=None,
                    simplified=False)
    cues = {cue.text: (cue.start, cue.end) for cue in parse_srt((tmp_path / "x.srt").read_text(encoding="utf-8"))}
    (start, end), (between, until) = cues["それでさ明日も行こう"], cues["へえ"]
    assert start == 3.2 and end >= 5.0 and between == 3.9 and until >= 4.2, "both on screen at once, ends padded"
    assert "明日も行こう" not in cues


def test_a_tool_session_s_whole_resubmission_keeps_the_merge_blocks_of_the_answer_it_repairs(tmp_path, monkeypatch):
    """An agent's tool session lays its repairs inside one call, so the harness sees only the answer accepted: a
    whole `<judge>` sent again with an empty `<merges>` (or none) still carries the rejected answer's two blocks."""
    from .test_speaker_judge_repair import ToolAgent, agent_client, no_api, submits

    no_api(monkeypatch)
    stable = write_cloud(tmp_path)
    ids = [f"q{n}" for n in range(1, 9)]

    def whole(rows, merges, splits):
        body = "\n".join(json.dumps({"id": i, "track": "keep", "why": "w"}) for i in rows)
        return reply(merges, splits).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")

    agent = ToolAgent([whole(ids[:-1], ["q4|q6|接着说"], ["q2|1|keep|拆开"]), whole(ids, [], [])])
    report = run(stable, agent_client(agent, tmp_path, "local-claude-sonnet"), tmp_path, cut=((1, 8),),
                 shape=jd.SHAPE_TRACKED, parallel=1)
    assert [out["status"] for out in submits(agent)] == ["repairable", "accepted"]
    assert report.judged == 1 and len(agent.calls) == 1
    unit, = sidecar_units(stable)
    assert unit[jd.LINE_MERGES] == [{"x": "4", "y": "6", "why": "接着说"}]
    assert unit[jd.CUE_SPLITS] == [{"row": "2", "seam": 1, "from": 0, "why": "拆开"}]


def test_the_judge_merge_hook_pins_the_two_blocks_to_the_draft_s():
    from finesub.llm.agent import agent_validators

    merge = agent_validators.VALIDATOR_MERGES["speaker-judge"]
    meta = {"metadata": {"validator": {"ids": IDS, "tracks": [0, 1]}}}
    draft = reply(["q4|q6|x"], ["q2|1|keep|y"])
    laid = merge(reply([], None), draft, meta)
    assert M.parse_merge_step(laid.text, IDS, {0, 1}).merges[0].x == "4"
    assert merge(reply(["q4|q6|x"], ["q2|1|keep|y"]), draft, meta).text is None, "the same blocks: as it came"
    assert merge(reply(["q4|q6|x"]), "", meta).text is None, "a first answer has nothing to keep"
    assert "<merges>" not in merge(reply(["q4|q6|x"]), reply(), meta).text, "a draft without the blocks: unread"


def test_a_why_that_names_a_block_tag_is_no_block():
    """A `<judge>` row's `why` may name `<merges>` or `</splits>`: the two blocks are read, and pinned, at the
    reply's top level only, so the rows and `</judge>` survive and the real blocks are the ones read."""
    rows = "\n".join(json.dumps({"id": i, "track": "keep", "why": "与 <merges> 里那条有关" if i == "q4" else "w"},
                                ensure_ascii=False) for i in IDS)
    whole = reply([], []).replace("<judge>\n</judge>", f"<judge>\n{rows}\n</judge>")
    draft = reply(["q4|q6|x"], ["q2|1|keep|y"])
    kept = M.pinned(whole, draft)
    assert kept.count("</judge>") == 1 and rows in kept
    got = M.parse_merge_step(kept, IDS, {0, 1})
    assert [(m.x, m.y) for m in got.merges] == [("4", "6")] and len(got.splits) == 1 and not got.ignored
    assert not M.parse_merge_step(whole, IDS, {0, 1}).merges, "the why's mention is not read as the block"


def test_a_block_the_repair_left_open_is_not_read_into_the_draft_s():
    """A whole resubmission that opens `<merges>` and never closes it: the draft's blocks are read, not the open one's
    lines (which would take the draft's Y first)."""
    rows = "\n".join(json.dumps({"id": i, "track": "keep", "why": "w"}) for i in IDS)
    whole = reply([], []).replace("<judge>\n</judge>", f"<judge>\n{rows}\n</judge>")
    draft = reply(["q4|q6|x"], ["q2|1|keep|y"])
    for opened in ("<merges>", "<merges >", "<MERGES>"):
        open_whole = whole.split("<merges>")[0] + f"{opened}\nq3|q6|新\n"
        got = M.parse_merge_step(M.pinned(open_whole, draft), IDS, {0, 1})
        assert [(m.x, m.y, m.why) for m in got.merges] == [("4", "6", "x")] and len(got.splits) == 1, opened


def test_a_preamble_that_names_a_block_tag_is_no_block():
    """Prose before `<judge>` may name `<merges>` too: the two blocks are read, and pinned, after `</judge>` only."""
    rows = "\n".join(json.dumps({"id": i, "track": "keep", "why": "w"}) for i in IDS)
    whole = "先说明：下面没有 <merges> 要改的。\n" + reply(["q4|q6|新"], []).replace(
        "<judge>\n</judge>", f"<judge>\n{rows}\n</judge>")
    draft = reply(["q4|q6|x"], ["q2|1|keep|y"])
    kept = M.pinned(whole, draft)
    assert kept.count("</judge>") == 1 and rows in kept
    got = M.parse_merge_step(kept, IDS, {0, 1})
    assert [m.why for m in got.merges] == ["x"] and len(got.splits) == 1
    assert [m.why for m in M.parse_merge_step(whole, IDS, {0, 1}).merges] == ["新"]

def test_judging_a_finished_task_again_runs_no_merge_step_and_keeps_its_lines(tmp_path, monkeypatch):
    """A finished three-pass task whose sidecar still owes units is judged without the merge step: only the
    `-annotated.csv` `spk` column is rendered again, so the units judged now must not change the lines (owner
    2026-12-15: they merge and cut nothing, as units judged before the step)."""
    import finesub.llm.correction_translation as orchestration
    from finesub.llm.stages import three_pass

    from .support.speaker_judge import task_request

    stable = write_cloud(tmp_path)
    out = tmp_path / "out" / "clip.srt"
    art = tmp_path / "out" / "clip.llm-artifacts"
    art.mkdir(parents=True)
    three_pass.record_choice(art, three_pass.PassChoice("three-pass", True, "quality, speaker judge text", "text"))
    client = FakeClient(judge=judging(["q4|q6|x"], ["q2|1|keep|y"]))
    seen = []
    original = R.unit_prompt
    monkeypatch.setattr(R, "unit_prompt", lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])
    monkeypatch.setattr(orchestration, "RoleClient", lambda **kwargs: client)
    orchestration._judge_finished_task(task_request(tmp_path, stable, mode="execute"), out, artifact_dir=art,
                                       task_id="t", context_path=None, knowledge_root=None)
    assert client.calls and seen and not any(unit.merging for unit in seen)
    assert all(jd.LINE_MERGES not in unit for unit in sidecar_units(stable))
    judged = jd.read_judgments(stable)
    assert not judged.line_merges and not judged.cue_splits


def test_judging_again_without_the_merge_step_warns_when_it_clears_a_unit_that_merged_or_cut(tmp_path):
    """A finished task's unit that merged and cut lines no longer holds (a label under it changed): judged again
    without the merge step, its lines go back to the rule's, which the products were not written on. Rare, so
    no carrying over: one warning says so and how to get products that match."""
    from finesub.reporting import reporting_to

    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judging(["q4|q6|x"], ["q2|1|keep|y"])), tmp_path, cut=((1, 8),),
        shape=jd.SHAPE_TRACKED, parallel=1)
    data = json.loads(stable.read_text(encoding="utf-8"))
    data["segments"][6]["speaker"]["review"] = True
    stable.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    seen = []

    class Reporter:
        def __getattr__(self, name):
            return lambda *a, **k: seen.append((a, k)) if name == "warning" else None

    with reporting_to(Reporter()):
        report = run(stable, FakeClient(judge=judging()), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED,
                     parallel=1, merge_step=False)
    assert report.judged == 1
    warned = [(a, k) for a, k in seen if a[0] == "speaker-judge-reshape-dropped"]
    assert len(warned) == 1 and "0001" in warned[0][0][1], seen
    action = warned[0][1]["action"]
    assert "-translated.srt" in action and "clip-speaker-judge.json" in action and "--no-resume" not in action
    assert not jd.read_judgments(stable).line_merges
    # what the action names is what lets the correction run again: `--no-resume` alone still reuses the output
    from finesub.llm.correction_translation import _finished_output

    from .support.speaker_judge import task_request

    out = tmp_path / "out" / "clip.srt"
    out.parent.mkdir(exist_ok=True)
    for path in (out, out.with_name("clip-translated.srt")):
        path.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
    again = replace(task_request(tmp_path, stable, resume=False), postprocess_profile=0)
    assert _finished_output(again, out, artifact_dir=tmp_path / "art", task_id="t") == out
    for path in (out, out.with_name("clip-translated.srt")):
        path.unlink()
    assert _finished_output(again, out, artifact_dir=tmp_path / "art", task_id="t") is None


def test_a_merge_across_the_media_and_the_live_lines_is_set_aside(tmp_path):
    """Pass 2 never joins a line the judge called the media's own and one it did not (`three_pass._different`): the
    merge step keeps the same boundary, else the merged line takes X's category alone."""
    from .test_llm_side_tracks import _track, _tracks

    def judge(media):
        def answer(ids):
            body = "\n".join(json.dumps({"id": i, "track": "keep", "cat": "次要·媒体" if i in media else "主要",
                                         "why": "w"}, ensure_ascii=False) for i in ids)
            return reply(["q4|q6|接着说"], []).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")
        return answer

    tracks = _tracks(_track(items=[(3.2, 3.8, "それでさ")]))
    stable = write_cloud(tmp_path)
    run(stable, FakeClient(judge=judge({"q4"})), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED, parallel=1,
        side_tracks=tracks, source_language="ja")
    unit, = sidecar_units(stable)
    assert unit["cats"]["4"] == jd.CAT_MEDIA and unit[jd.LINE_MERGES] == []
    assert {"row": "4", "act": "merge", "with": "6", "why": "media and live"} in unit["ignored"]
    (tmp_path / "both").mkdir()
    stable = write_cloud(tmp_path / "both")
    run(stable, FakeClient(judge=judge({"q4", "q6"})), tmp_path / "both", cut=((1, 8),), shape=jd.SHAPE_TRACKED,
        parallel=1, side_tracks=tracks, source_language="ja")
    assert sidecar_units(stable)[0][jd.LINE_MERGES] == [{"x": "4", "y": "6", "why": "接着说"}], "both the media's"


def test_a_seam_or_right_part_that_is_not_a_number_is_set_aside_alone():
    """`²` passes `str.isdigit` and fails `int`: the line is set aside, the block's other lines and `<judge>` stand."""
    got = M.parse_merge_step(reply(["q4|q6|x"], ["q2|²|keep|a", "q2|1|s²|b", "q2|1|p²|c", "q2|1|keep|d",
                                                  "q2|1|@p3|e"]), IDS, {0, 1}, {1: "c:Ema"})
    assert [(split.row, split.seam) for split in got.splits] == [("2", 1), ("2", 1)] and got.merges
    assert not got.implied, "@p3 names no candidate: a new track labelled p3"
    assert [item["why"] for item in got.ignored] == ["names no judged row and seam", "right part 's²'",
                                                     "right part 'p²'"]


def test_a_reply_whose_split_seam_does_not_read_keeps_its_judge(tmp_path):
    stable = write_cloud(tmp_path)
    report = run(stable, FakeClient(judge=judging(["q4|q6|x"], ["q2|²|keep|a"])), tmp_path, cut=((1, 8),),
                 shape=jd.SHAPE_TRACKED, parallel=1)
    assert report.judged == 1 and report.failed == 0
    unit, = sidecar_units(stable)
    assert unit["status"] == "success" and unit[jd.LINE_MERGES] == [{"x": "4", "y": "6", "why": "x"}]


def scripted(*replies):
    """A judge answering each call with the next reply: `bad` rows a track no one has, the blocks as given."""
    calls = iter(replies)

    def judge(ids):
        bad, merges, splits = next(calls)
        body = "\n".join(json.dumps({"id": i, "track": "s9" if bad and i == "q1" else "keep", "why": "w"}) for i in ids)
        if merges is None:
            return f"<judge>\n{body}\n</judge>"
        return reply(merges, splits).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")
    return judge


def test_a_repair_round_reads_the_merge_blocks_of_the_reply_that_started_it(tmp_path):
    """Owner 2026-12-15: a repair rewrites `<judge>` only. The blocks are fixed when a round of repairs starts and
    stay until it ends: a repair's own blocks (an empty one too) do not replace them, nor does a second whole
    rewrite lose them."""
    original = (True, ["q4|q6|接着说"], ["q2|1|keep|拆开"])
    for name, later in (("twice", [(True, None, None), (False, None, None)]), ("empty", [(False, [], [])])):
        (tmp_path / name).mkdir()
        stable = write_cloud(tmp_path / name)
        client = FakeClient(judge=scripted(original, *later))
        report = run(stable, client, tmp_path / name, cut=((1, 8),), shape=jd.SHAPE_TRACKED, parallel=1)
        assert report.judged == 1 and len(client.calls) == 1 + len(later), name
        unit, = sidecar_units(stable)
        assert unit[jd.LINE_MERGES] == [{"x": "4", "y": "6", "why": "接着说"}], name
        assert unit[jd.CUE_SPLITS] == [{"row": "2", "seam": 1, "from": 0, "why": "拆开"}], name
        assert not unit.get("merges_unread"), name


def test_a_merge_s_length_counts_the_space_its_seam_gets(tmp_path):
    """The merged line's text puts a space between two Latin words (`product.merged_text`): the check counts it."""
    def spec(left, right):
        return [("A", [(left, 0.0, 1.0)]), ("B", [("う", 1.1, 1.5)]), ("A", [(right, 1.6, 2.0)])]

    assert merged(spec("あ" * 20 + "abcd", "efgh" + "い" * 4), [("1", "3")], tmp_path=tmp_path)[1][0]["why"] == \
        "too long"
    assert merged(spec("あ" * 20 + "abcd", "efgh" + "い" * 3), [("1", "3")], tmp_path=tmp_path)[0]


def test_a_judge_audio_run_cuts_at_the_seam_sets_the_split_and_fill_aside_and_keeps_the_insert(tmp_path, monkeypatch):
    """Through a run and its sidecar: on the rule cue q2 the reply cuts at the seam, splits and fills by ear and
    inserts a line after it; the seam wins over the split and the fill, the insert is anchored on the row and stays
    (owner 2026-12-15 plan: the seam is surer than a cut placed by ear)."""
    import finesub.media.ffmpeg as ffmpeg

    stable = write_cloud(tmp_path)
    monkeypatch.setattr(ffmpeg, "extract_spliced_audio", lambda source, pieces, gap, out: out)
    monkeypatch.setattr(R._Session, "upload", lambda self, path, **_: None)
    seen = {}
    original = R.unit_prompt
    monkeypatch.setattr(R, "unit_prompt", lambda *a, **k: seen.setdefault("unit", original(*a, **k)))

    def judge(ids):
        layout = seen["unit"].layout
        at = 2.4 - layout.origin + layout.offset  # inside q2's second piece, on the spliced audio's seconds
        rows = [{"id": i, "track": "keep", "why": "w"} for i in ids]
        rows[1].update(split="今日", track2="s1", fill="ねえ今日は晴れだね",
                       insert={"start": round(at, 2), "end": round(at + 0.3, 2), "text": "ほんと", "track": "s1"})
        body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        return reply([], ["q2|1|keep|规则接缝"]).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")

    run(stable, FakeClient(judge=judge), tmp_path, cut=((1, 8),), shape=jd.SHAPE_TRACKED, parallel=1,
        media="audio", audio=tmp_path / "clip-vocal.ogg")
    unit, = sidecar_units(stable)
    assert unit[jd.CUE_SPLITS] == [{"row": "2", "seam": 1, "from": 0, "why": "规则接缝"}]
    assert unit["splits"] == [] and unit["fills"] == []
    assert {"row": "2", "act": "split", "why": R.SEAMED} in unit["ignored"]
    assert {"row": "2", "act": "fill", "why": R.SEAMED} in unit["ignored"]
    assert [insert["row"] for insert in unit["inserts"]] == ["2"]
    made, lines = judged_lines(stable)
    assert [line[:2] for line in lines[1:3]] == [("2", "first"), ("2b", "second")]
    assert "2" in made.deferred, "the insert follows the row (no room before q3 here: heard, not yet a line)"


class EchoCorrection:
    """The correction's `RoleClient`: every window answered with its own lines (`local_id|...|text`), unchanged."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def complete(self, role, messages, **kwargs):
        import re

        from finesub.llm.client import LLMCallResult

        from .support.speaker_turns import grouped_reply

        if callable(messages):
            messages = messages("capableC")
        rows = []
        for header, body in re.findall(r"^(local_id\|[^\n]*)\n(.*?)(?:\n\s*\n|\n<|\Z)", messages[-1]["content"],
                                       re.M | re.S):
            for line in body.splitlines():
                cells = line.split("|", header.count("|"))
                if len(cells) == header.count("|") + 1 and cells[0].strip():
                    rows.append(f"sub|{cells[0].strip()}|{cells[-1].strip()}|{cells[-1].strip()}|high|")
        return LLMCallResult(content=grouped_reply(*rows), role=role, model="echo", fallback_used=False,
                             raw_response={"usageMetadata": {"thoughtsTokenCount": 500},
                                           "candidates": [{"finishReason": "STOP"}]}, thinking_level="medium")


def test_a_merged_line_pass_2_joins_to_the_line_before_keeps_its_lane_in_the_final_srt(tmp_path, monkeypatch):
    """P, X, the interjection and Y on A; the judge moves the interjection to B, merges X and Y, and joins X to P.
    Pass 2's row P+X is written with the merged line's lane, so the interjection (on A, as P) does not cut it."""
    from finesub.llm.chunking import load_product_segments
    from finesub.llm.prompt_constants import Thresholds
    from finesub.llm.routing.profiles import resolve_profile
    from finesub.llm.stages import three_pass
    from finesub.llm.stages.correction import execute_correction_windows
    from finesub.subtitles.model import parse_srt

    from .conftest import setattr_correction
    from .support.fakes import FakeTokenCounter
    from .support.speaker_turns import window_of

    rows = [("A", [("あのね", 0.0, 0.8)]), ("A", [("それで", 1.0, 2.0)]), ("A", [("今日は", 2.1, 2.6)]),
            ("A", [("へえ", 2.7, 2.9)]), ("A", [("晴れだね", 3.0, 3.6)]), ("B", [("いいね", 4.0, 4.5)]),
            ("A", [("じゃあ", 5.0, 5.5)])]

    def judge(ids):
        answers = [{"id": i, "track": "s1" if i == "q4" else "keep", "why": "w", **({"join": True} if i == "q3" else {})}
                   for i in ids]
        body = "\n".join(json.dumps(row) for row in answers)
        return reply(["q3|q5|接着说"], []).replace("<judge>\n</judge>", f"<judge>\n{body}\n</judge>")

    stable = write_cloud(tmp_path, rows)
    run(stable, FakeClient(judge=judge), tmp_path, cut=((1, 7),), shape=jd.SHAPE_TRACKED, parallel=1)
    segments, layer = load_product_segments(stable)
    windows, grouping, _ = three_pass.pass2_plan([window_of(segments)], stable, jd.SHAPE_TRACKED, warn=print,
                                                 thresholds=Thresholds.at(1.0))
    assert grouping is not None and windows[0].grouped
    setattr_correction(monkeypatch, "RoleClient", EchoCorrection)
    out = execute_correction_windows(
        stable_json=stable, output_path=tmp_path / "out" / "clip.srt", token_counter=FakeTokenCounter(),
        max_replacements_per_window=0, profile=resolve_profile("text", "none", "quality"),
        task_artifact_dir=tmp_path / "art", windows_override=windows, grouping=grouping, length_scale=1.0,
        knowledge_enabled=False)
    annotated = out.with_name("clip-annotated.csv").read_text(encoding="utf-8")
    assert "|2,3|" in annotated, annotated
    cues = {cue.text: (cue.start, cue.end) for cue in parse_srt(out.read_text(encoding="utf-8"))}
    joined = next(span for text, span in cues.items() if text.startswith("それで今日は晴れだね"))
    assert joined[0] == 1.0 and joined[1] >= 3.6 and cues["へえ"][0] == 2.7, cues
    # the final SRT finished from disk keys the joined cue the same way
    from finesub.llm.correction_translation import _finished_keys
    from finesub.subtitles.line_groups import LANE, merged_lane

    keys = _finished_keys(stable, out, out)
    assert keys is not None and f"{LANE}:{merged_lane('3')}" in keys, keys
