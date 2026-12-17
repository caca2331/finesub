from __future__ import annotations

from dataclasses import replace
import json

import pytest

from finesub.llm.chunking import SubtitleSegment, WindowIdMap
from finesub.llm.knowledge.base import append_task_artifact
from finesub.llm.knowledge.entries import (
    render_kb_entry_excerpt,
    select_kb_entries,
)
from finesub.llm.knowledge.feedback import (
    KnowledgeHint,
    aggregate_task_update_feedback,
    parse_task_update_feedback,
    remap_feedback_source_ids,
)
from finesub.llm.knowledge.materials import (
    ExecutedWindow,
    FinalRow,
    MODE_ARTIFACTS_ONLY,
    MODE_REFINED_ALIGNED,
    HEARD_MARK,
    WindowGroup,
    WindowMaterials,
    WindowRow,
    build_final_rows,
    build_knowledge_materials,
    group_rows_by_window,
    load_executed_windows,
    load_refined_segments,
    plan_knowledge_chunks,
    render_refined_csv,
    render_window_csv,
    window_rows,
    split_refined_by_window,
)
from finesub.subtitles.model import SrtSegment, render_srt


def _count(text: str) -> int:
    return len(text)


# ---------------------------------------------------------------------------
# feedback v2 parsing / aggregation


def _feedback_json(**overrides) -> str:
    data = {
        "knowledge_hints": [
            {
                "category": "streamer",
                "entry": "星野灯",
                "direction": "append_lines",
                "focus": "新增3D周年配信",
                "reason": "窗口音频与搜索结果",
                "source_ids": ["12", "13"],
                "confidence": 7,
            }
        ],
        "asr_corrections": ["Akari 误听为 光"],
        "uncertainties": ["联动对象存疑"],
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def test_parse_task_update_feedback_reads_v2_schema() -> None:
    feedback = parse_task_update_feedback(
        _feedback_json(), origin="window", chunk_id="0001"
    )

    assert feedback.chunk_id == "0001"
    assert feedback.hints[0].entry == "星野灯"
    assert feedback.hints[0].direction == "append_lines"
    assert feedback.hints[0].source_ids == ("12", "13")
    assert feedback.hints[0].confidence == 7
    assert feedback.asr_corrections == ("Akari 误听为 光",)
    assert not feedback.warnings


def test_parse_task_update_feedback_drops_invalid_hints_without_failing() -> None:
    body = json.dumps(
        {
            "knowledge_hints": [
                {"category": "translation", "entry": "x"},  # bad category
                {"category": "common", "entry": ""},  # empty entry
                {"category": "common", "entry": "原神", "direction": "weird"},
                "not-an-object",
            ],
            "uncertainties": [],
        },
        ensure_ascii=False,
    )

    feedback = parse_task_update_feedback(body, origin="window", chunk_id="0001")

    assert [hint.entry for hint in feedback.hints] == ["原神"]
    assert feedback.hints[0].direction == ""  # unknown direction dropped, hint kept
    assert len(feedback.warnings) == 4


def test_parse_task_update_feedback_coerces_concatenated_categories() -> None:
    # Models sometimes read the schema's "streamer|common" enum notation as a
    # template and emit "streamer|game_lore"; the leading segment is salvaged.
    body = json.dumps(
        {
            "knowledge_hints": [
                {"category": "streamer|game_lore", "entry": "星野灯"},
                {"category": "Common|梗", "entry": "原神"},
            ],
        },
        ensure_ascii=False,
    )

    feedback = parse_task_update_feedback(body, origin="window", chunk_id="0001")

    assert [(hint.category, hint.entry) for hint in feedback.hints] == [
        ("streamer", "星野灯"),
        ("common", "原神"),
    ]
    assert len(feedback.warnings) == 2


def test_parse_task_update_feedback_bad_json_degrades_to_empty() -> None:
    feedback = parse_task_update_feedback("not json {", origin="research")

    assert feedback.is_empty
    assert feedback.warnings


def test_remap_feedback_source_ids_restores_canonical_window_ids() -> None:
    body = _feedback_json(
        knowledge_hints=[
            {
                "category": "streamer",
                "entry": "星野灯",
                "source_ids": ["1", "2", "0", "-1", "99"],
            }
        ]
    )
    remapped = remap_feedback_source_ids(
        body,
        WindowIdMap(source_ids=("188", "189"), preceding_source_ids=("186", "187")),
    )

    parsed = json.loads(remapped)
    assert parsed["knowledge_hints"][0]["source_ids"] == ["188", "189"]


def test_remap_feedback_source_ids_leaves_malformed_json_for_parser() -> None:
    body = "not json {"

    assert (
        remap_feedback_source_ids(body, WindowIdMap(source_ids=("188",)))
        == body
    )


def test_aggregate_reads_artifacts_last_wins_and_scores(tmp_path) -> None:
    append_task_artifact(
        tmp_path,
        kind="correction_window_task_feedback",
        task_id="t",
        payload={"chunk_id": "0001", "feedback": _feedback_json()},
    )
    # Retry of the same window: last record wins.
    append_task_artifact(
        tmp_path,
        kind="correction_window_task_feedback",
        task_id="t",
        payload={
            "chunk_id": "0001",
            "feedback": _feedback_json(uncertainties=["retry版"]),
        },
    )
    append_task_artifact(
        tmp_path,
        kind="correction_window_task_feedback",
        task_id="t",
        payload={
            "chunk_id": "0002",
            "feedback": json.dumps(
                {
                    "knowledge_hints": [
                        {"category": "common", "entry": "原神", "direction": "new_entry"}
                    ]
                }
            ),
        },
    )
    append_task_artifact(
        tmp_path,
        kind="research_task_feedback",
        task_id="t",
        payload={"feedback": _feedback_json()},
    )

    aggregate = aggregate_task_update_feedback([tmp_path])

    assert aggregate.window_feedback["0001"].uncertainties == ("retry版",)
    assert aggregate.research_feedback is not None
    assert aggregate.merged_uncertainties() == ["retry版", "联动对象存疑"]
    scores = aggregate.hint_scores()
    # window ×1 + research ×2
    assert scores[("streamer", "星野灯")] == 3.0
    assert scores[("common", "原神")] == 1.0
    assert "星野灯" in aggregate.feedback_slice_text("0001")
    assert aggregate.research_slice_text()


def test_a_window_asked_again_whose_committed_answer_gave_no_feedback_has_none(tmp_path) -> None:
    for feedback in (json.dumps({"uncertainties": ["旧答案的"]}), ""):
        append_task_artifact(tmp_path, kind="correction_window_task_feedback", task_id="t",
                             payload={"chunk_id": "0001", "feedback": feedback, "retrieval_urls": ["https://x.example"]})

    aggregate = aggregate_task_update_feedback([tmp_path])

    assert "0001" not in aggregate.window_feedback and aggregate.is_empty


def test_retrieval_urls_backfill_from_ledger_not_from_model(tmp_path) -> None:
    """Report 2026-08-28 §2.3: the harness retrieval ledger's URLs ride the
    feedback artifact and surface on the aggregated TaskFeedback — extracted
    from the agent raw_response's normalized events, never from the model's
    self-reported text (which is exactly what went missing in the real run)."""

    from finesub.llm.knowledge.feedback import retrieval_urls_from_response

    agent_response = {
        "usage": {},
        "agent": {
            "capsule_id": "x",
            "events": [
                {"type": "tool_use", "operation": "search",
                 "urls": ["https://game8.jp/a", "https://gamewith.jp/b", "https://game8.jp/a"]},
                {"type": "message", "text": "no urls here"},
            ],
        },
    }
    urls = retrieval_urls_from_response(agent_response)
    assert urls == ("https://game8.jp/a", "https://gamewith.jp/b")
    # REST responses contribute nothing here
    assert retrieval_urls_from_response({"usage": {}}) == ()

    append_task_artifact(
        tmp_path,
        kind="research_task_feedback",
        task_id="t",
        payload={"feedback": _feedback_json(), "retrieval_urls": list(urls)},
    )
    aggregate = aggregate_task_update_feedback([tmp_path])
    assert aggregate.research_feedback is not None
    assert aggregate.research_feedback.retrieval_urls == urls
    assert aggregate.research_feedback.to_dict()["retrieval_urls"] == list(urls)


# ---------------------------------------------------------------------------
# entry selection / excerpt rendering


def _seed_knowledge(tmp_path) -> None:
    (tmp_path / "streamer").mkdir(parents=True, exist_ok=True)
    (tmp_path / "common").mkdir(parents=True, exist_ok=True)
    (tmp_path / "streamer" / "index.md").write_text(
        "- 星野灯 |  | 阿灯 | 虚拟主播\n", encoding="utf-8"
    )
    (tmp_path / "streamer" / "星野灯.md").write_text(
        "# 星野灯\n虚拟主播\n\n## 档案\n本名: 星野灯\n别名: 阿灯\n其他: 关西腔，喜欢恐怖游戏。\n\n"
        "## 元数据\n最近更新日期: 2026-08-01\n",
        encoding="utf-8",
    )


def test_select_kb_entries_merges_aliases_and_ranks(tmp_path) -> None:
    _seed_knowledge(tmp_path)
    window_hints = [
        KnowledgeHint(category="streamer", entry="阿灯"),
        KnowledgeHint(category="streamer", entry="星野灯"),
        KnowledgeHint(category="common", entry="新游戏X", direction="new_entry"),
    ]
    research_hints = [KnowledgeHint(category="common", entry="新游戏X")]

    selections = select_kb_entries(
        window_hints,
        knowledge_root=tmp_path,
        research_origins=research_hints,
        applied_entries=[("streamer", "星野灯")],
    )

    assert [(s.category, s.key) for s in selections] == [
        ("common", "新游戏X"),  # 1 + 2 = 3
        ("streamer", "星野灯"),  # 1 + 1 = 2 (alias merged)
    ]
    assert selections[0].exists is False
    assert selections[1].exists is True
    assert selections[1].applied is True
    assert set(selections[1].hint_names) == {"阿灯", "星野灯"}


def test_select_kb_entries_caps_count(tmp_path) -> None:
    hints = [
        KnowledgeHint(category="common", entry=f"条目{i}") for i in range(30)
    ]
    selections = select_kb_entries(hints, knowledge_root=tmp_path, max_entries=20)
    assert len(selections) == 20


def test_render_kb_entry_excerpt_annotates_states(tmp_path) -> None:
    _seed_knowledge(tmp_path)
    selections = select_kb_entries(
        [
            KnowledgeHint(category="streamer", entry="星野灯"),
            KnowledgeHint(category="common", entry="新游戏X"),
        ],
        knowledge_root=tmp_path,
        applied_entries=[("streamer", "星野灯")],
    )

    block, handles = render_kb_entry_excerpt(selections, tmp_path, count_tokens=_count)

    # Non-heading delimiter: the entry body's own #/## headings must stay the
    # only markdown headings inside the block.
    assert "--- streamer/星野灯 ---" in block.text
    assert "关西腔" in block.text
    assert "本任务前序块已更新" in block.text
    assert "--- common/新游戏X ---" in block.text
    assert "库中暂无" in block.text
    # prompt projection: every rendered node carries a handle bound to its version
    assert "<!-- @k1 -->" in block.text
    assert all(b["expected_valid_from_rev"] == 1 for b in handles.bindings())


# ---------------------------------------------------------------------------
# final rows (annotated.csv + final SRT) and the window_csv


def _annotated_text() -> str:
    return (
        "# type|position|duration|gap|corrected|translation|conf|char_count|spk|note\n"
        "sub|1,2|3.5|16.5|Hello there|你好啊|high|3|s0|\n"
        "insert|30.0,2.0|2.0|7.5|Missed line|漏掉的一句|median|5||插轴\n"
        "sub|4|1.0|0.0|Bye|再见|high|2|s0+s1|\n"
    )


def _final_srt_text() -> str:
    return render_srt(
        [
            SrtSegment(index=1, start=10.0, end=13.5, text="你好啊！"),
            SrtSegment(index=2, start=30.0, end=32.5, text="漏掉的一句"),
            SrtSegment(index=3, start=40.0, end=41.0, text="再见"),
        ]
    )


def test_build_final_rows_overlays_srt_timing_and_translation() -> None:
    rows = build_final_rows(_annotated_text(), _final_srt_text())

    assert rows[0].source_ids == ("1", "2")
    assert rows[0].translation == "你好啊！"  # postprocessed text wins
    assert rows[0].corrected == "Hello there"  # corrected NOT overlaid
    assert rows[0].start == 10.0 and rows[0].end == 13.5
    assert rows[1].is_insert and rows[1].source_ids == ()


def test_build_final_rows_keeps_a_hidden_media_row_timed_from_its_sources() -> None:
    """A style that hides the background media's lines left them out of the SRT, not out of annotated.csv:
    the knowledge update still sees them (`media`), timed from the stable lines they cover."""
    annotated = _annotated_text().replace("sub|4|1.0|0.0|Bye|再见", "media|4|1.0|0.0|Bye|再见")
    srt = render_srt([SrtSegment(index=1, start=10.0, end=13.5, text="你好啊！"),
                      SrtSegment(index=2, start=30.0, end=32.5, text="漏掉的一句")])
    rows = build_final_rows(annotated, srt, [SubtitleSegment("4", 40.0, 41.0, "Bye")])
    assert [row.kind for row in rows] == ["sub", "insert", "media"]
    assert (rows[2].start, rows[2].end, rows[2].translation) == (40.0, 41.0, "再见")
    group = WindowGroup("0001", final_rows=rows, raw_segments=[SubtitleSegment("4", 40.0, 41.0, "Bye")])
    assert render_window_csv(window_rows(group)).strip().splitlines()[-1].startswith("media|4|40.0|41.0|Bye|")
    shown = build_final_rows(annotated, _final_srt_text())
    assert shown[2].kind == "media" and shown[2].translation == "再见"


def test_build_final_rows_rejects_count_mismatch() -> None:
    srt = render_srt([SrtSegment(index=1, start=0.0, end=1.0, text="只有一行")])
    with pytest.raises(ValueError, match="row count"):
        build_final_rows(_annotated_text(), srt)


def test_window_csv_puts_each_rows_raw_beside_its_product_and_dropped_sources_as_discard_rows() -> None:
    """One block: a final row carries its sources' ASR text, a merged row each source's opened by its id; a
    source no row covers is a `discard` row at its own time; no duration, gap or weighted length (P446)."""
    final_rows = build_final_rows(_annotated_text(), _final_srt_text())
    group = WindowGroup(
        chunk_id="0001",
        final_rows=final_rows,
        raw_segments=[
            SubtitleSegment("1", 10.0, 11.5, "Hello"),
            SubtitleSegment("2", 11.5, 13.5, "the|re"),
            SubtitleSegment("3", 20.0, 21.0, "uh"),
            SubtitleSegment("4", 40.0, 41.0, "By"),
        ],
    )
    lines = render_window_csv(window_rows(group, heard={"4"})).strip().splitlines()
    assert lines == [
        "# type|position|start|end|raw|corrected|translation|conf|note",
        "sub|1,2|10.0|13.5|⟦1⟧Hello⟦2⟧the｜re|Hello there|你好啊！|high|",
        "discard|3|20.0|21.0|uh||||",
        "insert|30.0,2.5|30.0|32.5||Missed line|漏掉的一句|median|插轴",
        f"sub|4|40.0|41.0|{HEARD_MARK}By|Bye|再见|high|",
    ]


def test_window_materials_text_for_evidence_splits_raw_from_product() -> None:
    rows = (
        WindowRow("sub", "1", 0.0, 1.0, "残表", corrected="散兵", translation="散兵", note="改名"),
        WindowRow("discard", "2", 1.0, 2.0, "えーと"),
        WindowRow("insert", "2.0,1.0", 2.0, 3.0, "", corrected="补", translation=""),
    )
    window = WindowMaterials(chunk_id="0001", start=0.0, end=3.0, context_slice="", feedback_slice="", rows=rows)
    assert window.raw_text == "残表\nえーと"
    assert window.product_text == "散兵\n散兵\n改名\n补"
    assert window.pack_text().count("<window_csv>") == 1 and "<raw_csv>" not in window.pack_text()


# ---------------------------------------------------------------------------
# window grouping (stitch ownership)


def _segments(count: int, *, step: float = 10.0) -> list[SubtitleSegment]:
    return [
        SubtitleSegment(
            id=str(i + 1), start=i * step, end=i * step + 5.0, text=f"line {i + 1}"
        )
        for i in range(count)
    ]


def _sub_row(ids: tuple[str, ...], start: float, end: float) -> FinalRow:
    return FinalRow(
        kind="sub",
        source_ids=ids,
        corrected="c",
        translation="t",
        conf=None,
        note="",
        start=start,
        end=end,
    )


def test_group_rows_by_window_owns_overlap_by_first_window() -> None:
    segments = _segments(6)
    windows = [
        ExecutedWindow(chunk_id="0001", source_ids=("1", "2", "3", "4")),
        ExecutedWindow(chunk_id="0002", source_ids=("3", "4", "5", "6")),
    ]
    rows = [
        _sub_row(("1", "2"), 0.0, 15.0),
        _sub_row(("3",), 20.0, 25.0),
        _sub_row(("4", "5"), 30.0, 45.0),
        _sub_row(("6",), 50.0, 55.0),
    ]

    groups = group_rows_by_window(rows, windows, segments)

    assert [g.chunk_id for g in groups] == ["0001", "0002"]
    # Overlap ids 3/4 belong to window 0001, whose core they are; the row across the cut goes with its first id.
    assert [row.source_ids for row in groups[0].final_rows] == [("1", "2"), ("3",), ("4", "5")]
    assert [row.source_ids for row in groups[1].final_rows] == [("6",)]
    # Raw rows follow their final rows: no id rendered twice.
    ids_0 = [seg.id for seg in groups[0].raw_segments]
    ids_1 = [seg.id for seg in groups[1].raw_segments]
    assert ids_0 == ["1", "2", "3", "4", "5"]
    assert ids_1 == ["6"]
    assert not set(ids_0) & set(ids_1)


def test_group_rows_keeps_straddling_row_whole_and_surfaces_dropped_ids() -> None:
    segments = _segments(6)
    windows = [
        ExecutedWindow(chunk_id="0001", source_ids=("1", "2", "3", "4")),
        ExecutedWindow(chunk_id="0002", source_ids=("3", "4", "5", "6")),
    ]
    rows = [
        # A row merged across the cut: first id owned by 0001, second by 0002.
        _sub_row(("4", "5"), 30.0, 45.0),
        _sub_row(("6",), 50.0, 55.0),
        # ids 1-3 dropped by the model -> raw only.
    ]

    groups = group_rows_by_window(rows, windows, segments)

    group_by_id = {g.chunk_id: g for g in groups}
    assert [row.source_ids for row in group_by_id["0001"].final_rows] == [("4", "5")]
    # The row across the cut pulls raw id 5 into 0001's pack; dropped ids 1-3 surface in their owner's pack.
    assert [seg.id for seg in group_by_id["0001"].raw_segments] == ["1", "2", "3", "4", "5"]
    assert [seg.id for seg in group_by_id["0002"].raw_segments] == ["6"]


def test_group_rows_assigns_inserts_by_time_and_falls_back_without_windows() -> None:
    segments = _segments(4)
    insert = FinalRow(
        kind="insert",
        source_ids=(),
        corrected="x",
        translation="x",
        conf=None,
        note="",
        start=12.0,
        end=13.0,
    )
    rows = [_sub_row(("1", "2"), 0.0, 15.0), insert, _sub_row(("3", "4"), 20.0, 35.0)]

    groups = group_rows_by_window(rows, [], segments)

    assert len(groups) == 1 and groups[0].chunk_id == "all"
    assert len(groups[0].final_rows) == 3

    windows = [
        ExecutedWindow(chunk_id="0001", source_ids=("1", "2")),
        ExecutedWindow(chunk_id="0002", source_ids=("3", "4")),
    ]
    groups = group_rows_by_window(rows, windows, segments)
    group_by_id = {g.chunk_id: g for g in groups}
    assert any(row.is_insert for row in group_by_id["0001"].final_rows)
    assert not any(row.is_insert for row in group_by_id["0002"].final_rows)


def test_load_executed_windows_orders_and_dedupes(tmp_path) -> None:
    append_task_artifact(
        tmp_path,
        kind="correction_window_response",
        task_id="t",
        payload={
            "chunk_id": "0001",
            "validation_ok": True,
            "output_limited": False,
            "window": {"source_ids": ["1", "2"]},
        },
    )
    # Failed attempt: ignored.
    append_task_artifact(
        tmp_path,
        kind="correction_window_response",
        task_id="t",
        payload={
            "chunk_id": "0002",
            "validation_ok": False,
            "output_limited": False,
            "window": {"source_ids": ["2", "3"]},
        },
    )
    append_task_artifact(
        tmp_path,
        kind="correction_window_cached",
        task_id="t",
        payload={"chunk_id": "0001", "source_ids": ["1", "2"]},
    )
    append_task_artifact(
        tmp_path,
        kind="correction_window_response",
        task_id="t",
        payload={
            "chunk_id": "0002",
            "validation_ok": True,
            "output_limited": False,
            "window": {"source_ids": ["2", "3"]},
        },
    )

    windows = load_executed_windows([tmp_path])

    assert [(w.chunk_id, w.source_ids) for w in windows] == [
        ("0001", ("1", "2")),
        ("0002", ("2", "3")),
    ]


# ---------------------------------------------------------------------------
# refined_csv


def test_load_refined_segments_resorts_by_time() -> None:
    text = render_srt(
        [
            SrtSegment(index=5, start=20.0, end=22.0, text="后面"),
            SrtSegment(index=1, start=1.0, end=3.0, text="前面"),
        ],
        reindex=False,
    )

    segments = load_refined_segments(text)

    assert [seg.text for seg in segments] == ["前面", "后面"]


def test_split_refined_by_window_assigns_by_overlap_then_nearest() -> None:
    segments = _segments(4)
    windows = [
        ExecutedWindow(chunk_id="0001", source_ids=("1", "2")),
        ExecutedWindow(chunk_id="0002", source_ids=("3", "4")),
    ]
    rows = [_sub_row(("1", "2"), 0.0, 15.0), _sub_row(("3", "4"), 20.0, 35.0)]
    groups = group_rows_by_window(rows, windows, segments)
    refined = [
        SrtSegment(index=1, start=2.0, end=4.0, text="第一窗"),
        # Straddles both, overlaps window 2 more.
        SrtSegment(index=2, start=14.0, end=30.0, text="偏后"),
        # Outside every range: nearest is window 2.
        SrtSegment(index=3, start=100.0, end=101.0, text="远处注释"),
    ]

    assignment = split_refined_by_window(refined, groups)

    assert [seg.text for seg in assignment["0001"]] == ["第一窗"]
    assert [seg.text for seg in assignment["0002"]] == ["偏后", "远处注释"]


def test_render_refined_csv_uses_start_end_columns() -> None:
    text = render_refined_csv([SrtSegment(index=1, start=1.25, end=3.0, text="a|b")])
    assert text.splitlines()[0] == "# start|end|text"
    assert text.splitlines()[1] == "1.2|3.0|a｜b"


# ---------------------------------------------------------------------------
# chunk planning


def _materials(chunk_id: str, csv_chars: int) -> WindowMaterials:
    return WindowMaterials(
        chunk_id=chunk_id,
        start=0.0,
        end=1.0,
        context_slice="",
        feedback_slice="",
        rows=(),
        refined_csv="■" * csv_chars,
    )


def _count_x(text: str) -> int:
    """Counts the filler alone: the pack's headers would otherwise count too."""
    return text.count("■")


def test_plan_knowledge_chunks_cuts_on_window_boundaries() -> None:
    windows = [_materials("0001", 60), _materials("0002", 60), _materials("0003", 10)]

    chunks = plan_knowledge_chunks(windows, count_tokens=_count_x, token_budget=100)

    assert [chunk.window_ids for chunk in chunks] == [("0001",), ("0002", "0003")]
    assert chunks[0].material_tokens == 60
    assert chunks[1].material_tokens == 70


def test_a_chunk_counts_what_travels_with_its_windows_not_only_their_csv() -> None:
    windows = [replace(_materials("0001", 30), feedback_slice="■" * 40), _materials("0002", 40)]

    chunks = plan_knowledge_chunks(windows, count_tokens=_count_x, token_budget=100)

    assert [chunk.window_ids for chunk in chunks] == [("0001",), ("0002",)], "70 + 40 is over 100; the CSVs alone are not"


def test_plan_knowledge_chunks_oversized_window_gets_own_chunk() -> None:
    windows = [_materials("0001", 500), _materials("0002", 10)]

    chunks = plan_knowledge_chunks(windows, count_tokens=_count_x, token_budget=100)

    assert [chunk.window_ids for chunk in chunks] == [("0001",), ("0002",)]


# ---------------------------------------------------------------------------
# end-to-end material assembly


def _write_task_fixture(tmp_path, *, with_refined: bool):
    stable = tmp_path / "x-stable.json"
    stable.write_text(
        json.dumps(
            {
                "segments": [
                    {"id": "1", "start": 10.0, "end": 13.0, "text": "hello"},
                    {"id": "2", "start": 14.0, "end": 16.0, "text": "there"},
                    {"id": "3", "start": 40.0, "end": 41.0, "text": "bye"},
                ]
            }
        ),
        encoding="utf-8",
    )
    annotated = tmp_path / "x-annotated.csv"
    annotated.write_text(
        "# type|position|duration|gap|corrected|translation|conf|char_count|spk|note\n"
        "sub|1,2|3.5|0.0|Hello there|你好啊|8|3||\n"
        "insert|30.0,2.0|2.0|0.0|Missed line|漏掉的一句|5|5||插轴\n"
        "sub|3|1.0|0.0|Bye|再见||2||\n",
        encoding="utf-8",
    )
    final_srt = tmp_path / "x.srt"
    final_srt.write_text(_final_srt_text(), encoding="utf-8")
    context = tmp_path / "x-research-context.json"
    context.write_text(
        json.dumps(
            {
                "context_pack": {
                    "general_context": {"global_summary": "整体摘要"},
                    "window_contexts": [
                        {
                            "window_id": "0001",
                            "first_source_id": "1",
                            "last_source_id": "2",
                            "context": "第一窗背景",
                        },
                        {
                            "window_id": "0002",
                            "first_source_id": "2",
                            "last_source_id": "3",
                            "context": "第二窗背景",
                        },
                    ],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    artifact_dir = tmp_path / "x.llm-artifacts"
    for chunk_id, ids in (("0001", ["1", "2"]), ("0002", ["2", "3"])):
        append_task_artifact(
            artifact_dir,
            kind="correction_window_response",
            task_id="t",
            payload={
                "chunk_id": chunk_id,
                "validation_ok": True,
                "output_limited": False,
                "window": {"source_ids": ids},
            },
        )
    append_task_artifact(
        artifact_dir,
        kind="correction_window_task_feedback",
        task_id="t",
        payload={"chunk_id": "0001", "feedback": _feedback_json()},
    )
    append_task_artifact(
        artifact_dir,
        kind="research_task_feedback",
        task_id="t",
        payload={"feedback": _feedback_json()},
    )
    refined = None
    if with_refined:
        refined = tmp_path / "refined.srt"
        refined.write_text(
            render_srt(
                [
                    SrtSegment(index=2, start=40.0, end=41.0, text="拜拜"),
                    SrtSegment(index=1, start=10.0, end=13.0, text="你好呀"),
                ],
                reindex=False,
            ),
            encoding="utf-8",
        )
    return stable, annotated, final_srt, context, artifact_dir, refined


def test_build_knowledge_materials_artifacts_only(tmp_path) -> None:
    stable, annotated, final_srt, context, artifact_dir, _ = _write_task_fixture(
        tmp_path, with_refined=False
    )

    materials = build_knowledge_materials(
        stable_json=stable,
        annotated_csv=annotated,
        final_srt=final_srt,
        research_context=context,
        artifact_dirs=[artifact_dir],
    )

    assert materials.mode == MODE_ARTIFACTS_ONLY
    assert materials.window_count == 2
    assert not materials.warnings
    pack = materials.windows[0].pack_text()
    assert "--- window 0001" in pack
    assert "<context_slice>\n第一窗背景" in pack
    assert "星野灯" in pack  # feedback slice
    assert "<window_csv>" in pack and "<raw_csv>" not in pack and "<final_csv>" not in pack
    assert "<refined_csv>" not in pack
    assert "整体摘要" in materials.general_context


def test_build_knowledge_materials_refined_mode(tmp_path) -> None:
    stable, annotated, final_srt, context, artifact_dir, refined = _write_task_fixture(
        tmp_path, with_refined=True
    )

    materials = build_knowledge_materials(
        stable_json=stable,
        annotated_csv=annotated,
        final_srt=final_srt,
        research_context=context,
        artifact_dirs=[artifact_dir],
        refined_srt=refined,
    )

    assert materials.mode == MODE_REFINED_ALIGNED
    pack = "\n".join(window.pack_text() for window in materials.windows)
    assert "<refined_csv>" in pack
    assert "你好呀" in pack and "拜拜" in pack


def test_build_knowledge_materials_degrades_without_artifacts(tmp_path) -> None:
    stable, annotated, final_srt, context, _, _ = _write_task_fixture(
        tmp_path, with_refined=False
    )

    materials = build_knowledge_materials(
        stable_json=stable,
        annotated_csv=annotated,
        final_srt=final_srt,
        research_context=context,
        artifact_dirs=[tmp_path / "missing-artifacts"],
    )

    assert materials.window_count == 1
    assert materials.windows[0].chunk_id == "all"
    assert any("fallback window" in warning for warning in materials.warnings)
    assert any("task_update_feedback" in warning for warning in materials.warnings)
