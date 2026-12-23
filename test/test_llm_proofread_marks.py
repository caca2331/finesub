"""Pass 3's marks (`stages/proofread/marks.py`): which rows the script marks, what a marked window is asked, what its
reply may join, and how joined rows go back into the products."""

from __future__ import annotations

import json

import pytest

from finesub.llm.agent.agent_validators import build_validator
from finesub.llm.output_protocol import KIND_MEDIA, TranslatedCsvSegment
from finesub.llm.stages.proofread import answers, marks, prompt
from finesub.llm.stages.proofread import run as proofread_run

from .test_llm_proofread import PROFILE, FakeClient, windows

LIMITS = marks.Limits(7, 36)


def row(ids, start, end, translation="译文", **fields):
    return TranslatedCsvSegment(tuple(ids.split()), start, end, f"原{ids[0]}", translation, **fields)


def test_a_mark_needs_one_person_carrying_on_over_next_to_no_pause():
    rows = [row("1", 0, 2), row("2 3", 2.1, 4), row("4", 4.5, 5), row("5", 5.1, 6), row("6", 6.1, 9.2),
            row("7", 9.3, 14), row("8", 14, 15, "字" * 35), row("9", 15, 16, kind=KIND_MEDIA)]
    carries_on = {"2": "1", "4": "3", "6": "5", "7": "6", "8": "7", "9": "8"}
    assert marks.break_marks(rows, carries_on, LIMITS) == [
        "", marks.MERGE,
        "",  # half a second of pause
        "",  # pass 1 did not hear one person carrying on
        marks.MERGE,
        marks.MOVE,  # 7.9 s together
        marks.MOVE,  # 37 characters
        "",  # not a plain subtitle
    ]
    # the line pass 1 joined it to is not the row above any more
    assert marks.break_marks([rows[0], rows[2]], {"4": "3"}, LIMITS) == ["", ""]


def test_the_first_row_of_a_window_is_never_marked():
    """Pass 2 may join across a window's edge, which leaves a pair's two rows in two windows."""
    rows = [row("1", 0, 2), row("2", 2, 4), row("3", 4, 6)]
    assert marks.break_marks(rows, {"2": "1", "3": "2"}, LIMITS) == ["", marks.MERGE, marks.MERGE]
    assert marks.break_marks(rows, {"2": "1", "3": "2"}, LIMITS, {0, 1}) == ["", "", marks.MERGE]


def test_a_window_without_marks_is_asked_as_before_and_one_with_marks_names_only_its_kinds():
    plain = prompt.system_prompt()
    assert "标记" not in plain and "（1–6）" in plain and "不改字幕的划分。" in plain
    both = prompt.system_prompt(frozenset({marks.MERGE, marks.MOVE}), LIMITS)
    assert "标着「可并」或「可挪」的行" in both and "不超过 7 秒" in both and "不超过 36 字" in both and "（1–7）" in both
    moves = prompt.system_prompt(frozenset({marks.MOVE}), LIMITS)
    assert "可并" not in moves and "12,13" not in moves and "不合并、不拆开、不删行" in moves and "「可挪」的行" in moves
    assert "\n30,31|" not in moves and "\n40|7|" in moves
    line = prompt.Line(2.0, "a", "a", "译", mark=marks.MERGE)
    assert prompt.line_cells(3, line, marked=True).startswith("3|可并|2.0|") and prompt.line_cells(3, line).startswith("3|2.0|")


RULES = marks.MergeRules(frozenset({2, 3, 5}), ((0, 2), (2, 4), (4, 6), (6, 7), (7, 13.5)), LIMITS)


def test_a_reply_may_join_marked_rows():
    text = "<proofread>\n1,2,3|7|=|并好的一句|切开了\n4，5|7|改|并好|理由\n</proofread>"
    with pytest.raises(answers.AnswerError, match="从头到尾 7.5 秒"):
        answers.parse_changes(text, 5, RULES)
    found = answers.parse_changes(text.replace("4，5|7|改|并好", "4|7|=|挪过"), 5, RULES)
    assert [(c.position, c.through, c.corrected) for c in found] == [(1, 3, "="), (4, None, "=")]


@pytest.mark.parametrize("body, reason", [
    ("3,4|7|=|并|x", "第 4 行没标「可并」"),
    ("1,3|7|=|并|x", "序号要连着"),
    ("2,1|7|=|并|x", "序号要连着"),
    ("1,2|7|=|=|x", "译文要写出并好的整句"),
    ("1,2|7|=|" + "字" * 37 + "|x", "37 字，超过上限"),
    ("1,2|7|=|并|x\n2|2|=|短|x", "序号 2 写了两次"),
    ("5,6|7|=|并|x", "序号不在 1–5 里"),
    ("1|8|=|改|x", "类别不是 1–7"),
])
def test_a_join_outside_the_rules_is_refused_the_same_way_on_both_paths(body, reason):
    text = f"<proofread>\n{body}\n</proofread>"
    with pytest.raises(answers.AnswerError, match=reason):
        answers.parse_changes(text, 5, RULES)
    params = json.loads(json.dumps({"count": 5, "rules": RULES.to_params()}))
    refused = build_validator("proofread-window", {"metadata": {"validator": params}})(text, {})
    assert refused.status != "accepted" and reason in " ".join(refused.errors)


def test_without_marks_a_reply_may_join_nothing():
    for body, reason in (("1,2|1|=|并|x", "序号不在"), ("1|7|=|改|x", "类别不是 1–6")):
        with pytest.raises(answers.AnswerError, match=reason):
            answers.parse_changes(f"<proofread>\n{body}\n</proofread>", 5)


def proofread(tmp_path, client, segments, marked, **options):
    lines = proofread_run.lines_of(segments, [1.0] * len(segments), {}, marked)
    return proofread_run.run_proofread(
        segments, lines, prompt.windows_of([s.source_ids for s in segments], windows([1, 2, 3], [4, 5])),
        inputs=proofread_run.ProofreadInputs("clip", None, prompt.style_text("", "")), client=client, limits=LIMITS,
        profile=PROFILE, artifact_dir=tmp_path, task_id="t", warn=lambda message: None, **options)


def test_joined_rows_become_one_over_their_sources(tmp_path):
    segments = [row("1", 0, 1, "甲"), row("2", 1, 2, "从外地来的", conf="high", note="并过"),
                row("3", 2, 3, "观众", conf="low", note="听不清"), row("4", 5, 6, "乙"), row("5", 8, 9, "丙")]

    def answer(user, messages):
        return "<proofread>\n2,3|7|=|从外地来的观众|切开了\n</proofread>" if "|从外地来的|" in user else \
            "<proofread>\n2|2|=|丁|短\n</proofread>"

    client = FakeClient(answer)
    result = proofread(tmp_path, client, segments, ["", "", marks.MERGE, "", ""])
    assert result.status == "done" and len(result.segments) == 5 and result.segments[2] is None
    assert result.segments[1] == TranslatedCsvSegment(("2", "3"), 1, 3, "原2原3", "从外地来的观众", conf="low",
                                                      note="并过；听不清")
    assert result.segments[4].translation == "丁", "the next window's rows are still its own"
    assert result.changes[0] == {"row": 2, "window": "0001", "source_ids": ["2", "3"], "category": 7, "why": "切开了",
                                 "joined": 2, "translation": ["从外地来的 / 观众", "从外地来的观众"]}
    asked = {call["messages"][0]["content"].count("标记") > 0: call["validator_spec"]["params"] for call in client.calls}
    assert "rules" not in asked[False] and asked[True]["rules"]["mergeable"] == [3]
    # kept answers are read back joined
    again = proofread(tmp_path, FakeClient(fail=AssertionError("asked again")), segments, ["", "", marks.MERGE, "", ""])
    assert again.segments == result.segments and again.reused == 2


def test_a_line_without_a_mark_keeps_the_digest_it_had():
    line = prompt.Line(2.0, "a", "a", "译")
    assert "mark" not in proofread_run._line_fields(line)
    assert proofread_run._line_fields(prompt.Line(2.0, "a", "a", "译", mark=marks.MOVE))["mark"] == marks.MOVE
    # written before there were marks: answers kept then are read back now
    window, = prompt.windows_of([("1",)], windows([1]))
    inputs = proofread_run.ProofreadInputs("clip", None, "风格")
    assert proofread_run._input_digest(window, [line], inputs) == "0a829819e44c3476"


def test_three_passes_write_the_joined_row_into_the_products(tmp_path, monkeypatch):
    from finesub.llm.chunking import load_segments_from_stable_json
    from finesub.llm.client import LLMCallResult
    from finesub.llm.grouping import pass2_windows
    from finesub.llm.prompt_constants import Thresholds
    from finesub.llm.routing.config import LLMRole
    from finesub.llm.stages.correction import execute_correction_windows

    from .conftest import setattr_correction
    from .support.fakes import FakeTokenCounter
    from .support.speaker_turns import grouped_reply, window_of

    stable = tmp_path / "clip-stable.json"
    stable.write_text(json.dumps({"metadata": {}, "segments": [
        {"id": str(n), "start": n * 2.0, "end": n * 2.0 + 1.9, "text": text}
        for n, text in enumerate(("遠くから来た", "観客で", "いっぱい"), 1)]}), encoding="utf-8")
    segments = load_segments_from_stable_json(stable)
    grouped, grouping = pass2_windows([window_of(segments)], segments, {"2": "may_join"}, frozenset(), different=lambda a, b: False,
                                      thresholds=Thresholds.at(1.0))
    seen = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, role, messages, **kwargs):
            if callable(messages):
                messages = messages("capableC")
            if messages[0]["content"].startswith("你在校对"):
                seen.append(messages)
                content = "<proofread>\n1,2|7|=|远道而来的观众|切开了\n</proofread>"
            else:
                content = grouped_reply("sub|1|遠くから来た|远道而来的|high|", "sub|2|観客で|观众|high|",
                                        "sub|3|いっぱい|挤满了|high|")
            return LLMCallResult(content=content, role=LLMRole.AUDIO_MULTIMODAL, model="fake", fallback_used=False,
                                 raw_response={"candidates": [{"finishReason": "STOP"}]})

    setattr_correction(monkeypatch, "RoleClient", Client)
    result = execute_correction_windows(
        stable_json=stable, output_path=tmp_path / "out.srt", token_counter=FakeTokenCounter(), profile=PROFILE,
        windows_override=grouped, grouping=grouping, length_scale=1.0, max_retries_per_window=0,
        max_replacements_per_window=0, task_artifact_dir=tmp_path / "art", proofread=True, proofread_title="clip")
    assert [line.split("|")[1] for line in seen[0][1]["content"].splitlines() if line[:2] in ("1|", "2|", "3|")] == \
        ["", "可并", ""]
    text = result.read_text(encoding="utf-8")
    assert "远道而来的观众" in text and "挤满了" in text and text.count("-->") == 2
    assert "|1,2|" in (tmp_path / "out-annotated.csv").read_text(encoding="utf-8")
