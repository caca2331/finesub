"""The gates of `agent-tasks/quality-compare/` hold, and no committed report has gone round them.

A comparison keeps its gate files in `explore/<name>/gate/` and names its report there. Once that report is in the
tree, its tables must be the ones the gate files give and every gate must pass; only the run records, which stay in
the main checkout's `data/`, are left unopened. The task is stripped from the public tree, where all of this skips.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "agent-tasks" / "quality-compare" / "scripts" / "gate.py"

pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="maintainer-only task, not in the public tree")

if SCRIPT.is_file():
    spec = importlib.util.spec_from_file_location("quality_compare_gate", SCRIPT)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

THOUGHT = "这一条停在「所以」，读起来自然，保留。"


def cell(stage: str, arm: str, length: str) -> Dict[str, Any]:
    return {"id": f"{stage}-{length}-{arm}", "stage": stage, "at": {"prompt": arm, "窗长": length}, "pass": 1, "reader": "读者"}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A finished comparison: the new arm R breaks place p1 in long windows only."""
    data = tmp_path / "data"
    data.mkdir()
    lines = [{"type": "message", "content": "题面：所以前后要读得通"}, {"type": "reasoning", "rawContent": [{"text": THOUGHT}]}]
    (data / "run.jsonl").write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in lines), encoding="utf-8")
    out = tmp_path / "gate"
    out.mkdir()
    gate.save(out / "gate.json", {
        "data": str(data), "report": "docs/reports/r.md",
        "factors": {"prompt": ["B", "R"], "窗长": ["短", "长"]}, "arm": "prompt", "baseline": "B", "production": {"窗长": "长"},
        "cells": [cell("smoke", "B", "长"), cell("smoke", "R", "长"),
                  *(cell("full", arm, length) for arm in "BR" for length in ("短", "长"))],
        "gaps": [], "owner": {item: "好（2026-12-22）" for item in gate.OWNER_ITEMS},
        "ruler_check": [{"place": "p0", "cell": f"smoke-长-{arm}", "you": 0, "why": "通顺"} for arm in "BR"],
        "instructions": [{"text": "逐对检查", "arm": "R", "checks": [
            {"cell": "smoke-长-R", "record": "run.jsonl", "quote": THOUGHT, "done": "yes"}]}],
        "usage": [{"model": "m", "smoke_calls": 2, "smoke_tokens": 60, "full_calls": 10, "left": 300}],
        "explanations": [{"claim": "长窗做不到", "test": "同一处短窗里好", "holds": "成立"},
                         {"claim": "素材偏", "test": "没有别的素材", "holds": "没排除"}],
    })
    place = {"material": "甲", "where": "10 s", "text": "所以／", "seen": False}
    gate.save(out / "places.smoke.json", [{"id": "p0", **place, "seen": True, "results": {"smoke-长-B": 0, "smoke-长-R": 0}}])
    gate.save(out / "places.full.json", [
        {"id": "p1", **place, "results": {"full-短-B": 1, "full-短-R": 0, "full-长-B": 0, "full-长-R": 1}},
        {"id": "p2", **place, "results": {"full-短-B": 0, "full-短-R": 0, "full-长-B": 0, "full-长-R": 0}}])
    gate.check_report(gate.load(out / "gate.json"), out)
    fill(out, record="run.jsonl", quote="读起来自然，保留", cause="判错", why="规则点名了这种断法")
    return out


def fill(folder: Path, **values: Any) -> None:
    rows = gate.load(folder / "diagnosis.full.json")
    gate.save(folder / "diagnosis.full.json", [{**row, **values} for row in rows])


def change(folder: Path, **values: Any) -> None:
    gate.save(folder / "gate.json", {**gate.load(folder / "gate.json"), **values})


def problems(folder: Path) -> str:
    return "\n".join(gate.check_report(gate.load(folder / "gate.json"), folder)[0])


def test_a_finished_comparison_passes_and_its_tables_say_what_only_length_changed(folder: Path) -> None:
    found, text = gate.check_report(gate.load(folder / "gate.json"), folder)
    assert found == []
    assert "| 窗长 | R | 短 → 长 | 2 | 0 → 1 | 1 | 0 |" in text
    assert "噪声未量" in text
    assert gate.load(folder / "diagnosis.full.json")[0]["kind"] == "新弄坏"


@pytest.mark.parametrize("values, said", [
    ({"quote": ""}, "没填 quote"),
    ({"quote": "题面：所以前后要读得通"}, "不是模型写的原文"),
    ({"quote": "", "silent": ["自然"]}, "思考里有"),
    ({"record": "C:/Users/x/.codebuddy/run.jsonl"}, "先把记录拷进去"),
    ({"cause": "随机"}, "没有哪一遍是好的"),
    ({"cause": "不知道"}, "cause 要是"),
    ({"why": ""}, "why 没填"),
])
def test_a_diagnosis_without_its_evidence_is_refused(folder: Path, values: Dict[str, Any], said: str) -> None:
    fill(folder, **values)
    assert said in problems(folder)


def test_a_place_the_model_never_mentions_is_accepted_with_the_words_searched(folder: Path) -> None:
    fill(folder, quote="", silent=["／", "終わり"], cause="没注意到")
    assert problems(folder) == ""


def test_encrypted_reasoning_is_not_thinking_one_can_search(tmp_path: Path) -> None:
    record = tmp_path / "codex.jsonl"
    record.write_text(json.dumps({"payload": {"type": "reasoning", "summary": [], "encrypted_content": "gAAAAAB"}}), encoding="utf-8")
    assert gate.record_text(record)[1] is False


def test_an_extra_pass_of_the_baseline_is_not_counted_as_a_difference(folder: Path) -> None:
    held = gate.load(folder / "gate.json")
    extra = {**next(c for c in held["cells"] if c["id"] == "full-长-B"), "id": "again", "pass": 2}
    place = {"results": {"full-长-B": 0, "full-长-R": 0, "again": 1}}
    at = [gate.frozen({"prompt": arm, "窗长": "长"}) for arm in "BR"]
    assert gate.paired([*held["cells"], extra], place, *at) == [0, 0]


def test_a_request_setting_is_not_thinking(tmp_path: Path) -> None:
    record = tmp_path / "call.json"
    record.write_text(json.dumps({"reasoning": {"effort": "high", "summary": "auto"}, "thinking": {"type": "enabled"}}), encoding="utf-8")
    assert gate.record_text(record)[1] is False


def test_every_window_checked_in_one_cell_counts(folder: Path) -> None:
    item = gate.load(folder / "gate.json")["instructions"][0]
    done = item["checks"][0]
    change(folder, instructions=[{**item, "checks": [{**done, "done": "no"}, done]}])
    assert "没有照做完" in problems(folder)
    change(folder, instructions=[{**item, "checks": [done, {"cell": done["cell"], "done": "n/a"}]}])
    assert problems(folder) == ""


def test_a_small_comparison_needs_no_smoke_but_still_a_diagnosis(folder: Path) -> None:
    held = gate.load(folder / "gate.json")
    change(folder, small="换不换措辞", cells=[c for c in held["cells"] if c["stage"] == "full"], ruler_check=[],
           instructions=None, usage=[], explanations=[])
    (folder / "places.smoke.json").unlink()
    assert problems(folder) == ""
    fill(folder, cause="")
    assert "cause 要是" in problems(folder)
    change(folder, owner={})
    assert "owner.质量口径" in problems(folder)


def test_a_cell_that_did_not_run_must_say_what_can_no_longer_be_said(folder: Path) -> None:
    places = gate.load(folder / "places.full.json")
    places[0]["results"]["full-长-B"] = None
    gate.save(folder / "places.full.json", places)
    assert "两臂输入相同" in problems(folder)
    for place in places:
        place["results"]["full-长-B"] = None
    gate.save(folder / "places.full.json", places)
    assert "full-长-B 没有任何读数" in problems(folder)
    cells = gate.load(folder / "gate.json")["cells"]
    change(folder, cells=[{**c, "dropped": "额度用完"} if c["id"] == "full-长-B" else c for c in cells])
    assert "空格 B、长" in problems(folder)
    change(folder, gaps=[{"at": {"prompt": "B", "窗长": "长"}, "means": "分不清长窗上是不是新规则弄坏的"}])
    assert problems(folder) == ""


def test_the_smoke_needs_each_arm_at_production_shape_the_rule_carried_out_and_quota(folder: Path) -> None:
    cells = gate.load(folder / "gate.json")["cells"]
    change(folder, cells=[c for c in cells if c["id"] != "smoke-长-R"])
    assert "冒烟缺一格：长、R" in problems(folder)
    change(folder, cells=cells)
    instructions = gate.load(folder / "gate.json")["instructions"]
    instructions[0]["checks"][0]["done"] = "partly"
    change(folder, instructions=instructions)
    assert "没有照做完" in problems(folder)
    change(folder, instructions=[{**instructions[0], "accepted": "照跑"}],
           usage=[{"model": "m", "smoke_calls": 2, "smoke_tokens": 60, "full_calls": 11, "left": 300}])
    assert "全量要约 330" in problems(folder)


def test_an_arm_never_run_beside_its_baseline_is_an_empty_cell(folder: Path) -> None:
    """Every pair of values is covered here, yet no two cells differ in the prompt alone."""
    at = [("B", "甲", "短"), ("B", "乙", "长"), ("R", "甲", "长"), ("R", "乙", "短")]
    cells = [{"id": str(n), "at": {"prompt": arm, "模型": model, "窗长": length}} for n, (arm, model, length) in enumerate(at)]
    held = {"factors": {"prompt": ["B", "R"], "模型": ["甲", "乙"], "窗长": ["短", "长"]}, "arm": "prompt", "baseline": "B"}
    assert {"prompt": "B", "模型": "甲", "窗长": "长"} in gate.missing_cells(held, cells)


def test_with_the_prompt_as_the_only_factor_an_arm_that_never_ran_is_still_missed() -> None:
    held = {"factors": {"prompt": ["B", "R"]}, "arm": "prompt", "baseline": "B", "gaps": []}
    assert gate.missing_cells(held, [{"at": {"prompt": "B"}}]) == [{"prompt": "R"}]
    held["gaps"] = [{"at": {"prompt": "R"}, "means": "没跑，什么都说不了"}]
    assert gate.gap_for(held, {"prompt": "R"})


def test_a_second_pass_over_part_of_the_places_is_no_gap_between_the_arms(folder: Path) -> None:
    cells = gate.load(folder / "gate.json")["cells"]
    change(folder, cells=[*cells, {**next(c for c in cells if c["id"] == "full-长-R"), "id": "again", "pass": 2}])
    places = gate.load(folder / "places.full.json")
    for place, cost in zip(places, (1, None)):
        place["results"]["again"] = cost
    gate.save(folder / "places.full.json", places)
    assert problems(folder) == ""


def test_a_rule_with_nothing_to_act_on_in_the_production_window_is_not_shown_to_work(folder: Path) -> None:
    item = gate.load(folder / "gate.json")["instructions"][0]
    change(folder, instructions=[{**item, "checks": [{"cell": "smoke-长-R", "done": "n/a"}]}])
    assert "没有它管得着的地方" in problems(folder)


def test_a_ruler_wrong_on_a_fifth_of_the_checked_verdicts_is_refused(folder: Path) -> None:
    change(folder, ruler_check=gate.load(folder / "gate.json")["ruler_check"][:1])
    assert "判好的有 2 条，你看过 1 条" in problems(folder)
    change(folder, ruler_check=[{"place": "p0", "cell": f"smoke-长-{arm}", "you": arm == "R", "why": "别扭"} for arm in "BR"])
    assert "先修尺子" in problems(folder)


def test_a_place_seen_in_the_smoke_cannot_count_as_unseen(folder: Path) -> None:
    places = gate.load(folder / "places.full.json")
    gate.save(folder / "places.full.json", [{**places[0], "id": "p0"}, *places[1:]])
    assert "冒烟里看过" in problems(folder)


def test_two_readers_in_one_comparison_must_be_a_factor(folder: Path) -> None:
    cells = gate.load(folder / "gate.json")["cells"]
    change(folder, cells=[{**cells[0], "reader": "另一个"}, *cells[1:]])
    assert "把「读者」列进 factors" in problems(folder)


def test_a_rerun_keeps_what_was_filled_in_and_the_report_text_around_the_tables(folder: Path, tmp_path: Path) -> None:
    assert problems(folder) == problems(folder) == ""
    report = tmp_path / "docs" / "r.md"
    report.parent.mkdir()
    gate.write_report(report, "旧表")
    report.write_text(report.read_text(encoding="utf-8").replace("**结论**：", "**结论**：接。"), encoding="utf-8")
    gate.write_report(report, "新表")
    text = report.read_text(encoding="utf-8")
    assert "接。" in text and "新表" in text and "旧表" not in text


@pytest.mark.parametrize("path", sorted(ROOT.glob("explore/*/gate*/gate.json")), ids=lambda path: "/".join(path.parts[-3:-1]))
def test_no_committed_report_has_gone_round_its_gate(path: Path) -> None:
    held = gate.load(path)
    report = ROOT / held["report"]
    if not report.is_file():
        pytest.skip("the comparison has no report yet")
    found, text = gate.check_report(held, path.parent, read=False)
    assert found == []
    assert gate.block(text) in report.read_text(encoding="utf-8"), "rerun gate.py report"
