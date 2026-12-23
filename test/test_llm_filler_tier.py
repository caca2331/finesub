"""The filler tier (`filler_tier`, owner 2026-12-18): which whole lines of filler and backchannel a correction
task drops. Where it comes from (`--filler-tier`, the style's `[语气词]`, `config.toml`, 标准), how it is recorded
and kept, what each prompt set renders at it, and the one-time move of the styles that copied the factory
default's old `[语气词]` line (`knowledge/node/style_migrations/filler_tier.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finesub.llm import correction_translation as orchestration
from finesub.llm.agent.agent_validators import deserialize_window, serialize_window
from finesub.llm.chunking import CorrectionBudget, SubtitleSegment, SubtitleWindow
from finesub.llm.correction_request import CorrectionRequest, CorrectionRequestError, resolved_request
from finesub.llm.filler_tier import (
    STYLE_UNDECIDED,
    TIERS,
    TaskFillerTier,
    filler_texts,
    resolve_task_filler_tier,
    task_filler_tier,
)
from finesub.llm.knowledge.maintain import main as maintain_main
from finesub.llm.knowledge.node.edit import edit_subject
from finesub.llm.knowledge.node.repo import KnowledgeRepo
from finesub.llm.prompt_compose import compose_correction_system
from finesub.llm.routing.profiles import resolve_profile
from finesub.llm.stages import three_pass

from .test_llm_length_tier import _APPEND, _gated, _handles, _plan, _run_execute

QUALITY = resolve_profile("text", "none", "quality")
EFFICIENCY = resolve_profile("text", "none", "efficiency")
#: a phrase only each tier's drop rule has
MARKS = {"保留": "整行只有不带信息的垫词或口吃（例如", "标准": "或只是旁人应一声的附和", "精简": "不论是否与别人同时说、带不带情绪"}


def _entry_text(key: str, tier: str | None, conventions: tuple[str, ...] = ("[直角引号] 对话统一用「」",)) -> str:
    lines = [f"# {key}", "", f"{key}的口味", "", "## 档案", "", f"- [本名] {key}", f"- [作者] {key}",
             f"- [适用范围] {key}的投稿"]
    if tier is not None:
        lines.append(f"- [语气词] {tier}")
    return "\n".join(lines + ["", "## 约定", "", *(f"- {line}" for line in conventions), ""])


def _store(tmp_path: Path, tiers: dict[str, str | None], conventions: dict[str, tuple[str, ...]] | None = None) -> Path:
    root = tmp_path / "kb"
    for name in tiers:
        maintain_main(["--root", str(root), "new", "style", name, "--intro", f"{name}的口味"])
    KnowledgeRepo.forget(root)
    repo = KnowledgeRepo.open(root)
    for subject in repo.subjects("style"):
        key = subject.payload.get("surface")
        if key in tiers:
            extra = (conventions or {}).get(key)
            edit_subject(repo, subject, _entry_text(key, tiers[key], *((extra,) if extra else ())))
    KnowledgeRepo.forget(root)
    return root


# --- where the tier comes from -------------------------------------------------------------------------------


def test_the_tier_comes_from_the_flag_then_the_style_then_the_file_then_standard(tmp_path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[llm]\nfiller_tier = "保留"\n', encoding="utf-8")
    assert resolve_task_filler_tier("精简", tier="保留", config_path=config) == TaskFillerTier("精简", "explicit")
    assert resolve_task_filler_tier(None, tier="精简", style="甲组", config_path=config) == TaskFillerTier(
        "精简", "style", style="甲组")
    assert resolve_task_filler_tier(None, config_path=config) == TaskFillerTier("保留", "config")
    assert resolve_task_filler_tier(None, config_path=tmp_path / "none.toml") == TaskFillerTier("标准", "default")
    config.write_text('[llm]\nfiller_tier = "很多"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="filler_tier"):
        resolve_task_filler_tier(None, config_path=config)
    with pytest.raises(CorrectionRequestError, match="filler tier"):
        resolved_request(CorrectionRequest(stable_json=Path("s.json"), mode="plan", filler_tier="很多"))


def test_the_style_s_tier_is_read_from_its_profile_section(tmp_path, reported) -> None:
    root = _store(tmp_path, {"甲组": None, "乙组": "精简", "丙组": "保留"})
    tier = task_filler_tier(None, None, knowledge_root=root, names=("style/甲组", "style/乙组", "style/丙组"), rev=None)
    assert tier == TaskFillerTier("精简", "style", style="乙组")
    assert reported.codes() == ["style-filler-tier-stacked"]
    # still to be picked: not counted, and said so
    assert task_filler_tier(None, None, knowledge_root=root, names=None, rev=None).note == STYLE_UNDECIDED


def test_the_style_preset_registers_the_label_with_the_three_tiers() -> None:
    from finesub.llm.knowledge.node.presets import load_preset

    label = load_preset("style").section("档案").label("语气词")
    assert label is not None and not label.core and label.values == TIERS


def test_a_resumed_task_keeps_its_recorded_tier(tmp_path, monkeypatch, reported) -> None:
    art = tmp_path / "out" / "clip.llm-artifacts"
    first = _run_execute(tmp_path, monkeypatch, filler_tier="精简")
    assert {window.filler_tier for window in first} == {"精简"}
    again = _run_execute(tmp_path, monkeypatch, filler_tier="保留")
    assert {window.filler_tier for window in again} == {"精简"} and "filler-tier-recorded" in reported.codes()
    choice = three_pass.recorded_choice(art)
    assert (choice.filler_tier, choice.filler_source) == ("精简", "explicit")


def test_a_correct_only_task_has_no_tier(tmp_path, reported) -> None:
    choice = orchestration._with_style_tiers(
        CorrectionRequest(stable_json=Path("s.json"), filler_tier="精简"),
        three_pass.PassChoice("single", False, correct_only=True), None, knowledge_root=tmp_path)
    assert choice.filler_tier is None and choice.length_scale == 1.0
    assert reported.codes() == ["filler-tier-correct-only"]


def test_a_dry_run_states_the_tier_and_renders_it(tmp_path) -> None:
    root = _store(tmp_path, {"甲组": "精简"})
    named = _plan(tmp_path, root, style="甲组")
    assert named["filler_tier"] == {"value": "精简", "source": "style", "style": "甲组"}
    assert named["correction_mode"]["filler_tier"] == "精简"
    assert MARKS["精简"] in named["correction_messages"][0][0]["content"]
    flag = _plan(tmp_path, root, style="甲组", filler_tier="保留")
    assert flag["filler_tier"] == {"value": "保留", "source": "explicit"}


def test_the_window_and_the_choice_carry_the_tier(tmp_path) -> None:
    window = SubtitleWindow("0001", [SubtitleSegment("1", 0.0, 1.0, "一。")], [], "end", CorrectionBudget(0, 0, 0, ""),
                            length_scale=1.0, filler_tier="保留")
    assert deserialize_window(json.loads(json.dumps(serialize_window(window)))) == window
    choice = three_pass.PassChoice("single", False, length_scale=1.0, length_source="default", filler_tier="精简",
                                   filler_source="config")
    three_pass.record_choice(tmp_path, choice)
    assert three_pass.recorded_choice(tmp_path) == choice


# --- what each prompt set renders ----------------------------------------------------------------------------


def _systems(variant: str, profile=QUALITY, **kwargs) -> dict[str | None, str]:
    return {tier: compose_correction_system(profile, variant=variant, length_scale=1.0, filler_tier=tier, **kwargs)
            for tier in (*TIERS, None)}


def test_the_single_pass_and_pass_2_follow_the_tier() -> None:
    single = _systems("capableC")
    for tier, text in single.items():
        assert MARKS[tier or "保留"] in text, tier
        assert "整行只是应答、附和的行留不留，按丢弃的规则" in text
    grouped = _systems("capableC", grouped=True)
    assert "剩下的行一般都要输出：带实义词的行（识别得再乱也纠错保留）、应答与附和" in grouped["保留"]
    for tier in ("标准", "精简"):
        assert "上一步按语气词的取舍留下的应答与附和" in grouped[tier], tier


def test_basic_a_and_the_correct_only_sets_ignore_the_tier() -> None:
    basic = _systems("basicA", profile=EFFICIENCY)
    assert len(set(basic.values())) == 1
    assert "「うん/えっ?」这类应答）算内容，保留，可整形" in basic["精简"]
    for variant, grouped in (("capableC-polish", False), ("capableC-polish", True)):
        rendered = _systems(variant, grouped=grouped)
        assert len(set(rendered.values())) == 1, (variant, grouped)
        assert MARKS["标准"] not in rendered["标准"]


def test_pass_1_drops_at_the_task_tier() -> None:
    from finesub.llm.stages.speaker_judge.prompt import shape_section

    for tier in TIERS:
        assert MARKS[tier] in shape_section(filler_tier=tier), tier
    assert MARKS["精简"] not in shape_section(correct_only=True, filler_tier="精简")


def test_every_tier_fills_every_slot() -> None:
    cues = {"shape_backchannels": "「うん」", "shape_interjections": "「あ」"}
    for tier in TIERS:
        texts = filler_texts(tier, correct_only=False, cues=cues)
        assert all("${" not in text for text in texts.values()), tier
        assert texts["keep_tail"], tier
    assert filler_texts(None, correct_only=False, cues=cues) == filler_texts("保留", correct_only=False, cues=cues)


def test_the_conflict_clause_puts_extra_style_above_the_tier_only_when_given() -> None:
    from finesub.llm.prompt_compose import _style_conflict_rule

    block = '<style name="甲组">\n## 约定\n[直角引号] 对话统一用「」\n</style>'
    with_extra = _style_conflict_rule(block, "附和都留着", agentic=False)
    plain = _style_conflict_rule(block, "", agentic=False)
    assert "冲突时按丢弃的规则来" in plain and "特殊翻译风格要求里明确写了的" not in plain
    assert "特殊翻译风格要求里明确写了的，按特殊翻译风格要求来" in with_extra


# --- the style's lines ---------------------------------------------------------------------------------------


def test_a_free_text_filler_convention_is_no_tier_line_for_the_update_gate(tmp_path) -> None:
    from finesub.llm.style_tiers import TIER_HELD

    root = _store(tmp_path, {"甲组": None})
    convention = _gated(root, False, {**_APPEND, "section": "约定", "content": "[语气词] 句中的「えっと」删掉"})
    assert convention.skipped == [] and convention.applied
    tier = _gated(root, False, {**_APPEND, "section": "档案", "content": "[语气词] 精简"})
    assert [record.reason for record in tier.skipped] == [TIER_HELD]


def _old_line_store(tmp_path: Path) -> tuple[Path, KnowledgeRepo]:
    from finesub.llm.knowledge.node.style_migrations.filler_tier import OLD_FACTORY_LINE, PENDING_META_KEY

    root = _store(tmp_path, {"甲组": None, "乙组": None, "丙组": None}, conventions={
        "甲组": ("[直角引号] 对话统一用「」", OLD_FACTORY_LINE),
        "乙组": ("[语气词] 附和一律留着",)})
    repo = KnowledgeRepo.open(root)
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (PENDING_META_KEY,))
    return root, repo


def test_the_first_open_removes_the_factory_s_old_line_and_lists_a_style_s_own(tmp_path, reported) -> None:
    from finesub.llm.knowledge.node.style_migrations.core import pending_styles
    from finesub.llm.knowledge.node.style_migrations.filler_tier import OLD_FACTORY_LINE, PENDING_META_KEY, record
    from finesub.llm.knowledge.style import load_style_entries

    root, repo = _old_line_store(tmp_path)
    before = repo.rev
    record(repo)
    assert repo.rev == before + 1  # one revision, which `knowledge revert` undoes
    ids = {s.payload["surface"]: s.local_id for s in repo.subjects("style")}
    assert pending_styles(repo.store, PENDING_META_KEY) == [ids["乙组"]]
    text = repo.entry_prompt_text(ids["甲组"], _handles(repo))
    assert OLD_FACTORY_LINE not in text and "[直角引号]" in text
    assert OLD_FACTORY_LINE in repo.entry_prompt_text(ids["甲组"], _handles(repo), rev=before)
    record(repo)  # once per store
    assert repo.rev == before + 1
    KnowledgeRepo.forget(root)
    load_style_entries(root, ("style/乙组", "style/乙组"))
    assert reported.codes().count("knowledge-style-filler-line") == 1


def test_a_shared_base_opened_from_a_worktree_is_not_migrated(tmp_path, monkeypatch) -> None:
    from finesub.llm.knowledge.node.style_migrations import filler_tier

    _root, repo = _old_line_store(tmp_path)
    monkeypatch.setattr(filler_tier, "worktree_blocks_knowledge_write", lambda root: True)
    before = repo.rev
    filler_tier.record(repo)
    assert repo.rev == before and repo.store.meta(filler_tier.PENDING_META_KEY) is None
