"""The style migrations (`node/style_migrations`): the pending list, what each may write, the session with a canned
client, `migrate-style` and the warning. The factory default's first, then the filler tier's."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from finesub.llm.knowledge import maintain
from finesub.llm.knowledge.node.edit import harvest_rendered_edits_at_run_start
from finesub.llm.knowledge.node.render import HandleMap
from finesub.llm.knowledge.node.repo import KnowledgeRepo
from finesub.llm.knowledge.node.store import KnowledgeStore
from finesub.llm.knowledge.node.style_migrations import core, filler_tier
from finesub.llm.knowledge.node.style_migrations.base_style import (
    MIGRATION,
    PENDING_META_KEY,
    admit_proposals,
    parse_skipped,
    render_base_style_prompt,
)
from finesub.llm.knowledge.node.style_migrations.core import clear_pending, record_pending, run_migration
from finesub.llm.knowledge.style import load_style_entries
from finesub.reporting import reporting_to

FILLER = filler_tier.MIGRATION


def pending_styles(store: KnowledgeStore, key: str = PENDING_META_KEY) -> list[str]:
    return core.pending_styles(store, key)


def run_base_style_session(repo, subject_id, **kwargs):  # type: ignore[no-untyped-def]
    return run_migration(MIGRATION, repo, subject_id, **kwargs)


_CONVENTIONS = [
    "[口语化] 主播杂谈用直播社区的口语习惯重写，不逐字直译。",
    "[括号注释] 提到小众典故时用简短括号注释补足背景。",
    "[语感] 译文照直播口吻，不带轻小说感。",
]
_ORDER = "[语序] 可为中文习惯微调语序，避免大幅重排。"
_LOANS = "[圈内借词] 圈内已通用的借词保留它的中文写法（如 ACG / VTuber 圈的「萌」），不留假名，也不换成语域更平的中文同义词。"
_LOANS_GOOD = "[圈内借词] 萌えな顔 → 表情相当萌"


def _append(section: str, content: str, entry: str = "@k1") -> dict:
    return {"op": "append_lines", "entry": entry, "section": section, "content": content, "reason": "r"}


def _old_style(root: Path, name: str = "某组", conventions: list[str] | None = None) -> tuple[KnowledgeRepo, str]:
    """A style written before the factory default: created, then recorded as
    pending the way the first open of an older store would have."""

    repo = KnowledgeRepo.open(root)
    proposals = [
        {"op": "create_entry", "category": "style", "entry": name, "intro": "某组的口味", "reason": "t"},
        {"op": "append_lines", "category": "style", "entry": name, "section": "约定",
         "content": "\n".join(conventions if conventions is not None else _CONVENTIONS), "reason": "t"},
    ]
    maintain._apply_user_proposal(repo, proposals, "test")
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (PENDING_META_KEY,))
    MIGRATION.record(repo)
    resolved = repo.resolve_qualified(f"style/{name}")
    assert resolved is not None
    return repo, resolved.subject_id


class _Canned:
    """Answers with the given blocks; records the prompt it was sent."""

    def __init__(self, proposals: list[dict], skipped: list[dict] | None = None) -> None:
        self.proposals, self.skipped, self.prompt = proposals, skipped or [], ""

    def complete(self, role, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.prompt = messages[0]["content"]
        body = "\n".join(json.dumps(p, ensure_ascii=False) for p in self.proposals)
        skipped = "\n".join(json.dumps(s, ensure_ascii=False) for s in self.skipped)
        return SimpleNamespace(
            content=f"<reasoning>r</reasoning>\n<knowledge_proposals>\n{body}\n</knowledge_proposals>\n"
            f"<skipped>\n{skipped}\n</skipped>",
            requested_output_tokens=65_536,
            raw_response={},
        )


def _conventions(repo: KnowledgeRepo, subject_id: str) -> list[str]:
    text = repo.entry_injection_text(subject_id)
    block = text.split("## 约定", 1)[1].split("##", 1)[0]
    return [line for line in block.splitlines() if line.startswith("[")]


# ---- the pending list ------------------------------------------------------------------


def test_first_open_records_live_styles_and_a_new_style_is_not_pending(tmp_path) -> None:
    repo = KnowledgeRepo.open(tmp_path)
    assert repo.store.meta(PENDING_META_KEY) == "[]"  # an empty store records an empty list
    assert maintain.main(["--root", str(tmp_path), "new", "style", "新组", "--intro", "新的"]) == 0
    assert pending_styles(repo.store) == []

    repo, subject_id = _old_style(tmp_path / "old")
    assert pending_styles(repo.store) == [subject_id]


def test_a_second_open_does_not_rewrite_the_list(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    MIGRATION.record(repo)
    assert pending_styles(repo.store) == [subject_id]
    repo.store.conn.execute("UPDATE meta SET value='[]' WHERE key=?", (PENDING_META_KEY,))
    MIGRATION.record(repo)
    assert pending_styles(repo.store) == []


def test_concurrent_first_opens_write_the_key_once(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (PENDING_META_KEY,))
    path = repo.store.path
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def _open() -> None:
        try:
            with KnowledgeStore(path) as store:
                barrier.wait()
                record_pending(store, PENDING_META_KEY, lambda: core.live_styles(store))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_open) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    rows = repo.store.conn.execute("SELECT value FROM meta WHERE key=?", (PENDING_META_KEY,)).fetchall()
    assert [json.loads(r["value"]) for r in rows] == [[subject_id]]


# ---- the screen ------------------------------------------------------------------------


def test_admission_takes_only_append_lines_into_this_style_and_its_three_sections(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    _other_repo, other_id = _old_style(tmp_path, "别组")
    maintain.main(["--root", str(tmp_path), "new", "streamer", "某组", "--intro", "同名主播"])
    handles = HandleMap()
    render_base_style_prompt(repo, subject_id, handles)
    other_handle = handles.node_handle(repo.store.node(other_id))
    proposals = [
        _append("约定", _LOANS),                                   # handle: kept
        _append("正例", _LOANS_GOOD, entry="某组"),                 # key: kept, its convention is in the batch
        {"op": "update", "id": "@k2", "line": "[口语化] 改", "reason": "r"},
        _append("约定", _ORDER, entry=other_handle),
        _append("约定", _ORDER, entry="别组"),
        {**_append("约定", _ORDER, entry="某组"), "category": "streamer"},
        _append("档案", "[作者] 出厂"),
        _append("待归类", _ORDER),
        {"op": "__invalid__", "raw": "{"},
        _append("约定", "[自创] 编出来的一条。"),                    # not a factory label
        _append("反例", "[语序] 甲 → 乙"),                           # no such factory example
        _append("反例", "[圈内借词] 萌えな顔 → 表情很可爱\n[语感] 甲 → 乙"),  # one line kept, one refused
    ]
    admitted, refused = admit_proposals(proposals, repo=repo, subject_id=subject_id, handles=handles)
    assert [(p["section"], p["content"]) for p in admitted] == [
        ("约定", _LOANS), ("正例", _LOANS_GOOD), ("反例", "[圈内借词] 萌えな顔 → 表情很可爱"),
    ]
    assert all(p["category"] == "style" for p in admitted)
    assert sum("只收这套风格" in r for r in refused) == 3
    assert sum("三节" in r for r in refused) == 2
    assert sum("标记不是出厂默认" in r for r in refused) == 3
    assert len(refused) == 10


def test_an_example_whose_convention_is_not_added_is_refused_not_rolled_back(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    handles = HandleMap()
    render_base_style_prompt(repo, subject_id, handles)
    admitted, refused = admit_proposals([_append("正例", _LOANS_GOOD)], repo=repo, subject_id=subject_id, handles=handles)
    assert admitted == [] and "例子的约定这次没加" in refused[0]


def test_prompt_carries_neither_the_update_standard_nor_the_full_grammar(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    prompt = render_base_style_prompt(repo, subject_id, HandleMap())
    assert "[口语化]" in prompt and "<factory_default>" in prompt and "[圈内借词]" in prompt
    assert "「约定」17 行、「正例」20 行、「反例」20 行" in prompt
    for absent in ("create_entry", "有没有参照物", "对谁都成立", "$"):
        assert absent not in prompt, absent


def test_parse_skipped_keeps_unparseable_rows_raw() -> None:
    text = (
        "<reasoning><skipped>not this</skipped></reasoning>\n"
        '<skipped>\n{"label":"不加注","section":"约定","why":"相反","line":"[括号注释] x"}\nfree text\n</skipped>'
    )
    assert parse_skipped(text) == [
        {"label": "不加注", "section": "约定", "why": "相反", "line": "[括号注释] x"},
        {"raw": "free text"},
    ]


# ---- the session -----------------------------------------------------------------------


def test_apply_adds_the_lines_keeps_the_users_and_crosses_the_style_off(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    client = _Canned(
        [
            _append("约定", f"{_ORDER}\n{_LOANS}"),
            _append("约定", "[语感] 译文自然，不过度改写。"),  # the user's label: the engine skips it
            _append("正例", _LOANS_GOOD),
        ],
        [{"label": "不加注", "section": "约定", "why": "相反", "line": "[括号注释] …"}],
    )
    result = run_base_style_session(repo, subject_id, client=client, apply=True)
    assert result["apply_report"]["rolled_back"] is False and result["refused"] == []
    assert sorted(result["changes"]) == sorted(
        [f"加了（正例）：{_LOANS_GOOD}", f"加了（约定）：{_LOANS}", f"加了（约定）：{_ORDER}"])
    assert sorted(_conventions(repo, subject_id)) == sorted([*_CONVENTIONS, _ORDER, _LOANS])
    assert any("已存在" in r["reason"] for r in result["apply_report"]["skipped"])
    assert result["notes"] == ["没加 [不加注]（约定）：相反——[括号注释] …"]
    assert result["kept_pending"] == "" and pending_styles(repo.store) == []


@pytest.mark.parametrize(
    "reply, why",
    [
        ("<reasoning>r</reasoning>\n<skipped>\n</skipped>", "回答缺"),  # no proposals block
        ("", "回答缺"),
        (None, "拒收"),  # a refused proposal
    ],
    ids=["no-proposals-block", "empty", "refused"],
)
def test_a_broken_or_refused_answer_keeps_the_style_pending(tmp_path, reply, why) -> None:
    repo, subject_id = _old_style(tmp_path)
    client = _Canned([{"op": "remove", "id": "@k3", "reason": "越权"}])
    if reply is not None:
        client.complete = lambda role, messages, **kw: SimpleNamespace(  # type: ignore[method-assign]
            content=reply, requested_output_tokens=65_536, raw_response={})
    result = run_base_style_session(repo, subject_id, client=client, apply=True)
    assert why in result["kept_pending"]
    assert pending_styles(repo.store) == [subject_id]
    if why == "回答缺":
        assert result["refused"] == []  # not screened line by line


def test_an_execute_without_apply_writes_nothing(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    rev = repo.rev
    client = _Canned([_append("约定", _ORDER)])
    result = run_base_style_session(repo, subject_id, client=client)
    assert result["changes"] == [f"加（约定）：{_ORDER}"] and repo.rev == rev and pending_styles(repo.store) == [subject_id]


def test_nothing_added_still_crosses_off_and_a_rollback_does_not(tmp_path) -> None:
    repo, subject_id = _old_style(tmp_path)
    run_base_style_session(repo, subject_id, client=_Canned([]), apply=True)
    assert pending_styles(repo.store) == []

    full = [f"[规则{i}] 第 {i} 条。" for i in range(20)]
    repo, subject_id = _old_style(tmp_path / "full", conventions=full)
    client = _Canned([_append("约定", _ORDER)])
    result = run_base_style_session(repo, subject_id, client=client, apply=True)
    assert result["apply_report"]["rolled_back"] is True and result["kept_pending"] == "整批回滚"
    assert pending_styles(repo.store) == [subject_id]


# ---- the CLI ---------------------------------------------------------------------------


def test_cli_dry_run_renders_and_calls_nothing(tmp_path, monkeypatch, capsys) -> None:
    _old_style(tmp_path)
    monkeypatch.setattr(maintain, "_role_client", lambda _m: pytest.fail("dry-run called a model"))
    assert maintain.main(["--root", str(tmp_path), "migrate-style"]) == 0
    out = capsys.readouterr().out
    assert "— 某组：补进出厂默认风格" in out and "dry-run" in out
    assert "migrate-style" in maintain._MUTATING


def test_cli_apply_prints_added_and_skipped_and_then_has_nothing_left(tmp_path, monkeypatch, capsys) -> None:
    _old_style(tmp_path)
    client = _Canned(
        [_append("约定", _ORDER)],
        [{"label": "不加注", "section": "约定", "why": "相反", "line": "[括号注释] 提到小众典故时…"}],
    )
    monkeypatch.setattr(maintain, "_role_client", lambda _m: client)
    assert maintain.main(["--root", str(tmp_path), "migrate-style", "--execute", "--apply"]) == 0
    out = capsys.readouterr().out
    assert f"加了（约定）：{_ORDER}" in out
    assert "没加 [不加注]（约定）：相反——[括号注释]" in out
    assert maintain.main(["--root", str(tmp_path), "migrate-style"]) == 0
    assert "没有待迁移的风格" in capsys.readouterr().out


def test_cli_subject_runs_a_style_off_the_list_and_refuses_a_non_style(tmp_path, monkeypatch, capsys) -> None:
    assert maintain.main(["--root", str(tmp_path), "new", "style", "新组", "--intro", "新的"]) == 0
    maintain.main(["--root", str(tmp_path), "new", "streamer", "某人", "--intro", "主播"])
    capsys.readouterr()
    assert maintain.main(["--root", str(tmp_path), "migrate-style", "--subject", "style/新组"]) == 0
    assert "— 新组：补进出厂默认风格" in capsys.readouterr().out
    assert maintain.main(["--root", str(tmp_path), "migrate-style", "--subject", "某人"]) == 1
    assert "不是风格" in capsys.readouterr().err


# ---- the warning -----------------------------------------------------------------------


def test_a_pending_style_warns_once_by_id_and_a_migrated_one_does_not(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(core, "_warned", set())
    repo, subject_id = _old_style(tmp_path)
    maintain.main(["--root", str(tmp_path), "edit", "style/某组", "--file", str(_renamed(repo, subject_id, tmp_path))])
    warnings: list[tuple[str, str]] = []

    class _Collect:
        def warning(self, code, message, **kwargs):  # type: ignore[no-untyped-def]
            warnings.append((code, kwargs.get("action", "")))

        def __getattr__(self, _name):  # type: ignore[no-untyped-def]
            return lambda *a, **k: None

    with reporting_to(_Collect()):
        load_style_entries(tmp_path, ["改名组"])
        load_style_entries(tmp_path, ["改名组"])
    assert [code for code, _ in warnings] == ["knowledge-style-not-migrated"]
    assert "migrate-style --subject style/改名组" in warnings[0][1]

    warnings.clear()
    monkeypatch.setattr(core, "_warned", set())
    run_base_style_session(repo, subject_id, client=_Canned([]), apply=True)
    with reporting_to(_Collect()):
        load_style_entries(tmp_path, ["改名组"])
    assert warnings == []


def _renamed(repo: KnowledgeRepo, subject_id: str, tmp_path: Path) -> Path:
    path = tmp_path / "renamed.md"
    text = repo.entry_text(subject_id).replace("# 某组", "# 改名组", 1).replace("[本名] 某组", "[本名] 改名组")
    path.write_text(text, encoding="utf-8")
    return path


# ---- the filler tier -------------------------------------------------------------------

_OWN = "[语气词] 附和、应答都留着；句中的「えっと」删掉。"
_KEPT = "[语气词] 句中的「えっと」删掉。"
_GOOD = "[语气词] うん、そうだね → 嗯，是啊"


def _filler_style(root: Path, line: str = _OWN, *, tier: str = "", example: bool = False) -> tuple[KnowledgeRepo, str]:
    """A style on the filler tier's list and on no other."""

    repo, subject_id = _old_style(root, conventions=[*_CONVENTIONS, line])
    extra = [("档案", f"[语气词] {tier}")] if tier else []
    extra += [("正例", _GOOD), ("反例", _GOOD)] if example else []
    maintain._apply_user_proposal(repo, [
        {"op": "append_lines", "category": "style", "entry": "某组", "section": section, "content": text, "reason": "t"}
        for section, text in extra], "test") if extra else None
    clear_pending(repo.store, PENDING_META_KEY, subject_id)
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (FILLER.pending_key,))
    FILLER.record(repo)
    assert pending_styles(repo.store, FILLER.pending_key) == [subject_id]
    return repo, subject_id


class _Filler:
    """Answers the filler tier's prompt with the given block body."""

    def __init__(self, body: object) -> None:
        self.body, self.prompt = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False), ""

    def complete(self, role, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.prompt = messages[0]["content"]
        return SimpleNamespace(content=f"<filler_migration>\n{self.body}\n</filler_migration>",
                               requested_output_tokens=65_536, raw_response={})


def _says(tier: str = "保留", line: str = _KEPT, examples: tuple[str, ...] = (), reason: str = "写了都留着") -> dict:
    return {"tier": tier, "line": line, "remove_examples": list(examples), "reason": reason}


def _labelled(repo: KnowledgeRepo, subject_id: str) -> list[tuple[str, str]]:
    return [row for row in core._lines(repo, subject_id).values() if row[1].startswith("[语气词]")]


def test_the_filler_line_splits_into_a_tier_and_a_convention_and_nothing_else_moves(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path, example=True)
    others = [row for row in core._lines(repo, subject_id).values() if not row[1].startswith("[语气词]")]
    client = _Filler(_says(examples=("反例",)))
    result = run_migration(FILLER, repo, subject_id, client=client, apply=True)
    assert _OWN in client.prompt and filler_tier.OLD_FACTORY_LINE in client.prompt and "$" not in client.prompt
    assert sorted(_labelled(repo, subject_id)) == sorted([("档案", "[语气词] 保留"), ("约定", _KEPT), ("正例", _GOOD)])
    assert [row for row in core._lines(repo, subject_id).values() if not row[1].startswith("[语气词]")] == others
    assert set(result["changes"]) == {"加了（档案）：[语气词] 保留", f"改了（约定）：{_OWN} → {_KEPT}", f"删了（反例）：{_GOOD}"}
    assert result["notes"] == ["理由：写了都留着"]
    assert result["kept_pending"] == "" and pending_styles(repo.store, FILLER.pending_key) == []


def test_a_line_the_tier_says_whole_goes_with_its_examples(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path, example=True)
    result = run_migration(FILLER, repo, subject_id, client=_Filler(_says(line="")), apply=True)
    assert not result["apply_report"]["rolled_back"]
    assert _labelled(repo, subject_id) == [("档案", "[语气词] 保留")]


def test_a_line_about_fillers_inside_a_line_stays_and_writes_no_tier(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path, _KEPT)
    rev = repo.rev
    result = run_migration(FILLER, repo, subject_id, client=_Filler(_says(tier="")), apply=True)
    assert result["changes"] == [] and repo.rev == rev and _labelled(repo, subject_id) == [("约定", _KEPT)]
    assert pending_styles(repo.store, FILLER.pending_key) == []


def test_a_tier_the_user_wrote_is_not_replaced(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path, tier="精简")
    client = _Filler(_says(tier="保留"))
    result = run_migration(FILLER, repo, subject_id, client=client, apply=True)
    assert "已经写了 `[语气词] 精简`" in client.prompt
    assert ("档案", "[语气词] 精简") in _labelled(repo, subject_id)
    assert result["refused"] and result["kept_pending"] == "有提案被拒收"


@pytest.mark.parametrize("body", [
    "not json", "[]", {"tier": "全删", "line": _KEPT, "remove_examples": []},
    {"tier": "保留", "line": "句中的删掉", "remove_examples": []}, {"tier": "保留", "line": "[语气词]", "remove_examples": []},
    {"tier": "保留", "line": f"{_KEPT}\n[语序] 再来一行", "remove_examples": []},
    {"tier": "保留", "line": _KEPT, "remove_examples": ["约定"]}, {"tier": "保留", "line": _KEPT},
])
def test_an_unusable_filler_answer_writes_nothing_and_keeps_the_style_pending(tmp_path, body) -> None:
    repo, subject_id = _filler_style(tmp_path)
    rev = repo.rev
    result = run_migration(FILLER, repo, subject_id, client=_Filler(body), apply=True)
    assert "回答用不了" in result["kept_pending"] and repo.rev == rev
    assert pending_styles(repo.store, FILLER.pending_key) == [subject_id]


def _edit_rendered(repo: KnowledgeRepo, old: str, new: str) -> None:
    path = repo.root / "rendered" / "style" / "某组.md"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def test_an_applied_migration_outlives_the_harvest_of_an_older_edit(tmp_path, monkeypatch) -> None:
    repo, subject_id = _filler_style(tmp_path)
    repo.refresh_rendered()
    _edit_rendered(repo, "某组的口味", "某组的新口味")
    monkeypatch.setattr(maintain, "_role_client", lambda model: _Filler(_says()))
    command = ["--root", str(tmp_path), "migrate-style", "--subject", "style/某组", "--execute", "--apply"]
    assert maintain.main(command) == 0
    harvest_rendered_edits_at_run_start(tmp_path)
    assert sorted(_labelled(repo, subject_id)) == sorted([("档案", "[语气词] 保留"), ("约定", _KEPT)])
    assert "某组的新口味" in (tmp_path / "rendered" / "style" / "某组.md").read_text(encoding="utf-8")
    assert pending_styles(repo.store, FILLER.pending_key) == []


def test_a_migration_does_not_land_over_an_edit_that_cannot_be_taken_in(tmp_path, monkeypatch, capsys) -> None:
    repo, subject_id = _filler_style(tmp_path)
    repo.refresh_rendered()
    (tmp_path / "rendered" / "style" / "某组.md").write_text("读不懂的文件", encoding="utf-8")
    client = _Filler(_says())
    monkeypatch.setattr(maintain, "_role_client", lambda model: client)
    command = ["--root", str(tmp_path), "migrate-style"]
    assert maintain.main(command) == 0 and "没收进库的编辑" in capsys.readouterr().out
    before = _labelled(repo, subject_id)
    assert maintain.main([*command, "--execute", "--apply"]) == 1
    assert client.prompt == "" and _labelled(repo, subject_id) == before


@pytest.mark.parametrize("rewritten", [False, True])
def test_the_first_open_waits_for_an_unharvested_edit(tmp_path, rewritten: bool) -> None:
    repo, subject_id = _old_style(tmp_path, conventions=[*_CONVENTIONS, filler_tier.OLD_FACTORY_LINE])
    repo.refresh_rendered()
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (FILLER.pending_key,))
    _edit_rendered(repo, *((filler_tier.OLD_FACTORY_LINE, _OWN) if rewritten else ("某组的口味", "某组的新口味")))
    FILLER.record(repo)
    assert repo.store.meta(FILLER.pending_key) is None
    harvest_rendered_edits_at_run_start(tmp_path)
    # the person's own wording waits for the LLM; the factory's line, untouched, goes as on any first open
    assert _labelled(repo, subject_id) == ([("约定", _OWN)] if rewritten else [])
    assert pending_styles(repo.store, FILLER.pending_key) == ([subject_id] if rewritten else [])


def test_a_filler_answer_may_not_drop_the_line_without_a_tier(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path / "none")
    before = _labelled(repo, subject_id)
    result = run_migration(FILLER, repo, subject_id, client=_Filler(_says("", "")), apply=True)
    assert "没定档位" in result["broken"] and _labelled(repo, subject_id) == before
    assert pending_styles(repo.store, FILLER.pending_key) == [subject_id]
    repo, subject_id = _filler_style(tmp_path / "own", tier="保留")
    assert run_migration(FILLER, repo, subject_id, client=_Filler(_says("", "")), apply=True)["kept_pending"] == ""
    assert _labelled(repo, subject_id) == [("档案", "[语气词] 保留")]


def test_a_filler_answer_without_its_tags_is_read(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path)
    client = SimpleNamespace(complete=lambda *a, **k: SimpleNamespace(
        content=json.dumps(_says(), ensure_ascii=False), requested_output_tokens=65_536, raw_response={}))
    assert run_migration(FILLER, repo, subject_id, client=client, apply=True)["kept_pending"] == ""
    prose = SimpleNamespace(complete=lambda *a, **k: SimpleNamespace(
        content="这一行不用改。", requested_output_tokens=65_536, raw_response={}))
    assert "回答缺" in run_migration(FILLER, repo, subject_id, client=prose)["broken"]


def test_a_style_waiting_for_both_goes_through_them_in_order(tmp_path, monkeypatch, capsys) -> None:
    repo, _subject_id = _filler_style(tmp_path)
    repo.store.conn.execute("DELETE FROM meta WHERE key=?", (PENDING_META_KEY,))
    MIGRATION.record(repo)
    replies = [_Canned([_append("约定", _ORDER)]), _Filler(_says())]
    client = SimpleNamespace(complete=lambda *a, **k: replies.pop(0).complete(*a, **k))
    monkeypatch.setattr(maintain, "_role_client", lambda _m: client)
    assert maintain.main(["--root", str(tmp_path), "migrate-style", "--execute", "--apply"]) == 0
    out = capsys.readouterr().out
    assert out.index("— 某组：补进出厂默认风格") < out.index("— 某组：语气词改成档位") < out.index("加了（档案）：[语气词] 保留")
    assert maintain.main(["--root", str(tmp_path), "migrate-style"]) == 0
    assert "没有待迁移的风格" in capsys.readouterr().out


def test_a_style_whose_filler_line_the_user_took_out_waits_for_nothing(tmp_path) -> None:
    repo, subject_id = _filler_style(tmp_path)
    assert FILLER.waits(repo.store, subject_id)
    path = tmp_path / "edited.md"
    path.write_text(repo.entry_text(subject_id).replace(f"- {_OWN}\n", ""), encoding="utf-8")
    assert maintain.main(["--root", str(tmp_path), "edit", "style/某组", "--file", str(path)]) == 0
    assert not FILLER.waits(repo.store, subject_id)
