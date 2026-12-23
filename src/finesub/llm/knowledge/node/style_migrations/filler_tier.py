"""Moving a style's own `[语气词]` convention onto the filler tier (owner 2026-12-18).

Which whole lines of filler and backchannel a task drops is the 档案 section's `[语气词]` tier (`filler_tier`), and
the factory default style no longer carries its 约定 `[语气词]` line. A style that copied that line word for word
(`knowledge new style`, or the factory-default migration, before the change) would keep restating the rule from
before tiers next to the tier, so the first open by this code removes it -- one new revision per style, which
`knowledge revert` can undo -- and the style then runs at the default tier.

A 约定 `[语气词]` line that says anything else is the user's own wording: its style goes on the pending list, and the
LLM call splits the line into the tier it asks for and what a tier cannot say, which stays a convention. The reply
is four fields, not proposals: the ops are built here, so it cannot reach any other line. Until then the conflict
clause of the correction prompt has the tier win over the line (`fragment_style_conflict_v1.md`).

A shared knowledge base opened from a linked worktree is not migrated (`worktree_blocks_knowledge_write`): the
next open from the main checkout does it."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from ...base import worktree_blocks_knowledge_write
from ..presets import LabelSpec, preset_for_category
from ..render import HandleMap, format_line
from ..store import KnowledgeStore
from .core import STYLE, Answer, StyleMigration, clear_pending, live_styles, record_pending

if TYPE_CHECKING:
    from ..repo import KnowledgeRepo

PENDING_META_KEY = "filler_line_pending"
TASK_ID = "kb-filler-tier"
#: The factory default style's 约定 line before tiers, as `format_line` renders it.
OLD_FACTORY_LINE = (
    "[语气词] 有表演价值的口语颗粒（情绪、性格口癖、笑点、「うん/えっ?」这类应答）保留，可整形；"
    "无表演价值的口吃、句中垫词压成一次或删去。"
)
LABEL = "语气词"
SECTION = "约定"
TIER_SECTION = "档案"
EXAMPLE_SECTIONS = ("正例", "反例")

_BLOCK_RE = re.compile(r"<filler_migration\b[^>]*>(?P<body>.*?)</filler_migration>", re.IGNORECASE | re.DOTALL)


def _labelled(store: KnowledgeStore, subject_id: str, section: str) -> list:
    """A style's lines labelled `[语气词]` in one section."""

    out = []
    for membership in store.children(subject_id):
        if membership.section != section:
            continue
        node = store.node(membership.child_id)
        if node is not None and str(node.payload.get("label") or "").strip() == LABEL:
            out.append(node)
    return out


def _applies(store: KnowledgeStore, subject_id: str) -> bool:
    return bool(_labelled(store, subject_id, SECTION))


def record(repo: KnowledgeRepo) -> None:
    """Once per store: remove the word-for-word factory lines, record the styles left with one of their own.

    Every style with such a line is recorded before anything is removed, so two processes opening the store at
    once migrate it once; a removal the engine rolls back or skips leaves its style on the list. While a style's
    `rendered/` file holds an edit the harvest has not taken in, nothing is recorded: the harvest would read the
    removed line back in as the person's edit. It calls this again once it is through."""

    store = repo.store
    if store.meta(PENDING_META_KEY) is not None or worktree_blocks_knowledge_write(repo.root):
        return
    lines = {style: _labelled(store, style, SECTION) for style in live_styles(store)}
    if any(subject_id in lines for _rel, _path, subject_id in repo.rendered_dirty_files()):
        return
    if not record_pending(store, PENDING_META_KEY, lambda: [style for style, own in lines.items() if own]):
        return
    for style, own in lines.items():
        same = [node for node in own if format_line(node).strip() == OLD_FACTORY_LINE]
        if same and _remove(repo, same) and len(same) == len(own):
            clear_pending(store, PENDING_META_KEY, style)


def _remove(repo: KnowledgeRepo, nodes: list) -> bool:
    from ..proposals import apply_proposals

    handles = HandleMap()
    proposals = [{"op": "remove", "id": handles.node_handle(node),
                  "reason": "出厂默认风格的旧 [语气词] 行，改由档案节的 [语气词] 档位管"} for node in nodes]
    report = apply_proposals(proposals, repo=repo, allow_categories=(STYLE,), task_id=TASK_ID,
                             knowledge_read_rev=repo.rev, handles=handles)
    return not report.rolled_back and not report.skipped


# ---- the session -----------------------------------------------------------------------


def _tier_label() -> LabelSpec:
    """The preset's `[语气词]` of the 档案 section: the tiers' names (a test holds them to `filler_tier.TIERS`) and
    what each means."""

    profile = preset_for_category(STYLE).section(TIER_SECTION)
    label = profile.label(LABEL) if profile is not None else None
    assert label is not None
    return label


def _own_tier(store: KnowledgeStore, subject_id: str) -> str:
    """The tier the style's 档案 already states, "" when it states none."""

    return next((str(node.payload.get("text") or "").strip()
                 for node in _labelled(store, subject_id, TIER_SECTION)), "")


def render(repo: KnowledgeRepo, subject_id: str, handles: HandleMap) -> str:
    from ....prompt_compose import load_prompt_template
    from ..render import render_subject

    conventions = preset_for_category(STYLE).section(SECTION)
    assert conventions is not None
    tier = _own_tier(repo.store, subject_id)
    return load_prompt_template(
        "kb_filler_tier_v1.md",
        strict=True,
        entry_text=render_subject(repo.store, subject_id, mode="prompt", handles=handles, alias_row_handle=False),
        old_line="\n".join(format_line(node) for node in _labelled(repo.store, subject_id, SECTION)),
        factory_line=OLD_FACTORY_LINE,
        tier_note=_tier_label().note,
        own_tier=f"这套风格的「档案」节已经写了 `[语气词] {tier}`，是用户定的：`tier` 填 `\"\"`，`line` 按这一档写。" if tier else "",
        max_chars=str(conventions.max_body_chars),
    ).strip()


def read(text: str, repo: KnowledgeRepo, subject_id: str, handles: HandleMap) -> Answer:
    from ..proposals import strip_reasoning

    text = strip_reasoning(text)
    match = _BLOCK_RE.search(text)
    # The object alone, without its tags, says the same thing: small models leave them out at times.
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", (match.group("body") if match else text).strip())
    if match is None and not body.startswith("{"):
        return Answer(broken="回答缺 <filler_migration> 块")
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        data = None
    problem = _problem(data)
    if problem:
        return Answer(broken=f"回答用不了：{problem}")
    store = repo.store
    tier, line, reason = data["tier"], data["line"].strip(), str(data.get("reason") or "").strip()
    if not (tier or line or _own_tier(store, subject_id)):
        # What the user asked for would be gone with nothing in its place.
        return Answer(broken="回答用不了：没定档位，又要删掉整行约定")
    refused: list[str] = []
    proposals: list[dict[str, Any]] = []
    if tier and _own_tier(store, subject_id):
        refused.append(f"档案节已有档位，不改成 {tier}")
    elif tier:
        subject = store.node(subject_id)
        assert subject is not None, subject_id
        proposals.append({"op": "append_lines", "category": STYLE, "entry": handles.node_handle(subject),
                          "section": TIER_SECTION, "content": f"[{LABEL}] {tier}", "reason": reason})
    own = _labelled(store, subject_id, SECTION)
    for i, node in enumerate(own):
        if i or not line:
            proposals.append({"op": "remove", "id": handles.node_handle(node), "reason": reason})
        elif format_line(node).strip() != line:
            proposals.append({"op": "update", "id": handles.node_handle(node), "line": line, "reason": reason})
    # An example with no convention of its label left would roll the batch back.
    for section in EXAMPLE_SECTIONS if not line else data["remove_examples"]:
        proposals.extend({"op": "remove", "id": handles.node_handle(node), "reason": reason}
                         for node in _labelled(store, subject_id, section))
    return Answer(proposals, refused, [f"理由：{reason}"] if reason else [])


def _problem(data: Any) -> str:
    if not isinstance(data, dict):
        return "块里不是一个 JSON 对象"
    tiers = _tier_label().values
    if data.get("tier") not in ("", *tiers):
        return "tier 只能是 " + " / ".join(tiers) + " 或空字符串"
    line = data.get("line")
    if not isinstance(line, str) or (line.strip() and not re.fullmatch(rf"\[{LABEL}\] *\S.*", line.strip())):
        return f"line 要是以 [{LABEL}] 开头的一行，或空字符串"
    examples = data.get("remove_examples")
    if not isinstance(examples, list) or any(section not in EXAMPLE_SECTIONS for section in examples):
        return "remove_examples 只能列 " + "、".join(EXAMPLE_SECTIONS)
    return ""


MIGRATION = StyleMigration(
    task_id=TASK_ID,
    title="语气词改成档位",
    pending_key=PENDING_META_KEY,
    record=record,
    applies=_applies,
    render=render,
    read=read,
    warning=(
        "knowledge-style-filler-line",
        "风格「{key}」的约定里有一行自己写的 [语气词]，写成时还没有语气词档位",
        "整行的语气词、附和留不留按档位（--filler-tier、档案节的 [语气词]，都没写就是配置或「标准」）；"
        "约定里那一行与档位冲突的地方按档位",
    ),
)
