"""What every style migration shares: the pending list, the warning, the LLM call and the write.

Which styles still wait for a migration is a `meta` key per migration, not a schema version: a worktree opening the
main checkout's store read-only would otherwise migrate it past what `dev` code can open. The first open by code
that knows the migration records them; an applied migration crosses its style off, and a correction run naming a
style still on the list warns."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from ..render import HandleMap, format_line
from ..store import KnowledgeStore

if TYPE_CHECKING:
    from ..repo import KnowledgeRepo

COMMAND = "python -m finesub.llm.knowledge migrate-style"
STYLE = "style"


@dataclass(frozen=True)
class Answer:
    """One reply, read and screened."""

    #: what may be written, in the proposal grammar
    proposals: Sequence[Mapping[str, Any]] = ()
    #: what the reply asked for that this migration may not write
    refused: Sequence[str] = ()
    #: lines for the person running it: what was left alone, and why
    notes: Sequence[str] = ()
    #: why the reply cannot be used at all; "" when it can
    broken: str = ""


@dataclass(frozen=True)
class StyleMigration:
    #: the revision's task id
    task_id: str
    #: what it does to a style, as the CLI heads its part of the output
    title: str
    pending_key: str
    #: records the waiting styles in a store that has no `pending_key` yet, once per store
    record: Callable[[KnowledgeRepo], None]
    #: whether a style has anything for this migration to do
    applies: Callable[[KnowledgeStore, str], bool]
    render: Callable[[KnowledgeRepo, str, HandleMap], str]
    #: `read(text, repo, subject_id, handles)`
    read: Callable[[str, KnowledgeRepo, str, HandleMap], Answer]
    #: the warning of a run that uses a waiting style: code, message (`{key}` is the style) and impact
    warning: tuple[str, str, str]

    def waits(self, store: KnowledgeStore, subject_id: str) -> bool:
        return subject_id in pending_styles(store, self.pending_key) and self.applies(store, subject_id)


# ---- the pending list ------------------------------------------------------------------


def live_styles(store: KnowledgeStore) -> list[str]:
    return [s.local_id for s in store.subjects() if s.payload.get("category") == STYLE]


def record_pending(store: KnowledgeStore, key: str, styles: Callable[[], Sequence[str]]) -> bool:
    """Write the list once per store; whether this call did.

    Check and write ride one IMMEDIATE transaction, so two processes opening a store for the first time at once
    write the key once."""

    if store.meta(key) is not None:
        return False
    conn = store.conn
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        # Another process held the write lock past the busy timeout: record on a later open rather than fail
        # this one over a reminder list.
        return False
    try:
        first = store.meta(key) is None
        if first:
            conn.execute("INSERT INTO meta(key, value) VALUES (?, ?)", (key, json.dumps(list(styles()))))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return first


def pending_styles(store: KnowledgeStore, key: str) -> list[str]:
    """Local ids of the styles on a migration's list, in the order they were recorded."""

    raw = store.meta(key)
    return [str(i) for i in json.loads(raw)] if raw else []


def clear_pending(store: KnowledgeStore, key: str, subject_id: str) -> None:
    conn = store.conn
    conn.execute("BEGIN IMMEDIATE")
    try:
        ids = pending_styles(store, key)
        if subject_id in ids:
            conn.execute(
                "UPDATE meta SET value=? WHERE key=?", (json.dumps([i for i in ids if i != subject_id]), key),
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


_warned: set[tuple[str, str, str]] = set()
_warned_lock = threading.Lock()


def warn_if_pending(migration: StyleMigration, repo: KnowledgeRepo, subject_id: str, key: str) -> None:
    """One warning per migration, style and process: a run reads its style once per window."""

    if not migration.waits(repo.store, subject_id):
        return
    mark = (migration.pending_key, str(repo.root), subject_id)
    with _warned_lock:
        if mark in _warned:
            return
        _warned.add(mark)
    from finesub.reporting import current_reporter

    code, message, impact = migration.warning
    current_reporter().warning(
        code,
        message.format(key=key),
        impact=impact,
        action=f"{COMMAND} --subject style/{key}（不带旗标只渲染 prompt，--execute 看提案，--apply 落库）",
    )


# ---- the session -----------------------------------------------------------------------


def run_migration(
    migration: StyleMigration,
    repo: KnowledgeRepo,
    subject_id: str,
    *,
    client,  # type: ignore[no-untyped-def]
    apply: bool = False,
) -> dict[str, Any]:
    """One call for one style. Without ``apply`` nothing is written; with it the admitted proposals go through
    `apply_proposals`, and the style leaves the pending list when the answer was whole and landed clean -- also
    when it changed nothing. ``kept_pending`` says why it stays on otherwise."""

    from ....client import OutputCutOff, reply_cut_off
    from ....routing.config import SESSION_OUTPUT_MAX_TOKENS, LLMRole
    from ..proposals import apply_proposals

    handles = HandleMap()
    read_rev = repo.rev
    prompt = migration.render(repo, subject_id, handles)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE,
        [{"role": "user", "content": prompt}],
        output_reserve=SESSION_OUTPUT_MAX_TOKENS,
        task_group="knowledge",
    )
    if reply_cut_off(result):
        subject = repo.store.node(subject_id)
        surface = subject.payload.get("surface", subject_id) if subject else subject_id
        raise OutputCutOff(f"{migration.task_id} {surface}", result.requested_output_tokens)
    answer = migration.read(result.content, repo, subject_id, handles)
    out: dict[str, Any] = {
        "subject_id": subject_id,
        "proposals": list(answer.proposals),
        "refused": list(answer.refused),
        "notes": list(answer.notes),
        "broken": answer.broken,
    }
    if not apply:
        out["changes"] = _proposed_changes(repo, handles, answer.proposals)
        return out
    before = _lines(repo, subject_id)
    report = apply_proposals(
        answer.proposals, repo=repo, allow_categories=(STYLE,), task_id=migration.task_id,
        knowledge_read_rev=read_rev, handles=handles,
    )
    out["apply_report"] = report.to_dict()
    # What landed, read back from the store: a row the engine skipped (a label already in the section) is in a
    # proposal but not here.
    out["changes"] = _landed_changes(before, _lines(repo, subject_id))
    out["kept_pending"] = (
        "整批回滚" if report.rolled_back
        else answer.broken if answer.broken
        else "有提案被拒收" if answer.refused
        else ""
    )
    if not out["kept_pending"]:
        clear_pending(repo.store, migration.pending_key, subject_id)
    return out


def _lines(repo: KnowledgeRepo, subject_id: str) -> dict[str, tuple[str, str]]:
    """Line id -> (section, text) of a style."""

    out: dict[str, tuple[str, str]] = {}
    for membership in repo.store.children(subject_id):
        node = repo.store.node(membership.child_id)
        if node is not None:
            out[membership.child_id] = (membership.section, format_line(node))
    return out


def _landed_changes(before: Mapping[str, tuple[str, str]], after: Mapping[str, tuple[str, str]]) -> list[str]:
    out = [f"加了（{section}）：{line}" for key, (section, line) in after.items() if key not in before]
    for key, (section, line) in before.items():
        if key not in after:
            out.append(f"删了（{section}）：{line}")
        elif after[key][1] != line:
            out.append(f"改了（{section}）：{line} → {after[key][1]}")
    return out


def _proposed_changes(
    repo: KnowledgeRepo, handles: HandleMap, proposals: Sequence[Mapping[str, Any]],
) -> list[str]:
    out: list[str] = []
    for proposal in proposals:
        if proposal["op"] == "append_lines":
            out.extend(f"加（{proposal['section']}）：{row}"
                       for row in str(proposal["content"]).splitlines() if row.strip())
            continue
        local_id = handles.nodes[str(proposal["id"])][0]
        node = repo.store.node(local_id)
        line = format_line(node) if node is not None else local_id
        out.append(f"删：{line}" if proposal["op"] == "remove" else f"改：{line} → {proposal['line']}")
    return out
