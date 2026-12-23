"""Human maintenance CLI for the knowledge store (plan §8, the step between
3 and 4): ``python -m finesub.llm.knowledge <command>``.

The store is the truth and ``rendered/`` is a cache, so every mutation here
goes through the same machinery the harness uses — the edit round-trip and the
``new``/``retire`` commands feed the shared apply engine (``kind=user``
revisions), ``revert``/``restore`` are the compensating transactions of plan
§2.5. Nothing in this module edits markdown in place.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .base import knowledge_root_path, knowledge_write_lock
from .node.edit import EditError, edit_subject
from .node.envelope import Envelope
from .node.history import RevertError, restore_node, revert_revision
from .node.presets import CATEGORIES
from .node.proposals import translate_model_proposals
from .node.apply import apply_envelope
from .node.repo import AmbiguousName, KnowledgeRepo, rendered_file_name
from .node.store import NotFoundError
from .style import STYLE_CATEGORY, factory_style_lines

_Lines = list[str]


def _repo(args: argparse.Namespace) -> KnowledgeRepo:
    return KnowledgeRepo.open(knowledge_root_path(args.root))


def _role_client(llm_model: list[str] | None):  # type: ignore[no-untyped-def]
    """Production client behind the process-local ``--llm-model`` override.

    ``--llm-model [任务组=]值``（可重复；裸值 = default）installs the runtime
    preferred-bindings overlay on the memoized route loader — config.toml is
    never touched, and every routing consumer in this process (planning,
    preflight, internal clients, resume identity) sees the same override.
    Values are model groups or ROUTE targets (no fallback chain behind the
    pin); bare catalog fact ids are rejected at load. The default ``RoleClient``
    construction keeps loading execution settings itself, which is what already
    guards the round-14 dropped-settings failure."""

    from ..client import RoleClient
    from ..routing.model_routes import install_runtime_preferred, parse_llm_model_args

    install_runtime_preferred(parse_llm_model_args(llm_model))
    return RoleClient()


def _resolve_subject(repo: KnowledgeRepo, name: str):  # type: ignore[no-untyped-def]
    """The single human-facing name->entry step. Ambiguity is reported, never
    resolved by preference: a style and the streamer it is named after are two
    different entries and the user has to say which."""

    try:
        resolved = repo.resolve_qualified(name)
    except AmbiguousName as exc:
        raise SystemExit(f"error: {exc}") from exc
    if resolved is None:
        raise SystemExit(f"error: no entry matches {name!r}")
    return resolved


def _apply_user_proposal(repo: KnowledgeRepo, proposal: dict[str, Any] | list[dict[str, Any]], note: str) -> _Lines:
    ops, report, _drafts, bindings = translate_model_proposals(
        # the human CLI may address every category, including the ones no
        # prompt is wired to yet (`allow_categories` defaults to matchable)
        proposal if isinstance(proposal, list) else [proposal], repo=repo, knowledge_read_rev=repo.rev, bindings=[],
        allow_categories=CATEGORIES,
    )
    lines = [f"skipped: {r.op} {r.entry} — {r.reason}" for r in report.skipped]
    engine_ops = [{k: v for k, v in op.items() if k != "_meta"} for op in ops]
    if not engine_ops:
        return lines or ["nothing to do"]
    envelope = Envelope(
        task_id="knowledge-cli",
        assignment_id="cli",
        context_epoch=0,
        knowledge_read_rev=repo.rev,
        ops=engine_ops,
        handle_bindings=bindings,
        draft_bindings=sorted({op["handle"] for op in engine_ops if op.get("op") == "create" and op.get("handle")}),
    )
    result = apply_envelope(repo.store, envelope, revision_kind="user", note=note)
    if result.rolled_back:
        raise SystemExit(f"error: rolled back — {result.rollback_reason}")
    lines.extend(f"rejected: {reason}" for _, reason in result.rejected_ops)
    repo.refresh_rendered()
    lines.append(f"rev {result.rev}")
    return lines


def _cmd_log(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    rows = repo.store.conn.execute(
        "SELECT * FROM revisions ORDER BY rev DESC LIMIT ?", (args.limit,)
    ).fetchall()
    lines = []
    for row in rows:
        extra = row["note"] or row["task_id"] or ""
        lines.append(f"{row['rev']:>5}  {row['created_at']}  {row['kind']:<8} {extra}")
    return lines or ["(empty store)"]


def _cmd_show(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    resolved = _resolve_subject(repo, args.entry)
    return [repo.entry_text(resolved.subject_id, args.rev).rstrip("\n")]


def _spawn_editor(path: Path) -> None:
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    command = shlex.split(editor) if editor and " " in editor else ([editor] if editor else [])
    if not command:
        command = ["notepad"] if os.name == "nt" else ["vi"]
    subprocess.run([*command, str(path)], check=False)


def _cmd_edit(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    resolved = _resolve_subject(repo, args.entry)
    subject = repo.store.node(resolved.subject_id)
    if args.file:
        new_text = Path(args.file).read_text(encoding="utf-8")
    else:
        current = repo.entry_text(resolved.subject_id)
        with tempfile.TemporaryDirectory(prefix="finesub-kb-edit-") as tmp:
            # The same file name `rendered/` gives the entry, and for the same reasons.
            scratch = Path(tmp) / rendered_file_name(subject)
            scratch.write_text(current, encoding="utf-8")
            _spawn_editor(scratch)
            new_text = scratch.read_text(encoding="utf-8")
    report = edit_subject(repo, subject, new_text)
    if not report.changed:
        return ["no change"]
    lines = [f"rejected: {reason}" for reason in report.rejected]
    lines.append(
        f"rev {report.rev}: +{report.created} lines, ~{report.updated} updated, -{report.removed} removed"
    )
    return lines


def _cmd_new(args: argparse.Namespace) -> _Lines:
    proposals: list[dict[str, Any]] = [{
        "op": "create_entry",
        "category": args.category,
        "entry": args.key,
        "intro": args.intro,
        "entry_type": args.type or "",
        "aliases": args.alias or [],
        "reason": "cli",
    }]
    if args.category == STYLE_CATEGORY:
        # A new style grows on the factory default (owner 2026-10-31): its lines are copied in, and from here
        # on they are the user's own to edit or delete.
        proposals.extend(
            {"op": "append_lines", "category": args.category, "entry": args.key, "section": section,
             "content": "\n".join(lines), "reason": "出厂默认风格"}
            for section, lines in factory_style_lines().items() if lines
        )
    return _apply_user_proposal(_repo(args), proposals, f"cli:new:{args.key}")


def _cmd_retire(args: argparse.Namespace) -> _Lines:
    # resolve here rather than let the proposal do it: the translator resolves
    # by name, and a bare name may belong to two namespaces (`retire 某字幕组`
    # once retired the same-named common entry instead — review 2026-09-02).
    repo = _repo(args)
    resolved = _resolve_subject(repo, args.entry)
    proposal = {
        "op": "retire_entry", "entry": resolved.key, "category": resolved.category,
        "reason": args.reason or "cli",
    }
    if args.merged_into:
        # same treatment as the entry itself: `<类别>/<名字>` is a CLI notion,
        # and content merges into a sibling — never across namespaces
        target = _resolve_subject(repo, args.merged_into)
        if target.category != resolved.category:
            raise SystemExit(
                f"error: 不能并入另一个命名空间的条目"
                f"（{resolved.category}/{resolved.key} → {target.category}/{target.key}）"
            )
        proposal["merged_into"] = target.key
    return _apply_user_proposal(repo, proposal, f"cli:retire:{resolved.key}")


def _cmd_split(args: argparse.Namespace) -> _Lines:
    """One section of an entry into a sub-entry `母·节` -- the same engine
    operation the knowledge update proposes (`split_entry`). Across files in
    `rendered/` a move can only be written as delete-and-recreate, which
    would mint new lines; this keeps them."""

    repo = _repo(args)
    resolved = _resolve_subject(repo, args.entry)
    proposal = {
        "op": "split_entry", "entry": resolved.key, "section": args.section,
        "intro": args.intro, "reason": args.reason or "cli",
    }
    return _apply_user_proposal(repo, proposal, f"cli:split:{resolved.key}/{args.section}")


def _cmd_ack(args: argparse.Namespace) -> _Lines:
    """Accept what the model made of human-edited lines: the current value of
    one marked line (or of every marked line of the entry) becomes the
    human-endorsed one, and its mark goes away (owner 2026-10-01)."""

    from .node.human_marks import AckError, ack_lines, describe

    repo = _repo(args)
    resolved = _resolve_subject(repo, args.entry)
    try:
        acked = ack_lines(repo.store, resolved.subject_id, args.line)
    except AckError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not acked:
        return [f"{resolved.key}: no marked lines"]
    repo.refresh_rendered()
    lines = [f"{resolved.key}: acked {len(acked)} line(s)"]
    lines.extend(
        f"  {mark.line_id}  " + ("（已删除）" if mark.gone else describe(mark, mark.current))
        for mark in acked
    )
    return lines


def _cmd_revert(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    try:
        rev = revert_revision(repo.store, args.rev)
    except (RevertError, NotFoundError) as exc:
        raise SystemExit(f"error: {exc}")
    repo.refresh_rendered()
    return [f"rev {rev}: reverted revision {args.rev}"]


def _cmd_restore(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    try:
        rev = restore_node(repo.store, args.local_id)
    except (NotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}")
    repo.refresh_rendered()
    return [f"rev {rev}: restored {args.local_id}"]


def _cmd_refresh(args: argparse.Namespace) -> _Lines:
    repo = _repo(args)
    repo.refresh_rendered()
    return [f"rendered/ rebuilt at rev {repo.rev}"]


def _cmd_phase_b(args: argparse.Namespace) -> _Lines:
    from .node.phase_b import build_plan, execute_plan, render_plan, write_report

    repo = _repo(args)
    plan = build_plan(repo.store)
    lines = render_plan(plan)
    if args.report:
        lines.append(f"report written: {write_report(plan, args.report)}")
    if not args.execute:
        lines.append("dry-run (pass --execute to apply the conversion)")
        return lines
    if not plan.ops:
        lines.append("nothing to convert")
        return lines
    rev = execute_plan(repo.store, plan)
    repo.refresh_rendered()
    lines.append(f"rev {rev}: converted {len(plan.rows)} row(s) via {len(plan.ops)} op(s)")
    return lines


def _cmd_candidates(args: argparse.Namespace) -> _Lines:
    from .node.candidates import pending_human_reconciled, resolve_candidate

    repo = _repo(args)
    if args.resolve:
        from .node.scan import scan_candidates

        ok = resolve_candidate(
            repo.store, args.resolve, reason=args.reason,
            candidates=scan_candidates(repo.store, repo.rev).candidates,
        )
        return (
            [f"resolved {args.resolve}（resolution=human）"]
            if ok
            else [f"error: no standing decision for key {args.resolve!r}"]
        )
    rows = pending_human_reconciled(repo.store)
    if not rows:
        return ["no pending_human candidates"]
    lines = [f"{len(rows)} pending human decision(s):"]
    for row in rows:
        freshness = row.get("freshness", "current")
        lines.append(
            f"  {row['candidate_key']}  task={row['task_id'] or '?'}  {row['created_at']}"
            + (f"  [{freshness}]" if freshness != "current" else "")
        )
        if row.get("candidate"):
            lines.append(f"    候选：{row['candidate']}")
        if row["reason"]:
            lines.append(f"    判断：{row['reason']}")
        if row.get("missing"):
            lines.append(f"    缺证据：{row['missing']}")
    lines.append("resolve one with: candidates --resolve <key> [--reason …]")
    return lines


def _cmd_verify(args: argparse.Namespace) -> _Lines:
    """Two objects, each with its own session: the term lines the name check is owed (`name_check.py`, which
    checks and corrects the whole line, its Chinese name first) and the profile facts (`verify.py`,
    ``payload:core``), each at most ``--limit``. A session that fails costs only its own object: the other's result
    is still printed and booked, then the command exits 1."""

    from .verify import (
        book_verify_results,
        render_verify_prompt,
        run_verify_session,
        unverified_claims,
    )
    from .name_check import build_claims, due_lines, render_name_check_prompt

    if args.execute and args.apply:
        # a person's pending rendered/ edits go in first: the landing refreshes rendered/, and a later harvest of a
        # file edited before it would read the lines the check corrected as the person's edits back to the old text
        from .node.edit import harvest_rendered_edits_at_run_start

        harvest_rendered_edits_at_run_start(args.root)
    repo = _repo(args)
    claims = unverified_claims(repo.store, limit=args.limit)
    names = build_claims(repo.store, due_lines(repo.store, limit=args.limit))
    lines: _Lines = [f"{len(claims)} unverified fact sentence(s)（没核过的事实句）"]
    for claim in claims:
        lines.append(f"  {claim['claim_id']} [{claim['kind']}] {claim['line']}")
    lines.append(f"{len(names)} term line(s) owed a check（术语行核查，中文定名为主）")
    for name in names:
        lines.append(f"  {name.claim_id} 「{name.subject}」{name.surface}|{name.zh}"
                     + (f"（带着 {name.derived_from} 的定名）" if name.derived_from else ""))
    if not claims and not names:
        return lines
    if not args.execute:
        if claims:
            lines.append(f"dry-run: verify prompt rendered ({len(render_verify_prompt(claims))} chars)")
        if names:
            lines.append(f"dry-run: name-check prompt rendered ({len(render_name_check_prompt(names))} chars)")
        lines.append("--execute 跑校验会话")
        return lines
    client = _role_client(args.llm_model)
    rows: list = []
    checked: list | None = None
    errors: list[str] = []
    if claims:
        try:
            rows = run_verify_session(claims, client=client)
        except Exception as exc:  # either session's failure (a provider's own error type included) spares the other
            errors.append(f"error: {exc}")
    if names:
        checked, failed = _run_name_check(names, client, repo.store)
        if failed:
            errors.append(f"error: name check（中文定名核查）: {failed}")
    for row in rows:
        lines.append(f"  {row['claim_id']} -> {row['verdict']}" + (f" ({row['url']})" if row["url"] else ""))
        # The evidence table stores verdict + source, not the reasoning, so a
        # `refuted` row is only actionable if the contradiction is printed
        # while the session's answer is still in hand.
        if row["verdict"] != "confirmed" and row.get("note"):
            lines.append(f"       note: {row['note']}")
        if row["verdict"] != "confirmed":
            lines.append(f"       line: {row['line']}")
    if args.apply:
        if rows:
            booked = book_verify_results(repo.store, rows, task_id=args.task_id)
            lines.append(f"booked {booked} evidence row(s)")
        if checked is not None:
            lines.extend(_book_name_check(repo, checked, names, task_id=args.task_id, root=args.root))
    else:
        if checked is not None:
            from .name_check import change_text

            by_id = {name.claim_id: name for name in names}
            for row in checked:
                name = by_id[row["claim_id"]]
                said = change_text({**row, "line": f"{name.surface}|{name.zh}"}) if row.get("set") else ""
                lines.append(f"  {row['claim_id']} -> {row['verdict']}" + (f" {said}" if said else "")
                             + (f" ({row['url']})" if row.get("url") else ""))
        lines.append("not booked (--apply to record the evidence rows and land the corrections)")
    if errors:
        raise SystemExit("\n".join([*lines, *errors]))
    return lines


def _run_name_check(names, client, store):  # type: ignore[no-untyped-def]
    """The rows of the check's batches (the route's batch size, `name_check_step.plan_batches`) and why it stopped
    short, or "": a batch that fails (a provider's own error type included) keeps the rows of the batches before
    it. Each batch is checked against the base as it goes (`name_check_step.still_sendable`): the fact-sentence
    session runs first, and a line may change or move out of reach meanwhile."""

    from .name_check import name_check_route, run_name_check_session
    from .name_check_step import LOCAL_BATCH_LINES, NATIVE_BATCH_LINES, plan_batches, still_sendable

    route, why = name_check_route(client)
    if route is None:
        return None, why
    rows: list = []
    for planned in plan_batches(names, NATIVE_BATCH_LINES if route.kind == "native" else LOCAL_BATCH_LINES):
        batch = still_sendable(store, planned)
        if not batch:
            continue
        try:
            rows += run_name_check_session(batch, client=client, route=route).rows
        except Exception as exc:
            return rows or None, str(exc)
    return rows, ""


def _book_name_check(repo: KnowledgeRepo, checked, names, *, task_id: str, root) -> _Lines:  # type: ignore[no-untyped-def]
    """Land the name check as a harness revision, not the user's: a user revision would book `user` evidence on
    every name it set, making each one 人定, never to be checked or corrected again. Each run its own task id, so
    a second check a week later is a second piece of evidence."""

    from datetime import datetime, timezone

    from .name_check import book_name_checks, landing_lines, pending_edits_hold

    run_id = f"{task_id}-zh-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    with knowledge_write_lock(knowledge_root_path(root)) as acquired:
        report = book_name_checks(repo.store, checked, names, task_id=run_id, write=acquired,
                                  hold=pending_edits_hold(repo))
        if acquired:
            repo.refresh_rendered()  # the check notes of rendered/ follow the evidence, not only a revision
    lines = [f"中文定名核查（{run_id}）："]
    lines.extend(f"  {line}" for line in landing_lines(report.to_dict()))
    if not acquired:
        lines.append("  知识库正被另一个进程写，修正没落库；证据已记")
    return lines


def _cmd_repair(args: argparse.Namespace) -> _Lines:
    from ..client import OutputCutOff
    from .node.repair import render_repair_prompt, repair_targets, run_repair_session

    # Material mode moved out to `ingest` (2026-09-01): it is a different
    # task -- arbitrary text distilled into an entry -- and sharing a command
    # with the candidate pass made both harder to describe.
    repo = _repo(args)
    targets = repair_targets(repo)
    if args.subject:
        resolved = _resolve_subject(repo, args.subject)
        targets = {k: v for k, v in targets.items() if k == resolved.subject_id}
    if not targets:
        return ["no repair candidates (run `phase-b` for the deterministic half first)"]
    lines: _Lines = []
    client = None
    if args.execute:
        client = _role_client(args.llm_model)
    for subject_id, candidates in targets.items():
        subject = repo.store.node(subject_id)
        surface = subject.payload.get("surface", subject_id) if subject else subject_id
        lines.append(f"— {surface}: {len(candidates)} candidate(s)")
        if not args.execute:
            prompt = render_repair_prompt(repo, subject_id, candidates=candidates)
            lines.append(f"  dry-run: repair prompt rendered ({len(prompt)} chars); --execute 跑修复会话")
            continue
        try:
            result = run_repair_session(
                repo, subject_id, client=client, candidates=candidates, apply=args.apply,
            )
        except OutputCutOff as exc:
            # Entries before this one are already applied: say so, then stop.
            # Stop, not skip-and-continue: one subject's reply only reaches the
            # model's own ceiling (65k on Gemini) when it degenerates, which is
            # rare enough that a skip would cost an exit-code scheme for nothing.
            raise SystemExit("\n".join([*lines, f"error: {exc}"])) from exc
        if args.apply:
            report = result["apply_report"]
            lines.append(
                f"  applied rev {report.get('rev')}: {len(report.get('applied', []))} op(s),"
                f" {len(report.get('skipped', []))} skipped"
            )
            for row in result.get("candidate_ledger", []):
                resolution = f"（{row['resolution']}）" if row.get("resolution") else ""
                lines.append(f"  candidate {row['candidate']}: {row['status']}{resolution}"
                             + (f" — {row['note']}" if row.get("note") else ""))
        else:
            lines.append("  proposals (not applied; --apply to run them through validate→apply):")
            lines.extend(f"    {row}" for row in result["proposals_text"].splitlines() if row.strip())
    return lines


def _cmd_ingest(args: argparse.Namespace) -> _Lines:
    """Distil a material into one entry.

    The general form of what migration degrades into (owner 2026-09-01): a
    format the mechanical importer cannot read is not force-aligned by special
    cases, it becomes material for this task. Same three stages as every other
    LLM entry point -- no flag renders the prompt, ``--execute`` runs the
    session, ``--apply`` writes through the ordinary validate→apply path.

    ``--prompt`` steers what gets picked up; it does not relax the recording
    standard (``fragment_kb_judgment_v1.md`` rule 0), and the prompt says so.

    ⚠ One entry per run, named by ``--subject``. Material about an entry that
    does not exist yet has no route here -- create it with ``new`` first. That
    is a limit, not a design: routing a material to the right subject (or to
    several) is a judgement call nobody has specified yet.
    """

    from ..client import OutputCutOff
    from .node.repair import render_repair_prompt, run_repair_session

    repo = _repo(args)
    try:
        resolved = repo.resolve_qualified(args.subject)
    except AmbiguousName as exc:
        raise SystemExit(f"error: {exc}") from exc
    if resolved is None:
        raise SystemExit(
            f"error: no entry matches {args.subject!r}"
            " — create it with `new` before ingesting material about it"
        )
    if args.material == "-":
        material = sys.stdin.read()
    else:
        material = Path(args.material).expanduser().read_text(encoding="utf-8")
    if not material.strip():
        raise SystemExit("error: the material is empty")

    lines: _Lines = [
        f"— {resolved.key}: {len(material)} chars of material"
        + ("（带用户交代）" if args.prompt.strip() else "")
    ]
    if not args.execute:
        prompt = render_repair_prompt(
            repo, resolved.subject_id, material=material, user_prompt=args.prompt
        )
        lines.append(
            f"  dry-run: ingest prompt rendered ({len(prompt)} chars); --execute 跑蒸馏会话"
        )
        return lines
    try:
        result = run_repair_session(
            repo, resolved.subject_id, client=_role_client(args.llm_model),
            material=material, user_prompt=args.prompt, apply=args.apply,
            task_id="kb-ingest",
        )
    except OutputCutOff as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not args.apply:
        lines.append("  proposals (not applied; --apply to run them through validate→apply):")
        lines.extend(
            f"    {row}" for row in result["proposals_text"].splitlines() if row.strip()
        )
        return lines
    report = result["apply_report"]
    lines.append(
        f"  applied rev {report.get('rev')}: {len(report.get('applied', []))} op(s),"
        f" {len(report.get('skipped', []))} skipped"
    )
    for row in report.get("skipped", [])[:10]:
        lines.append(f"    skipped: {row}")
    return lines


def _cmd_migrate_style(args: argparse.Namespace) -> _Lines:
    """Bring existing styles up to what moved since they were written (`node/style_migrations`).

    Every style still waiting, each through the migrations it waits for. ``--subject`` names one style; when it
    waits for none it goes through all that apply to it, so one that came from a share, or whose migration was
    reverted, can be redone. Same three stages as `repair`.
    """

    from ..client import OutputCutOff
    from .node.render import HandleMap
    from .node.style_migrations import MIGRATIONS, waiting
    from .node.style_migrations.core import live_styles, run_migration

    from .name_check import pending_edits_hold

    lands = args.execute and args.apply
    if lands:
        # As in the name check: a rendered/ file edited before the landing would be harvested after it as the
        # person's edits back to the old lines.
        from .node.edit import harvest_rendered_edits_at_run_start

        harvest_rendered_edits_at_run_start(args.root)
    repo = _repo(args)
    hold = pending_edits_hold(repo)
    if hold and lands:
        raise SystemExit(f"error: {hold}，迁移没有跑：现在写入，下次收割会把它改回去；先处理这些文件")
    lines: _Lines = [f"{hold}，下面没算上；--apply 会先把它们收进库"] if hold else []
    if args.subject:
        resolved = _resolve_subject(repo, args.subject)
        if resolved.category != STYLE_CATEGORY:
            raise SystemExit(f"error: {args.subject!r} 是 {resolved.category} 条目，不是风格")
        subject_id = resolved.subject_id
        targets = [(subject_id, waiting(repo, subject_id)
                    or [m for m in MIGRATIONS if m.applies(repo.store, subject_id)])]
    else:
        targets = [(style, waiting(repo, style)) for style in live_styles(repo.store)]
    if not any(migrations for _style, migrations in targets):
        return [*lines, "没有待迁移的风格"]
    client = _role_client(args.llm_model) if args.execute else None
    for subject_id, migrations in targets:
        for migration in migrations:
            subject = repo.store.node(subject_id)
            surface = subject.payload.get("surface", subject_id) if subject else subject_id
            lines.append(f"— {surface}：{migration.title}")
            if not args.execute:
                prompt = migration.render(repo, subject_id, HandleMap())
                lines.append(f"  dry-run: 迁移 prompt 已渲染（{len(prompt)} 字）；--execute 跑迁移会话")
                continue
            try:
                result = run_migration(migration, repo, subject_id, client=client, apply=args.apply)
            except OutputCutOff as exc:
                # What came before this one is already applied: say so, then stop (as `repair` does).
                raise SystemExit("\n".join([*lines, f"error: {exc}"])) from exc
            changes = [f"  {row}" for row in result["changes"]] or ["  没有要改的行"]
            if args.apply:
                report = result["apply_report"]
                if report.get("rolled_back"):
                    lines.append(f"  整批回滚：{report.get('rollback_reason')}——处理后重跑")
                else:
                    lines.append(f"  rev {report.get('rev')}")
                    lines.extend(changes)
                if result["kept_pending"]:
                    lines.append(f"  这一项仍算没迁移（{result['kept_pending']}），之后用 --subject 重跑")
                lines.extend(
                    f"  落库时跳过（{row.get('section')}）：{row.get('reason')}" for row in report.get("skipped", [])
                )
            elif result["broken"]:
                lines.append(f"  {result['broken']}")
            else:
                lines.append("  提案（没落库；--apply 才写）：")
                lines.extend(changes)
            lines.extend(f"  拒收：{row}" for row in result["refused"])
            lines.extend(f"  {row}" for row in result["notes"])
    return lines


def _cmd_report(args: argparse.Namespace) -> _Lines:
    from .report import build_report

    return build_report(_repo(args).store, rev=args.rev, subject=args.subject, min_exposures=args.min_exposures)


def _cmd_glossary_fetch(args: argparse.Namespace) -> _Lines:
    from .. import glossary_store

    try:
        glossary = glossary_store.fetch(args.root, args.game)
    except glossary_store.GlossaryError as exc:
        raise SystemExit(f"error: {exc}") from exc
    return [f"installed {glossary_store.QUALIFIER}{glossary.game}: {sum(t.matched for t in glossary.terms)} names"
            f" ({sum(t.rare and not t.skip for t in glossary.terms)} less common ones kept unused), built {glossary.built}"]


# ``verify`` is deliberately NOT here: it only inserts evidence rows, which
# are lock-free telemetry by design (busy_timeout), and holding the write
# lock through a web-search session would block real writers for minutes.
_MUTATING = {"edit", "new", "retire", "split", "ack", "revert", "restore", "phase-b", "repair",
             "candidates", "ingest", "migrate-style", "glossary"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from ..routing.model_routes import add_routing_arguments
    from .report import add_report_arguments

    parser = argparse.ArgumentParser(
        prog="python -m finesub.llm.knowledge",
        description="Human maintenance for the knowledge store (SQLite truth, rendered/ cache).",
    )
    parser.add_argument("--root", default=None, help="knowledge root (default: resolved runtime root)")
    sub = parser.add_subparsers(dest="command", required=True)

    log = sub.add_parser("log", help="list revisions, newest first")
    log.add_argument("-n", "--limit", type=int, default=20)
    log.set_defaults(func=_cmd_log)

    show = sub.add_parser("show", help="print one entry (human projection)")
    show.add_argument("entry")
    show.add_argument("--rev", type=int, default=None)
    show.set_defaults(func=_cmd_show)

    edit = sub.add_parser("edit", help="edit one entry via $EDITOR round-trip")
    edit.add_argument("entry")
    edit.add_argument("--file", help="take the edited text from this file instead of an editor")
    edit.set_defaults(func=_cmd_edit)

    new = sub.add_parser("new", help="create an entry from the preset skeleton")
    new.add_argument("category", choices=CATEGORIES)
    new.add_argument("key")
    new.add_argument("--intro", required=True)
    new.add_argument("--type", help="common entry type（游戏/动画/社区/其他）")
    new.add_argument("--alias", action="append")
    new.set_defaults(func=_cmd_new)

    retire = sub.add_parser("retire", help="retire an entry (memberships close with it)")
    retire.add_argument("entry")
    retire.add_argument("--merged-into")
    retire.add_argument("--reason")
    retire.set_defaults(func=_cmd_retire)

    split = sub.add_parser(
        "split", help="split one section of an entry off into a sub-entry 「条目·节名」",
    )
    split.add_argument("entry")
    split.add_argument("section")
    split.add_argument("--intro", required=True, help="the sub-entry's one-line intro")
    split.add_argument("--reason")
    split.set_defaults(func=_cmd_split)

    ack = sub.add_parser(
        "ack",
        help="accept the current value of human-edited lines the model changed (clears their marks)",
    )
    ack.add_argument("entry")
    ack.add_argument(
        "line", nargs="?", default=None,
        help="the id a mark shows (行 … / 条目头 …); omit to ack every mark of the entry",
    )
    ack.set_defaults(func=_cmd_ack)

    revert = sub.add_parser("revert", help="compensating transaction undoing one revision")
    revert.add_argument("rev", type=int)
    revert.set_defaults(func=_cmd_revert)

    restore = sub.add_parser("restore", help="bring a retired node back under the same id")
    restore.add_argument("local_id")
    restore.set_defaults(func=_cmd_restore)

    refresh = sub.add_parser("refresh", help="rebuild the rendered/ markdown cache")
    refresh.set_defaults(func=_cmd_refresh)

    phase = sub.add_parser(
        "phase-b",
        help="§8 Phase B: deterministic conversion of the v1 archive shape into the v3 grammar",
    )
    phase.add_argument("--execute", action="store_true", help="apply the conversion")
    phase.add_argument("--report", help="write phase-b.json / phase-b.md into this directory")
    phase.set_defaults(func=_cmd_phase_b)

    candidates = sub.add_parser(
        "candidates",
        help="candidate decision ledger: list pending_human rows / resolve one",
    )
    candidates.add_argument("--resolve", metavar="KEY", default="",
                            help="mark this candidate_key resolved (resolution=human)")
    candidates.add_argument("--reason", default="", help="optional human note for --resolve")
    candidates.set_defaults(func=_cmd_candidates)

    verify = sub.add_parser(
        "verify",
        help="§11.4 verification task: web-check unevidenced term/note claims and unchecked Chinese names"
             " (dry-run by default)",
    )
    verify.add_argument("--limit", type=int, default=20)
    verify.add_argument("--execute", action="store_true", help="run the native-search session (spends quota)")
    add_routing_arguments(verify)
    verify.add_argument("--apply", action="store_true",
                        help="book the sessions' evidence rows and land the name check's corrections")
    verify.add_argument("--task-id", default="kb-verify")
    verify.set_defaults(func=_cmd_verify)

    repair = sub.add_parser(
        "repair",
        help="§11.3 repair task: the LLM half of the second pass (dry-run by default)",
    )
    repair.add_argument("--subject", help="restrict to one entry")
    repair.add_argument("--execute", action="store_true", help="run the repair session (spends quota)")
    add_routing_arguments(repair)
    repair.add_argument("--apply", action="store_true", help="apply the proposals through validate→apply")
    repair.set_defaults(func=_cmd_repair)

    ingest = sub.add_parser(
        "ingest",
        help="distil a material (notes, a page you saved) into one entry (dry-run by default)",
    )
    ingest.add_argument("--subject", required=True, help="the entry the material is about")
    ingest.add_argument(
        "--material", required=True, help="path to the material, or - to read stdin"
    )
    ingest.add_argument(
        "--prompt", default="",
        help="what you want out of it; steers WHAT is picked up, never the recording standard",
    )
    ingest.add_argument("--execute", action="store_true", help="run the session (spends quota)")
    add_routing_arguments(ingest)
    ingest.add_argument("--apply", action="store_true", help="apply the proposals through validate→apply")
    ingest.set_defaults(func=_cmd_ingest)

    migrate = sub.add_parser(
        "migrate-style",
        help="bring styles written earlier up to the current factory default and tiers (dry-run by default)",
    )
    migrate.add_argument("--subject", help="one style (default: every style still waiting)")
    migrate.add_argument("--execute", action="store_true", help="run the session (spends quota)")
    add_routing_arguments(migrate)
    migrate.add_argument("--apply", action="store_true", help="apply the proposals through validate→apply")
    migrate.set_defaults(func=_cmd_migrate_style)

    report = sub.add_parser(
        "report", help="read-only signals report: what matched, landed and held up, per entry (no model calls)")
    add_report_arguments(report)
    report.set_defaults(func=_cmd_report)

    glossary = sub.add_parser("glossary", help="game glossaries (official name lists kept beside the knowledge base)")
    glossary_sub = glossary.add_subparsers(dest="glossary_command", required=True)
    fetch = glossary_sub.add_parser(
        "fetch", help="download a game's published glossary and install it, replacing the one installed")
    fetch.add_argument("game", help="the game's name or an alias, e.g. 原神 or genshin")
    fetch.set_defaults(func=_cmd_glossary_fetch)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """The maintenance CLI.

    The reporter is bound HERE rather than in the ``__main__`` block below:
    the documented invocation is ``python -m finesub.llm.knowledge``, which
    enters through the package's ``__main__.py`` and calls this function, so a
    binding in this module's own guard would never run. Without it the
    knowledge layer's warnings -- an unparseable hand edit, a skipped harvest
    -- are handed to the silent thread-local default and vanish.
    """

    from finesub.reporting import reporting_to, terminal_reporter

    with reporting_to(terminal_reporter()):
        return _main(argv)


def _main(argv: list[str] | None) -> int:
    args = parse_args(argv)
    # Unconditional overlay install at the entry (review 2026-08-28 P2-5):
    # commands without --llm-model pass an empty table, which CLEARS any
    # override a previous in-interpreter invocation installed — the lifecycle
    # rule every entry point follows.
    from ..routing.model_routes import install_runtime_routing

    install_runtime_routing(args)
    handler: Callable[[argparse.Namespace], _Lines] = args.func
    try:
        if args.command in _MUTATING:
            root = knowledge_root_path(args.root)
            with knowledge_write_lock(root) as acquired:
                if not acquired:
                    print("error: knowledge base is locked by another process", file=sys.stderr)
                    return 1
                lines = handler(args)
        else:
            lines = handler(args)
    except EditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return 1
        raise
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
