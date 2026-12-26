"""Unified knowledge update: one entry point for both evidence modes.

Replaces the old ``task_auto`` / ``post_task`` split (docs/
knowledge.md). Evidence is structured — per-window CSV packs
plus aggregated ``task_update_feedback`` — instead of a raw artifact dump;
providing ``--refined-srt`` switches from the ``artifacts_only`` prompt to the
``refined_aligned`` one (which alone sees the refined subtitles, and alone
may propose into the run's style entry).

The stage opens with the name check (`name_check_step.py`): the 未核 Chinese names this task's searches recorded
are checked and landed before any proposal. A correct-only task runs that step alone.

Multi-chunk tasks (window material over the chunk budget, `_plan_chunks`) apply sequentially: each
chunk's proposals land in the knowledge base before the next chunk's entry
excerpt is rendered, and an apply ledger (``knowledge-update-chunks.jsonl``
in the task artifact dir) makes reruns skip already-applied chunks instead of
double-appending history.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import uuid
from typing import Any, Callable, Collection, Dict, List, Mapping, Sequence

from finesub import jsonl
from finesub.reporting import current_reporter

from ..client import (
    GeminiPromptBlockedError,
    RoleClient,
    extract_finish_reason,
    extract_token_distribution,
    is_prompt_blocked,
    validation_retry_sampling_kwargs,
)
from ..routing.config import LLMRole, SESSION_OUTPUT_MAX_TOKENS, planning_limits_for
from ..correction_mode import recorded_choice
from ..content_filter import (
    ContentFilterExhaustedError,
    run_injection_ladder,
    split_rendered_search_block,
)
from ..exchange_log import ExchangeLogger, messages_to_text
from ..exchange_metadata import llm_exchange_metadata
from .base import (
    DEFAULT_KNOWLEDGE_ROOT,
    append_task_artifact,
    knowledge_write_lock,
    load_index_texts,
    worktree_blocks_knowledge_write,
)
from .entries import (
    ENTRY_EXCERPT_BLOCK_MAX_TOKENS,
    EntrySelection,
    pin_style_entries,
    render_kb_entry_excerpt,
    select_kb_entries,
)
from .style import resolve_style_keys
from .name_check_step import run_name_check_step
from .node.proposals import (
    CAS_DROPPED_REASON,
    HIDDEN_LABEL_HELD,
    LineGate,
    apply_model_proposals,
    hidden_label_gate,
    has_proposals_block,
    parse_model_proposals,
)
from .node.repo import KnowledgeRepo
from .materials import (
    KnowledgeChunk,
    KnowledgeMaterials,
    MODE_REFINED_ALIGNED,
    build_knowledge_materials,
    plan_knowledge_chunks,
)
from ..style_tiers import TIER_HELD, tier_line_gate
from ..prompt_compose import PROMPT_VERSION, load_prompt_template
from ..prompts import (
    build_knowledge_proposal_repair_messages,
    build_knowledge_update_messages,
)
from ..token_budget import default_token_counter, TokenCounter
from ..token_books import append_call_error, call_trace, error_fields


CHUNK_LEDGER_FILENAME = "knowledge-update-chunks.jsonl"
#: The re-ask after an answer whose proposals do not read, carrying the reason.
RETRY_TEMPLATE = "knowledge_update_retry_v1.md"


def _parse_retries(retries: int | None) -> int:
    """How many times an answer that does not read is asked again, with the reason: the correction windows'
    `max_retries_per_window`, as pass 3 has it."""
    from ...settings import MAX_RETRIES_PER_WINDOW

    return MAX_RETRIES_PER_WINDOW.resolve(retries)


def _next_attempt(
    messages: Sequence[Mapping[str, Any]], reply: str, error: str, *, room: int, counter: TokenCounter
) -> tuple[List[Dict[str, Any]], bool]:
    """The next attempt's messages and whether they go out blind. The re-ask carries the reply that did not
    read; one cut off at the output cap, on a prompt near the top of the planned input (``room`` is what is
    left of it), would no longer fit the candidates and fail the whole update. Then the first exchange goes
    again as it was, the seed line telling the two requests apart."""
    retry = _retry_messages(messages, reply, error)
    if not reply.strip() or counter.count_text(reply) + counter.count_text(retry[-1]["content"]) > room:
        return [dict(message) for message in messages], True
    return retry, False


def _record_call_error(
    artifact_path: Path | None, task_id: str, exc: BaseException, attempts: Mapping[str, Any], **where: Any
) -> None:
    """A knowledge-update call that raised: where (session, chunk, attempt), what, and the call's attempts
    (``attempts``: `api_attempts`, `execution_attempts`, `route_decision`)."""
    append_task_artifact(
        artifact_path,
        kind="knowledge_update_call_error",
        task_id=task_id,
        payload={
            **where,
            **error_fields(exc),
            "api_attempts": list(attempts.get("api_attempts") or []),
            "execution_attempts": list(attempts.get("execution_attempts") or []),
            "route_decision": dict(attempts.get("route_decision") or {}),
        },
    )


def _retry_messages(messages: Sequence[Mapping[str, Any]], reply: str, error: str) -> List[Dict[str, Any]]:
    """The first exchange, the reply that did not read and the reason: each re-ask replaces the last one's
    turns rather than piling them up. An empty reply (thoughts only, or blocked) is no turn to send back:
    the first exchange goes again as it was."""
    if not reply.strip():
        return [dict(message) for message in messages]
    return [
        *[dict(message) for message in messages],
        {"role": "assistant", "content": reply},
        {"role": "user", "content": load_prompt_template(RETRY_TEMPLATE, strict=True, error=error)},
    ]


def _validate_knowledge_update_jsonl(text: str) -> None:
    """Raise ValueError if a line of the `<knowledge_proposals>` block is not a JSON object.

    Read by the parser that commits the proposals (`parse_model_proposals`), so the
    retry fires exactly when the commit would skip a line as invalid. The answer may
    carry other blocks -- `<style_marks>` in a refined update
    with a pinned style -- which are read elsewhere (`style_marks.py`) and
    never make the answer invalid here.
    """

    invalid = [p.get("raw", "") for p in parse_model_proposals(text) if p.get("op") == "__invalid__"]
    if invalid:
        where = (
            "`<knowledge_proposals>` 块里"
            if has_proposals_block(text)
            else "回答里没有闭合的 `<knowledge_proposals>` 块，整段当块读，"
        )
        raise ValueError(f"{where}有 {len(invalid)} 行不是 JSON 对象，第一行是 {invalid[0][:120]!r}")


# ---------------------------------------------------------------------------
# Path derivation (mirrors stages.default_pipeline_paths)


RESEARCH_CONTEXT_SUFFIX = "-research-context.json"


def research_context_filename(stem: str) -> str:
    return f"{stem}{RESEARCH_CONTEXT_SUFFIX}"


def research_context_in_artifact_dir(artifact_dir: str | Path, stem: str) -> Path:
    """Canonical research-context path: under the task artifact directory."""

    return Path(artifact_dir).expanduser().resolve() / research_context_filename(stem)


def ensure_research_context_path(
    *,
    artifact_dir: str | Path,
    stem: str,
    run_dir: str | Path | None = None,
) -> Path:
    """Return the artifact-dir path; migrate a legacy run-root sibling if present.

    Legacy layout kept ``<run_dir>/<stem>-research-context.json`` next to the
    SRT. New layout writes under ``artifact_dir``. If only the legacy file
    exists, it is moved once so subsequent reads hit the canonical location.
    """

    preferred = research_context_in_artifact_dir(artifact_dir, stem)
    if preferred.exists():
        return preferred
    legacy_root = Path(run_dir).expanduser().resolve() if run_dir else preferred.parent.parent
    legacy = legacy_root / research_context_filename(stem)
    if legacy.exists() and legacy.resolve() != preferred.resolve():
        preferred.parent.mkdir(parents=True, exist_ok=True)
        legacy.replace(preferred)
        current_reporter().debug(
            "migrated research context",
            {"from": str(legacy), "to": str(preferred)},
        )
        return preferred
    return preferred


def derive_task_paths(final_srt: str | Path) -> Dict[str, Path]:
    """Sibling artifact paths from the standard final SRT path."""

    srt_path = Path(final_srt).expanduser().resolve()
    base = srt_path.with_suffix("")
    artifact_dir = base.with_name(f"{base.name}.llm-artifacts")
    return {
        "final_srt": srt_path,
        "stable_json": base.with_name(f"{base.name}-stable.json"),
        "annotated_csv": base.with_name(f"{base.name}-annotated.csv"),
        "artifact_dir": artifact_dir,
        "research_context": research_context_in_artifact_dir(artifact_dir, base.name),
    }


# --- B': feeding dropped proposals back to the model ----------------------------

#: How many entries a repair round may carry. The round exists to re-decide a
#: handful of dropped lines, not to re-run the task: more than this is better
#: served by rerunning the whole chunk.
MAX_REPAIR_ENTRIES = 6

#: Skip reasons whose outcome is already right: what the op would have written is there (a line, an item, the
#: entry a `create_entry` names, an unchanged line or intro). A rename or move onto a taken key is a real
#: rejection and says otherwise, and so does "<field> missing or unchanged", which mostly means missing.
_ALREADY_THERE = ("already present", "duplicated in batch", "entry already exists", "no change", "intro unchanged")
#: The skips this task's own gate makes on changes it may not make at all, not ones to re-decide: a tier line
#: without the user's task summary (`style_tiers.tier_line_gate`), a line only people write
#: (`node.proposals.hidden_label_gate`). A tier line moved or put outside 档案 goes back to the model.
_HELD = (TIER_HELD, HIDDEN_LABEL_HELD)


def _style_line_gate(user_summary: bool) -> LineGate:
    """This task's hold on style lines: the lines only people write, then the tier line."""

    tier = tier_line_gate(user_summary)
    return lambda change: hidden_label_gate(change) or tier(change)


def _is_conflict(record: Mapping[str, Any]) -> bool:
    reason = str(record.get("reason") or "")
    return "conflict" in reason or "已被占用" in reason or "并发" in reason


def _is_rejection(record: Mapping[str, Any]) -> bool:
    """A skip the model can put right: a malformed op, a handle or parent that is not there, a line the
    grammar refuses. Not a conflict (another writer's doing), not an op whose content is already there."""

    reason = str(record.get("reason") or "")
    return bool(reason) and not _is_conflict(record) and not any(text in reason for text in _ALREADY_THERE) \
        and reason not in _HELD


def _entry_pairs(report: Mapping[str, Any], keep: Callable[[Mapping[str, Any]], bool]) -> List[tuple[str, str]]:
    pairs: List[tuple[str, str]] = []
    for record in report.get("skipped", []):
        pair = (str(record.get("category") or ""), str(record.get("entry") or ""))
        if keep(record) and pair[1] and pair not in pairs:
            pairs.append(pair)
    return pairs


def conflicted_entries(report: Mapping[str, Any]) -> List[tuple[str, str]]:
    """(category, entry) pairs whose proposals a concurrent writer took.

    Reads the report's own skipped records rather than the engine's conflict
    rows: the records name the ENTRY, which is what a repair round has to
    re-render, while a conflict row names an internal entity id.
    """

    if not report.get("conflicts") or report.get("rolled_back"):
        return []
    return _entry_pairs(report, _is_conflict)[:MAX_REPAIR_ENTRIES]


def rejected_entries(report: Mapping[str, Any]) -> List[tuple[str, str]]:
    """(category, entry) pairs with a proposal the apply layer rejected (`_is_rejection`), those the folded batch
    failed on (``整批校验：…``) included. A rolled-back envelope is left to the warning: the knowledge update
    rejects what it can trace to an op, so what still rolls back is a problem no proposal of the batch explains."""

    if report.get("rolled_back"):
        return []
    return _entry_pairs(report, _is_rejection)[:MAX_REPAIR_ENTRIES]


def _dropped_rows_text(
    report: Mapping[str, Any],
    pairs: Sequence[tuple[str, str]],
    *,
    keep: Callable[[Mapping[str, Any]], bool],
    proposal_text: str = "",
) -> str:
    """The dropped lines, VERBATIM, each under the reason it was dropped.

    The proposal itself, not a summary of it: an op name and an entry name are
    not something a model can re-decide from -- it would have to invent what it
    had wanted to write (reviewer 2026-08-31 P1). The original JSON carries the
    `content` it proposed AND the `reason` it gave for it, which is also why
    this round does not need the chunk's material injected a second time.
    """

    wanted = set(pairs)
    proposals = parse_model_proposals(proposal_text) if proposal_text else []
    shown: set[int] = set()
    rows: List[str] = []
    for record in report.get("skipped", []):
        pair = (str(record.get("category") or ""), str(record.get("entry") or ""))
        if pair not in wanted or not keep(record):
            continue
        section = str(record.get("section") or "")
        reason = str(record.get("reason") or "")
        head = (
            f"- {pair[0]}/{pair[1]}：`{record.get('op', '')}`"
            f"{('（' + section + ' 小节）') if section else ''}"
            # the section heading already says a concurrent write took it (cold read round 4, P477)
            + (f" —— {reason}" if reason and reason != CAS_DROPPED_REASON else "")
        )
        # Only the proposal this record came from: the entry's other proposals landed, and quoting them here
        # would invite the model to send them again. By the index the record carries; failing that, same entry,
        # op and section where both name one, the whole entry's only when no proposal matches.
        own = record.get("proposal", -1)
        if isinstance(own, int) and 0 <= own < len(proposals):
            matches = [own]
        else:
            same_entry = [index for index, proposal in enumerate(proposals)
                          if (str(proposal.get("category") or ""), str(proposal.get("entry") or "")) == pair]
            same_op = [index for index in same_entry
                       if str(proposals[index].get("op") or "") == str(record.get("op") or "")]
            in_section = [index for index in same_op if str(proposals[index].get("section") or "") == section]
            matches = in_section or same_op or same_entry
        for index in matches:
            if index not in shown:
                shown.add(index)
                head += f"\n  你原来提的：`{json.dumps(proposals[index], ensure_ascii=False, sort_keys=True)}`"
        rows.append(head)
    return "\n".join(rows)


def repair_knowledge_proposals(
    report: Mapping[str, Any],
    *,
    knowledge_root: str | Path,
    llm_client: RoleClient,
    counter: TokenCounter,
    task_summary: str,
    read_rev: int,
    task_id: str,
    apply_task_id: str,
    source: str,
    difficulty: str,
    sampling: Mapping[str, Any],
    artifact_path: Path | None,
    proposal_text: str = "",
    exchange_logger: ExchangeLogger | None = None,
    session: str = "knowledge-proposal-repair",
    line_gate: LineGate | None = None,
    retries: int | None = None,
    avoid_models: Collection[str] = (),
    write_id: str = "",
) -> Dict[str, Any] | None:
    """One repair round for the proposals that did not land: those a concurrent
    writer displaced (B') and those the apply layer rejected.

    The model is shown which of its lines were dropped and why -- for a
    conflict also what it read (``read_rev``) and that the store moved on --
    then asked to re-decide only those against the current contents: a patch,
    since everything else is already committed. The entries are rendered in the
    same prompt projection the main round used, at the current revision, and
    the handle map that comes with them is what the second envelope binds to:
    the model can only reference versions it has now been shown, which is
    exactly the CAS precondition a conflict failed the first time.

    Best effort by construction. The main proposals are already committed; a
    repair that errors, returns nothing, or is refused leaves the run exactly
    where a run without it would have been, so every failure here is a warning.
    One round only: what it gets rejected stays in its report. An answer that does not read is asked again
    with the reason, up to ``retries`` times (`_parse_retries`), as the main round is. ``line_gate``: the
    main round's hold on some lines (`_style_line_gate`), applied to this round too. ``write_id``: the chunk
    intent's (`_revision_of_write`), on this round's revision too: a chunk whose main round landed nothing and whose
    repair did is recognized on a resume as well.
    """

    conflicts = conflicted_entries(report)
    if not conflicts and not rejected_entries(report):
        return None
    repo = KnowledgeRepo.open(knowledge_root)
    current_rev = repo.rev
    if conflicts and current_rev - read_rev <= (1 if report.get("rev") is not None else 0):
        # No FOREIGN revision since the read -- at most the main apply's own
        # commit landed. (`current_rev <= read_rev` alone missed this: the
        # main apply bumps the rev whenever it commits, competitor or not, so
        # it never held for a committed apply: reviewer 2026-08-31 P3.) The
        # drops collided with the model's own lines, and a repair round would
        # only show it what it just wrote; a competitor's write is what B'
        # exists for.
        conflicts = []
    # One entry can have both kinds: each section shows that entry's records of its own kind.
    pairs = list(dict.fromkeys([*conflicts, *rejected_entries(report)]))[:MAX_REPAIR_ENTRIES]
    conflicts = [pair for pair in conflicts if pair in pairs]
    rejected = [pair for pair in rejected_entries(report) if pair in pairs]
    if not pairs:
        return None
    block, handles = render_kb_entry_excerpt(
        [
            EntrySelection(category=category, key=key, score=0.0, exists=True)
            for category, key in pairs
        ],
        knowledge_root,
        count_tokens=counter.count_text,
        rev=current_rev,
        ask_to_compress=False,
    )
    messages = build_knowledge_proposal_repair_messages(
        task_summary=task_summary,
        read_rev=read_rev,
        current_rev=current_rev,
        conflict_rows=_dropped_rows_text(report, conflicts, keep=_is_conflict, proposal_text=proposal_text),
        rejected_rows=_dropped_rows_text(report, rejected, keep=_is_rejection, proposal_text=proposal_text),
        kb_entries=block.text,
    )
    def _failed(exc: BaseException) -> Dict[str, Any]:
        current_reporter().warning(
            "knowledge-proposal-repair-failed",
            f"提案回喂轮失败：{type(exc).__name__}: {exc}",
            impact="被丢弃的提案保持丢弃，其余照常落库",
            action="重跑该任务即可（材料与 ledger 未变）",
        )
        return {"attempted": True, "error": f"{type(exc).__name__}: {exc}"}

    attempt_messages: List[Dict[str, Any]] = list(messages)
    for attempt in range(_parse_retries(retries) + 1):
        try:
            result = llm_client.complete(
                LLMRole.GENERAL_CAPABLE,
                attempt_messages,
                output_reserve=SESSION_OUTPUT_MAX_TOKENS,
                task_group="knowledge",
                difficulty=difficulty,
                agent_task_extras={
                    "knowledge_root": str(knowledge_root),
                    "knowledge_identity": f"rev:{current_rev}",
                    "kb_tools": "propose",
                    "kb_handle_bindings": handles.bindings(),
                    "kb_signal_task": task_id or "manual",
                    "kb_signal_window": "proposal-repair",
                    "kb_size_notice": False,
                },
                avoid_models=avoid_models,
                **(dict(sampling) if attempt == 0 else validation_retry_sampling_kwargs(attempt, repair=True)),
            )
        except Exception as exc:  # noqa: BLE001 -- see the docstring
            append_call_error(artifact_path, "knowledge_proposal_repair_call_error", task_id,
                              f"{session}-attempt{attempt}", exc)
            return _failed(exc)
        if artifact_path is not None:
            # Every call, the ones whose answer did not read included: each was paid for.
            append_task_artifact(
                artifact_path,
                kind="knowledge_proposal_repair_response",
                task_id=task_id,
                payload={"call": f"{session}-attempt{attempt}", "model": result.model,
                         "usage": extract_token_distribution(result.raw_response),
                         **call_trace(result, prompt_version=PROMPT_VERSION)},
            )
        if exchange_logger is not None:
            # Before validation on purpose: the round that fails to validate is
            # precisely the one someone reads back, and logging only successes
            # left it with no record at all (reviewer 2026-08-31 P3).
            exchange_logger.log(
                session if attempt == 0 else f"{session}-attempt{attempt}",
                messages=attempt_messages,
                response_text=result.content,
                metadata=llm_exchange_metadata(
                    result, session=session, read_rev=read_rev, current_rev=current_rev
                ),
            )
        try:
            _validate_knowledge_update_jsonl(result.content)
        except ValueError as exc:
            parse_error: BaseException = exc
            attempt_messages = _retry_messages(messages, result.content, str(exc))
            continue
        break
    else:
        return _failed(parse_error)
    try:
        repair_report = apply_model_proposals(
            result.content,
            repo=repo,
            task_id=f"{apply_task_id}#repair",
            knowledge_read_rev=current_rev,
            handles=handles,
            assignment_id=f"{source}:repair",
            write_id=write_id,
            line_gate=line_gate,
            invalid_ops="reject",  # what it gets rejected stays in its report: one round only
        ).to_dict()
    except Exception as exc:  # noqa: BLE001 -- see the docstring
        return _failed(exc)
    if artifact_path is not None:
        append_task_artifact(
            artifact_path,
            kind="knowledge_proposal_repair",
            task_id=task_id,
            payload={
                "read_rev": read_rev,
                "current_rev": current_rev,
                "conflicted_entries": [list(pair) for pair in conflicts],
                "rejected_entries": [list(pair) for pair in rejected],
                "report": repair_report,
            },
        )
    repair_report["attempted"] = True
    repair_report["read_rev"] = read_rev
    repair_report["current_rev"] = current_rev
    applied = len(repair_report.get("applied", []))
    current_reporter().debug(
        "knowledge proposal repair",
        {"conflicted": len(conflicts), "rejected": len(rejected), "reapplied": applied,
         "rev": repair_report.get("rev")},
    )
    return repair_report

# ---------------------------------------------------------------------------
# Apply ledger (chunk idempotency)


def _sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _task_fingerprint(
    *,
    mode: str,
    task_summary: str,
    refined_text: str,
    chunk_token_budget: int,
    difficulty: str = "quality",
    execution_identity_override: Mapping[str, Any] | None = None,
) -> str:
    """Audit identity for the run that produced ledger rows.

    Reuse does not compare this value; applied material hashes are the
    idempotency boundary.
    """

    from ..routing.execution_policy import execution_identity

    payload = json.dumps(
        {
            "prompt_version": PROMPT_VERSION,
            "mode": mode,
            "task_summary": task_summary,
            "refined_sha": _sha256(refined_text) if refined_text else "",
            "chunk_token_budget": chunk_token_budget,
            # Kept for provenance only; it is not an invalidation key.
            "difficulty": difficulty,
            "execution_identity": dict(
                execution_identity_override or execution_identity()
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return _sha256(payload)


def _chunk_input_hash(
    chunk: KnowledgeChunk,
    materials: KnowledgeMaterials,
    style_keys: Sequence[str] = (),
) -> str:
    """Chunk identity for the ledger: stable material text, plus the style
    entry this run may write into.

    Excludes the KB-entry excerpt on purpose — it changes as earlier chunks
    apply, and a rerun must still recognize an already-applied chunk. The
    STYLE is different: rerunning the same material against another style is a
    different question ("what does this material say about style B?"), and
    without it here the second run is skipped as already-applied and B never
    receives a single proposal (review 2026-09-02). This is the knowledge
    task's identity only — correction windows still do not invalidate on a
    style change (`docs/llm_harness_behavior/resume-and-invalidation.md`「失效键白名单与故意排除项」).
    """

    payload: dict[str, Any] = {
        "packs": chunk.packs_text(),
        "general_context": materials.general_context,
        "research_feedback": materials.feedback.research_slice_text(),
    }
    if style_keys:
        # omitted when empty: a chunk applied before styles existed keeps its
        # identity and is still recognized as applied
        payload["style"] = list(style_keys)
    return _sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _load_chunk_ledger(path: Path) -> Dict[str, Dict[str, Any]]:
    """Applied-chunk records keyed by structural material hash.

    The task fingerprint remains in each row as audit metadata, but is not a
    reuse gate: changing model, prompt, difficulty, or chunk sizing must never
    apply already-committed knowledge a second time.
    """

    records: Dict[str, Dict[str, Any]] = {}
    for record in jsonl.iter_records(path):
        status = str(record.get("status") or "applied")
        if status not in {"applied", "recovered_after_commit"}:
            continue
        input_hash = record.get("input_hash")
        if isinstance(input_hash, str) and input_hash:
            records[input_hash] = record
    return records


def _load_pending_chunk_intents(path: Path) -> Dict[str, Dict[str, Any]]:
    """Latest uncompleted write-ahead records, keyed by chunk input hash."""

    pending: Dict[str, Dict[str, Any]] = {}
    for record in jsonl.iter_records(path):
        input_hash = record.get("input_hash")
        if not isinstance(input_hash, str) or not input_hash:
            continue
        status = str(record.get("status") or "applied")
        if status == "intent":
            pending[input_hash] = record
        elif status in {"applied", "recovered_after_commit"}:
            pending.pop(input_hash, None)
    return pending


def _append_chunk_ledger(path: Path, record: Dict[str, Any]) -> None:
    jsonl.append(path, record)


def _chunk_material_hashes(
    chunk: KnowledgeChunk,
    materials: KnowledgeMaterials,
    style_keys: Sequence[str] = (),
) -> List[str]:
    """Per-window identities survive a later change in chunk boundaries.

    This is the hash `covered_by_prior_chunks` compares, so the writable style
    belongs here for the same reason it belongs in the chunk hash: the same
    window against another style is a different question, and without it the
    second style is reported "already_applied" and receives nothing (review
    2026-09-02, second half of the same defect).

    The key is OMITTED when no style is writable, so every window applied
    before styles existed keeps its hash and stays recognized.
    """

    return [_window_material_hash(window, materials, style_keys) for window in chunk.windows]


def _window_material_hash(window: Any, materials: KnowledgeMaterials, style_keys: Sequence[str] = ()) -> str:
    """One window's identity (`_chunk_material_hashes`)."""

    payload: dict[str, Any] = {
        "mode": materials.mode,
        "window": window.pack_text(),
        "general_context": materials.general_context,
        "research_feedback": materials.feedback.research_slice_text(),
    }
    if style_keys:
        payload["style"] = list(style_keys)
    return _sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _revision_of_write(knowledge_root: str | Path, write_id: str, *, after: int) -> int | None:
    """The last revision (> ``after``) of the write a chunk ledger intent announced (``write_id``, recorded as the
    revision's note: the main round's and its repair's), or ``None``. Backs crash recovery between store commit and ledger; the id is fresh per
    intent, so no other task's revision -- not one of the same task id from another directory, not one of the same
    proposal text -- passes for this one."""

    if not write_id:
        return None
    store = KnowledgeRepo.open(knowledge_root).store
    row = store.conn.execute(
        "SELECT MAX(rev) AS rev FROM revisions WHERE rev > ? AND note = ?", (after, f"write:{write_id}"),
    ).fetchone()
    return int(row["rev"]) if row and row["rev"] is not None else None


def _landed_intents(ledger_path: Path, knowledge_root: str | Path) -> list[tuple[str, Dict[str, Any], int]]:
    """The chunk ledger's pending intents whose write landed, with its last revision: a crash between the store
    commit and the ledger write, recognized by the write id the revision carries (plan §2.5)."""

    landed = []
    for input_hash, intent in _load_pending_chunk_intents(ledger_path).items():
        rev = _revision_of_write(knowledge_root, str(intent.get("write_id") or ""),
                                 after=int(intent.get("rev_before") or 0))
        if rev is not None:
            landed.append((input_hash, intent, rev))
    return landed


def _record_recovered(ledger_path: Path, ledger: Dict[str, Dict[str, Any]],
                      landed: Sequence[tuple[str, Dict[str, Any], int]], *, task_fingerprint: str) -> None:
    """Write each landed intent's ``recovered_after_commit`` record (`_landed_intents`), into ``ledger`` too."""

    for input_hash, intent, rev in landed:
        recovered = {
            "status": "recovered_after_commit",
            "task_fingerprint": task_fingerprint,
            "chunk_index": intent.get("chunk_index"),
            "window_ids": list(intent.get("window_ids") or ()),
            "input_hash": input_hash,
            "material_hashes": list(intent.get("material_hashes") or ()),
            "rev_after": rev,
            "knowledge_report": None,
            "applied_entries": [],
        }
        _append_chunk_ledger(ledger_path, recovered)
        ledger[input_hash] = recovered


def _applied_entry_pairs(report: Dict[str, Any]) -> List[List[str]]:
    return [
        [str(record.get("category", "")), str(record.get("entry", ""))]
        for record in report.get("applied", [])
        if record.get("entry")
    ]


# ---------------------------------------------------------------------------
# Runner


def _aggregated_feedback_text(materials: KnowledgeMaterials) -> str:
    uncertainties = materials.feedback.merged_uncertainties()
    corrections = materials.feedback.merged_asr_corrections()
    if not uncertainties and not corrections:
        return ""
    return json.dumps(
        {"uncertainties": uncertainties, "asr_corrections": corrections},
        ensure_ascii=False,
    )


def _chunk_window_range(chunk: KnowledgeChunk) -> str:
    ids = chunk.window_ids
    if len(ids) == 1:
        return ids[0]
    return f"{ids[0]}–{ids[-1]}"


def _task_start_rev(ledger_path: Path | None, knowledge_root: str | Path) -> int:
    """The revision this task's update started from: the earliest a chunk of it was asked at (the chunk ledger's
    intents), else the store's current one."""

    revs = [int(record["rev_before"]) for record in (jsonl.iter_records(ledger_path) if ledger_path else ())
            if isinstance(record.get("rev_before"), int)]
    return min(revs) if revs else KnowledgeRepo.open(knowledge_root).rev


def _plan_chunks(
    materials: KnowledgeMaterials, limits: Any, counter: TokenCounter, *, knowledge_root: str | Path, refined: bool,
    task_summary: str, aggregated_feedback: str, style_keys: Sequence[str], ledger_path: Path | None,
    applied: Collection[str] = (),
) -> tuple[List[KnowledgeChunk], int, List[str]]:
    """The chunks (`materials.plan_knowledge_chunks`) and what a chunk's windows may carry: the group's cap
    (`knowledge_chunk_tokens`), or what the input limit leaves beside the rest of the prompt and the entries at their
    budget cap (`ENTRY_EXCERPT_BLOCK_MAX_TOKENS`), whichever is smaller; an input limit too small to set that cap
    aside whole gives the windows half of what the rest of the prompt leaves. The rest -- the prompt with no windows and
    no entries -- is read at the revision the task started from (``ledger_path``: the chunk ledger of a resumed
    run), so the boundaries are the same before and after an earlier chunk lands, on a resume too. An entry given
    whole past its cap is the assembled-prompt check's to split.

    ``applied``: the material hashes of windows an earlier run of this task landed (`_window_material_hash`). Those
    windows are left out before the chunks are cut, so a resume whose boundaries moved (a new rule, a chunk the
    assembled-prompt check split) sends no landed window again beside a new one; their ids are the third value."""

    start_rev = _task_start_rev(ledger_path, knowledge_root)
    rest = build_knowledge_update_messages(
        refined=refined, task_summary=task_summary, window_packs="", general_context=materials.general_context,
        research_feedback=materials.feedback.research_slice_text(), aggregated_feedback=aggregated_feedback,
        knowledge_indexes=load_index_texts(knowledge_root, rev=start_rev), multi_chunk=True,
        style_marks_section=_style_marks_target(knowledge_root, style_keys if refined else [], start_rev)[1],
        heard=any(window.heard for window in materials.windows))
    left = limits.prompt_input_limit - counter.count_texts(str(message.get("content", "")) for message in rest)
    # an input limit too small to set the entries' whole cap aside halves what is left between the entries and the
    # windows, rather than leaving the windows next to nothing (a window a chunk)
    budget = min(limits.knowledge_chunk_tokens, max(left - ENTRY_EXCERPT_BLOCK_MAX_TOKENS, left // 2))
    landed = {window.chunk_id for window in materials.windows
              if _window_material_hash(window, materials, style_keys) in applied}
    unlanded = [window for window in materials.windows if window.chunk_id not in landed]
    chunks = plan_knowledge_chunks(unlanded, count_tokens=counter.count_text, token_budget=budget) if unlanded else []
    return chunks, budget, [window.chunk_id for window in materials.windows if window.chunk_id in landed]


def _split_chunk(chunk: KnowledgeChunk) -> List[KnowledgeChunk]:
    half = len(chunk.windows) // 2
    first, second = chunk.windows[:half], chunk.windows[half:]
    return [
        KnowledgeChunk(index=chunk.index, windows=first, material_tokens=0),
        KnowledgeChunk(index=chunk.index, windows=second, material_tokens=0),
    ]


def _name_check_first(*, knowledge_root: Any, artifact_dir: Path, task_id: str, client: Any, execute: bool,
                      apply: bool, retries: int, resume: bool, correct_only: bool | None) -> tuple[Any, bool]:
    """The stage's first step: the 未核 names this task's searches recorded, checked and landed before any proposal
    (`name_check_step.py`), so the update reads the lines as checked; and whether the stage stops there (a
    correct-only task; None: as the task recorded it, said once since no task said it)."""

    name_check = run_name_check_step(knowledge_root=knowledge_root, artifact_dir=artifact_dir, task_id=task_id,
                                     client=client, apply=apply, retries=retries, resume=resume) if execute else None
    if correct_only is None:
        recorded = recorded_choice(artifact_dir)
        correct_only = recorded is not None and recorded.correct_only
        if correct_only:
            current_reporter().note("knowledge-correct-only", "中文素材只纠错的任务：知识更新只跑中文定名核查，不出提案")
    return name_check, correct_only


def run_knowledge_update(**kwargs: Any) -> Dict[str, Any]:
    """Book this task's agent slot account, then run the update.

    A standalone update (reference_ingest's second step, the module CLI) is a
    task of its own and must reserve its mandatory lane like any other, or it
    starves behind a sibling task's optional fan-out and stays invisible to
    ``A`` in the allocator (plan W4). Nested inside a correction run the
    account is already open and this reuses it -- one task, one reservation.
    """

    from ..run_context import default_task_slots

    with default_task_slots(test_profile=bool(kwargs.get("test_profile"))):
        return _run_knowledge_update(**kwargs)


def _skipped_report(reason: str, *, warnings: Sequence[str] = (), name_check: Any = None) -> Dict[str, Any]:
    """The report of a stage that proposed nothing (``skipped``: why)."""

    return {"mode": "", "task_fingerprint": "", "chunks": [], "warnings": list(warnings), "ledger_path": "",
            "skipped": reason, **({"name_check": name_check} if name_check is not None else {})}


def _task_materials(**sources: Any) -> KnowledgeMaterials:
    """`build_knowledge_materials`, saying what it found wrong with them."""

    materials = build_knowledge_materials(**sources)
    for warning in materials.warnings:
        current_reporter().warning("knowledge-update-material", warning)
    return materials


def _writable_style_keys(knowledge_root: str | Path, style_names: Sequence[str], *, refined: bool) -> list[str]:
    """The style entry the update task may write into: none, or the first named one.

    WRITABLE only with refined subtitles in hand: the `artifacts_only` variant sees the machine's own raw/final
    text, and letting it edit the style would be the model teaching itself its own habits (review 2026-09-02). It
    is also at most ONE: the prompt tells the model to write into "the" style entry, and with several pinned it
    could not know which convention belongs where -- the rest stay injected on the correction side and simply are
    not offered here.
    """

    if not (refined and style_names):
        return []
    keys = resolve_style_keys(knowledge_root, style_names)[:1]
    if len(style_names) > 1:
        current_reporter().warning(
            "knowledge-style-multi",
            f"本次指定了 {len(style_names)} 套风格，知识更新只写第一套"
            f"（{keys[0] if keys else ''}）",
            impact="其余几套照常注入纠错提示词，但不会收录本次的新约定",
            action="想更新另一套就单独跑一次，或把 --style 的第一位换成它",
        )
    return keys


def _run_knowledge_update(
    *,
    final_srt: str | Path,
    stable_json: str | Path | None = None,
    annotated_csv: str | Path | None = None,
    research_context: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    refined_srt: str | Path | None = None,
    task_id: str = "",
    task_summary: str = "",
    knowledge_root: str | Path = DEFAULT_KNOWLEDGE_ROOT,
    test_profile: bool = False,
    execute: bool = True,
    apply: bool = True,
    prompt_dir: str | Path | None = None,
    resume: bool = True,
    token_counter: TokenCounter | None = None,
    client: RoleClient | None = None,
    # The run's difficulty selects the knowledge cell. Standalone invocations
    # (the module CLI) keep the top tier; the correction pipeline passes its
    # own so a preset binding a cheaper group at intermediate takes effect.
    difficulty: str = "quality",
    #: The run's `--style` selection: these entries are pinned into every
    #: chunk's `<kb_entries>` so the refined variant can propose conventions
    #: into them. Empty means the run named no style, and the prompt's style
    #: section then has nothing to act on.
    style_names: Sequence[str] = (),
    #: ``task_summary`` is the user's own words (`--task-summary`), not a line the caller made up: only then may
    #: the update change a style's tier lines, `[字幕长度]` and `[语气词]` (`style_tiers.tier_line_gate`).
    user_summary: bool = False,
    parse_retries: int | None = None,  # re-asks for an answer that does not read (`_parse_retries`)
    correct_only: bool | None = None,  # the stage is the name check alone; None: as the task recorded it
) -> Dict[str, Any]:
    """Run the unified knowledge update for one finished correction task.

    Paths default to siblings of ``final_srt`` (``<stem>-stable.json`` etc.);
    ``research-context.json`` lives under the task artifact directory (legacy
    run-root siblings are migrated on first touch).
    Without ``execute`` only the per-chunk prompts are written/printed; with
    ``execute`` but not ``apply`` proposals are generated and retained without
    touching the knowledge base.
    """

    parse_retries = _parse_retries(parse_retries)
    if execute and apply and worktree_blocks_knowledge_write(knowledge_root):
        message = (
            "当前在 git worktree 中运行，已跳过知识库更新以免写入主仓的知识库；"
            "确需更新请设 FINESUB_KNOWLEDGE_WRITE=1 后重跑（ledger 未推进）。"
        )
        current_reporter().warning("knowledge-worktree-skipped", message)
        return _skipped_report("worktree_readonly", warnings=[f"Warning: {message}"])

    paths = derive_task_paths(final_srt)
    stable_json = Path(stable_json).expanduser() if stable_json else paths["stable_json"]
    annotated_csv = (
        Path(annotated_csv).expanduser() if annotated_csv else paths["annotated_csv"]
    )
    artifact_path = (
        Path(artifact_dir).expanduser().resolve()
        if artifact_dir
        else paths["artifact_dir"]
    )
    llm_client = client
    if execute and llm_client is None:
        # Post-task update uses GENERAL_CAPABLE (3.5 → 3.6 → 3.5-lite).
        # Create it before the resume fingerprint so identity comes from the
        # client that will actually execute, but keep prompt-only mode offline.
        llm_client = RoleClient(test_profile=False)
    name_check, correct_only = _name_check_first(
        knowledge_root=knowledge_root, artifact_dir=artifact_path, task_id=task_id or "manual", client=llm_client,
        execute=execute, apply=apply, retries=parse_retries, resume=resume, correct_only=correct_only)
    if correct_only:
        # A Chinese task writes only the name check (owner 2026-11-20): what else a Chinese task should keep in
        # the base is not designed yet (owner 2026-11-06).
        return _skipped_report("correct_only", name_check=name_check)
    research_context = (
        Path(research_context).expanduser()
        if research_context
        else ensure_research_context_path(
            artifact_dir=artifact_path,
            stem=paths["final_srt"].stem,
            run_dir=paths["final_srt"].parent,
        )
    )
    counter = token_counter or default_token_counter(
        execution_settings=getattr(llm_client, "execution_settings", None)
    )
    # Chunks are sized against the *bound* knowledge group, not the packaged
    # ceiling (2026-08-12): a chunk built at 194k for a group whose smallest
    # member holds 32k passes here and is then skipped at dispatch as
    # ``input_limit`` -- the model the user bound never answers, and a
    # single-member group fails outright. The chunk cap is the group's too.
    knowledge_limits = planning_limits_for("knowledge", difficulty)

    materials = _task_materials(
        stable_json=stable_json,
        annotated_csv=annotated_csv,
        final_srt=paths["final_srt"],
        research_context=research_context,
        artifact_dirs=[artifact_path],
        refined_srt=refined_srt,
    )
    if not materials.windows:
        return _skipped_report("no_windows", warnings=materials.warnings, name_check=name_check)

    refined = materials.mode == MODE_REFINED_ALIGNED
    refined_text = (
        Path(refined_srt).expanduser().read_text(encoding="utf-8") if refined_srt else ""
    )
    if refined and execute and apply:
        _book_refined_alignment_evidence(knowledge_root, materials, task_id)
    writable_style_keys = _writable_style_keys(knowledge_root, style_names, refined=refined)
    ledger_path = artifact_path / CHUNK_LEDGER_FILENAME
    ledger = _load_chunk_ledger(ledger_path) if resume else {}
    applied_material_hashes = {
        str(material_hash)
        for record in ledger.values()
        for material_hash in (record.get("material_hashes") or [])
        if isinstance(material_hash, str) and material_hash
    }
    # settled before the chunks are cut, so their windows are left out even when the resume's boundaries moved
    landed_intents = _landed_intents(ledger_path, knowledge_root) if resume else []
    applied_material_hashes.update(str(h) for _, intent, _ in landed_intents
                                   for h in intent.get("material_hashes") or () if isinstance(h, str) and h)
    knowledge_repo_prepared = False

    research_hints = (
        list(materials.feedback.research_feedback.hints)
        if materials.feedback.research_feedback
        else []
    )
    aggregated_feedback = _aggregated_feedback_text(materials)
    pending, chunk_token_budget, landed_window_ids = _plan_chunks(
        materials, knowledge_limits, counter, knowledge_root=knowledge_root, refined=refined, task_summary=task_summary,
        aggregated_feedback=aggregated_feedback, style_keys=writable_style_keys,
        ledger_path=ledger_path if resume else None, applied=applied_material_hashes)
    task_fingerprint = _task_fingerprint(
        mode=materials.mode,
        task_summary=task_summary,
        refined_text=refined_text,
        chunk_token_budget=chunk_token_budget,
        difficulty=difficulty,
        execution_identity_override=getattr(
            llm_client, "execution_identity", None
        ),
    )
    _record_recovered(ledger_path, ledger, landed_intents, task_fingerprint=task_fingerprint)
    # (category, key) pairs already written by earlier chunks of this task —
    # annotated in later chunks' entry excerpts so the model does not rewrite
    # the same section every chunk.
    applied_entries: set[tuple[str, str]] = set()
    for record in ledger.values():
        for category, entry in record.get("applied_entries", []):
            applied_entries.add((category, entry))

    exchange_logger = ExchangeLogger.for_task_artifact_dir(
        artifact_path if execute else None
    )
    prompt_dir_path = Path(prompt_dir).expanduser().resolve() if prompt_dir else None
    # the windows an earlier run landed, left out of the chunks: reported once, first
    results: List[Dict[str, Any]] = (
        [{"chunk": 0, "window_ids": landed_window_ids, "skipped": "already_applied", "knowledge_report": None}]
        if landed_window_ids else [])
    multi_chunk = len(pending) > 1 or bool(landed_window_ids)
    position = 0
    # Taken once, on the first chunk that actually applies, and held until the
    # run finishes: the knowledge base is one embedded git repository that the
    # desktop app, the CLI and a checkout can all reach at the same time, and a
    # second process committing between our apply and our commit would fold our
    # uncommitted files into its own commit.
    #
    # Released in a `finally`, not merely after the loop. The old reasoning was
    # that a raising run ends the process anyway -- but per-item failure
    # isolation means it does not: `batch` and `reference_ingest` carry on with
    # the next task in the *same* process, and both msvcrt and flock locks are
    # per handle, so a leaked one blocks us exactly as a stranger's would. Every
    # later task then waited out the full 90s timeout and skipped applying its
    # knowledge, reporting that another FineSub process was writing -- this one.
    knowledge_lock = ExitStack()
    try:
        while position < len(pending):
            chunk = pending[position]
            chunk_no = position + 1
            input_hash = _chunk_input_hash(chunk, materials, writable_style_keys)
            material_hashes = _chunk_material_hashes(chunk, materials, writable_style_keys)
            cached = ledger.get(input_hash)
            covered_by_prior_chunks = bool(material_hashes) and all(
                material_hash in applied_material_hashes
                for material_hash in material_hashes
            )
            if cached is not None or covered_by_prior_chunks:
                results.append(
                    {
                        "chunk": chunk_no,
                        "window_ids": list(chunk.window_ids),
                        "skipped": "already_applied",
                        "knowledge_report": (
                            cached.get("knowledge_report") if cached else None
                        ),
                    }
                )
                current_reporter().debug(
                    "knowledge update chunk already applied",
                    {"chunk": chunk_no, "ledger": str(ledger_path)},
                )
                position += 1
                continue

            # §1.7: chunk entry scope = this chunk's window hints + ALL research
            # hints; the excerpt is re-rendered per chunk so it sees prior applies.
            window_hints = [
                hint
                for window in chunk.windows
                for hint in (
                    materials.feedback.window_feedback.get(window.chunk_id).hints
                    if materials.feedback.window_feedback.get(window.chunk_id)
                    else ()
                )
            ]
            # working_rev (plan §2.5): this chunk reads the store as it is *now*,
            # i.e. after the previous chunk's apply; the handle map binds every
            # rendered node to the version the model is about to see. Every read
            # below passes it explicitly — the run-level generation pin may
            # still be active, and read-your-writes must override it.
            working_rev = KnowledgeRepo.open(knowledge_root).rev
            selections = select_kb_entries(
                window_hints,
                knowledge_root=knowledge_root,
                research_origins=research_hints,
                applied_entries=applied_entries,
                rev=working_rev,
            )
            selections = pin_style_entries(selections, writable_style_keys)
            kb_entries_block, kb_handles = render_kb_entry_excerpt(
                selections, knowledge_root, count_tokens=counter.count_text, rev=working_rev
            )
            # v17: the update model must see the live index before proposing
            # create_entry; reload per chunk so entries created/renamed by the
            # previous chunk's apply are visible.
            knowledge_index_texts = load_index_texts(knowledge_root, rev=working_rev)
            style_subject_id, style_marks_section = _style_marks_target(
                knowledge_root, writable_style_keys if refined else [], working_rev
            )
            # owner 2026-11-05: a style's tier lines ([字幕长度], [语气词]) change only when the user's task summary asks;
            # owner 2026-11-07: [任务] only people write
            line_gate = _style_line_gate(user_summary)
            messages = build_knowledge_update_messages(
                refined=refined,
                task_summary=task_summary,
                window_packs=chunk.packs_text(),
                general_context=materials.general_context,
                research_feedback=materials.feedback.research_slice_text(),
                aggregated_feedback=aggregated_feedback,
                kb_entries=kb_entries_block.text,
                knowledge_indexes=knowledge_index_texts,
                chunk_index=chunk_no,
                multi_chunk=multi_chunk,
                window_range=_chunk_window_range(chunk),
                style_marks_section=style_marks_section,
                heard=any(window.heard for window in chunk.windows),
                side_track=any(window.side_track for window in chunk.windows),
            )
            prompt_tokens = counter.count_texts(
                str(message.get("content", "")) for message in messages
            )
            if prompt_tokens > knowledge_limits.prompt_input_limit:
                if len(chunk.windows) > 1:
                    pending[position : position + 1] = _split_chunk(chunk)
                    multi_chunk = True
                    current_reporter().debug(
                        "knowledge update chunk exceeds the prompt input limit; "
                        "splitting on window boundary",
                        {"chunk": chunk_no, "prompt_tokens": prompt_tokens},
                    )
                    continue
                raise RuntimeError(
                    f"Knowledge update chunk {chunk_no} is a single window but its "
                    f"prompt (~{prompt_tokens} tokens) exceeds the input limit "
                    f"{knowledge_limits.prompt_input_limit}."
                )

            if prompt_dir_path is not None:
                prompt_dir_path.mkdir(parents=True, exist_ok=True)
                prompt_path = prompt_dir_path / f"knowledge-update-chunk{chunk_no:02d}.txt"
                prompt_path.write_text(messages_to_text(messages), encoding="utf-8")
            if not execute:
                if prompt_dir_path is None:
                    print(messages_to_text(messages))  # product output
                results.append(
                    {
                        "chunk": chunk_no,
                        "window_ids": list(chunk.window_ids),
                        "prompt_tokens": prompt_tokens,
                        "executed": False,
                    }
                )
                position += 1
                continue

            assert llm_client is not None

            input_components = {
                "prompt_tokens_estimate": prompt_tokens,
                "window_packs_tokens": counter.count_text(chunk.packs_text()),
                "kb_entries_tokens": kb_entries_block.tokens,
                "output_reserve": SESSION_OUTPUT_MAX_TOKENS,
            }
            last_parse_error: Exception | None = None
            result = None
            finish_reason = None
            attempt_messages, blind = [dict(message) for message in messages], False
            avoided: set[str] = set()  # one session: this chunk's attempts and its proposal repair
            for attempt in range(parse_retries + 1):
                session = f"knowledge-update-chunk{chunk_no:02d}-attempt{attempt}"
                sampling = validation_retry_sampling_kwargs(attempt, repair=attempt > 0 and not blind)
                last_call_route_decision: Dict[str, Any] = {}
                last_call_api_attempts: List[Mapping[str, Any]] = []
                last_call_execution_attempts: List[Mapping[str, Any]] = []

                def _knowledge_call(_injection: str = "", _sampling=sampling, _messages=attempt_messages):
                    call_result = llm_client.complete(
                        LLMRole.GENERAL_CAPABLE,
                        _messages,
                        output_reserve=SESSION_OUTPUT_MAX_TOKENS,
                        task_group="knowledge",
                        difficulty=difficulty,
                        # Agent-backed chunks (plan §6.5, 4c): the kb_* tools
                        # read this chunk's working_rev (not the run pin), the
                        # kb_validate pre-check is admitted, and the prompt's
                        # handle table rides the manifest so the tools and the
                        # proposal block share one handle space.
                        agent_task_extras={
                            "knowledge_root": str(knowledge_root),
                            "knowledge_identity": f"rev:{working_rev}",
                            "kb_tools": "propose",
                            "kb_handle_bindings": kb_handles.bindings(),
                            "kb_signal_task": task_id or "manual",
                            "kb_signal_window": f"chunk-{chunk_no}",
                        },
                        avoid_models=avoided,
                        **_sampling,
                    )
                    last_call_route_decision.update(call_result.route_decision)
                    last_call_api_attempts.extend(call_result.api_attempts)
                    last_call_execution_attempts.extend(
                        call_result.execution_attempts
                    )
                    if is_prompt_blocked(call_result.content, call_result.raw_response):
                        raise GeminiPromptBlockedError(
                            f"Knowledge update chunk {chunk_no} prompt was blocked by "
                            "the content filter",
                            model=call_result.model,
                        )
                    return call_result

                try:
                    # Knowledge-update inputs are mostly task materials (not droppable
                    # web-retrieval units) — plain retry once, then a clear error.
                    knowledge_outcome = run_injection_ladder(
                        block=split_rendered_search_block(""),
                        call=_knowledge_call,
                        stage=f"knowledge_update_chunk_{chunk_no}",
                        blocked_exception=GeminiPromptBlockedError,
                        task_artifact_dir=artifact_path,
                        task_id=task_id,
                        plain_retry=True,
                        avoided=avoided,
                    )
                except ContentFilterExhaustedError as exc:
                    _record_call_error(artifact_path, task_id, exc, {
                        "api_attempts": last_call_api_attempts, "execution_attempts": last_call_execution_attempts,
                        "route_decision": last_call_route_decision,
                    }, session=session, chunk=chunk_no, attempt=attempt)
                    raise RuntimeError(
                        f"Knowledge update chunk {chunk_no}: prompt still blocked by "
                        f"the content filter after a plain retry on each of {', '.join(exc.models) or 'the models'}; "
                        "the task materials themselves likely trigger the filter."
                    ) from exc
                except Exception as exc:
                    _record_call_error(artifact_path, task_id, exc, {
                        key: getattr(exc, f"_harness_{key}", None)
                        for key in ("api_attempts", "execution_attempts", "route_decision")
                    }, session=session, chunk=chunk_no, attempt=attempt)
                    raise
                result = knowledge_outcome.result
                finish_reason = extract_finish_reason(result.raw_response)
                parse_error = ""
                try:
                    _validate_knowledge_update_jsonl(result.content)
                except (ValueError, json.JSONDecodeError) as exc:
                    last_parse_error = exc
                    parse_error = str(exc)
                append_task_artifact(
                    artifact_path,
                    kind="knowledge_update_response",
                    task_id=task_id,
                    payload={
                        "session": session,
                        "mode": materials.mode,
                        "chunk": chunk_no,
                        "attempt": attempt,
                        "window_ids": list(chunk.window_ids),
                        "input_hash": input_hash,
                        "model": result.model,
                        "fallback_used": result.fallback_used,
                        "usage": extract_token_distribution(result.raw_response),
                        "api_attempts": list(result.api_attempts),
                        **call_trace(result, prompt_version=PROMPT_VERSION),
                        "input_components": input_components,
                        "finish_reason": finish_reason,
                        "parse_error": parse_error,
                        **({"blind_reask": True} if blind else {}),  # `_next_attempt`
                        "injected_entries": [s.to_dict() for s in selections],
                        "entry_render_report": kb_entries_block.report(),
                        "response_content": result.content,
                    },
                )
                if exchange_logger:
                    exchange_logger.log(
                        session,
                        messages=attempt_messages,
                        response_text=result.content,
                        metadata=llm_exchange_metadata(
                            result,
                            session=session,
                            input_components=input_components,
                            mode=materials.mode,
                            chunk=chunk_no,
                            attempt=attempt,
                            finish_reason=finish_reason,
                            **({"parse_error": parse_error} if parse_error else {}),
                        ),
                    )
                if not parse_error:
                    break
                attempt_messages, blind = _next_attempt(
                    messages, result.content, parse_error,
                    room=knowledge_limits.prompt_input_limit - prompt_tokens, counter=counter,
                )
            else:
                raise RuntimeError(
                    f"Knowledge update chunk {chunk_no} output could not be parsed "
                    f"after {parse_retries + 1} attempts: "
                    f"{last_parse_error}"
                )
            chunk_result: Dict[str, Any] = {
                "chunk": chunk_no,
                "window_ids": list(chunk.window_ids),
                "prompt_tokens": prompt_tokens,
                "executed": True,
                "proposal_text": result.content,
            }
            if apply and not knowledge_repo_prepared:
                if not knowledge_lock.enter_context(
                    knowledge_write_lock(knowledge_root)
                ):
                    current_reporter().warning(
                        "knowledge-locked",
                        "另一个 FineSub 进程正在写知识库，本次跳过自动应用",
                        impact="提案已保留，ledger 未推进",
                        action="稍后重跑会重做",
                    )
                    apply = False
                else:
                    knowledge_repo_prepared = True
            if apply:
                source = f"llm.knowledge_update:{materials.mode}:chunk{chunk_no}"
                apply_task_id = f"{task_id or 'manual'}#chunk{chunk_no}" if multi_chunk else (
                    task_id or "manual"
                )
                write_id = uuid.uuid4().hex
                _append_chunk_ledger(
                    ledger_path,
                    {
                        "status": "intent",
                        "task_fingerprint": task_fingerprint,
                        "chunk_index": chunk_no,
                        "window_ids": list(chunk.window_ids),
                        "input_hash": input_hash,
                        "material_hashes": material_hashes,
                        "rev_before": working_rev,
                        "write_id": write_id,
                    },
                )
                # One store transaction per chunk (plan §2.5): handles bind the
                # model's references to the versions it saw at working_rev, and
                # the apply engine CAS-checks each entity once. The revision
                # records the intent's write id so a crash between this commit
                # and the ledger write is recoverable (see above).
                knowledge_report = apply_model_proposals(
                    result.content,
                    repo=KnowledgeRepo.open(knowledge_root),
                    task_id=apply_task_id,
                    knowledge_read_rev=working_rev,
                    handles=kb_handles,
                    assignment_id=source,
                    write_id=write_id,
                    line_gate=line_gate, invalid_ops="reject",  # a batch-breaking proposal is fed back below
                ).to_dict()
                if knowledge_report.get("rolled_back"):
                    current_reporter().warning(
                        "knowledge-apply-rolled-back",
                        f"知识库提案整体回滚：{knowledge_report.get('rollback_reason', '')}",
                        impact="本块未写入知识库，ledger 照常推进",
                        action="看 apply report 里的 conflicts / skipped",
                    )
                elif knowledge_report.get("conflicts"):
                    # Typed drops used to be a near-impossible event; under
                    # task-level parallelism they are the normal signal that a
                    # concurrent writer won (plan W2) — silent means silently
                    # losing proposals.
                    conflict_rows = knowledge_report["conflicts"]
                    current_reporter().warning(
                        "knowledge-apply-conflict",
                        f"知识库并发冲突：{len(conflict_rows)} 处按类型化解"
                        f"（chunk {chunk_no}；其余提案照常落库）",
                        impact="冲突的 op 被丢弃或回退，未整包回滚",
                        action="看 apply report 里的 conflicts",
                    )
                if not knowledge_report.get("rolled_back"):
                    # B' (plan §4.2) and rejected ops (owner 2026-10-23): ask
                    # the model to re-decide exactly the lines that did not
                    # land. Everything else is already committed, so this is
                    # additive by construction -- see
                    # `repair_knowledge_proposals` for why every failure in it
                    # is a warning rather than an error.
                    repair_report = repair_knowledge_proposals(
                        knowledge_report,
                        knowledge_root=knowledge_root,
                        llm_client=llm_client,
                        counter=counter,
                        task_summary=task_summary,
                        read_rev=working_rev,
                        task_id=task_id,
                        apply_task_id=apply_task_id,
                        source=source,
                        difficulty=difficulty,
                        sampling=sampling,
                        artifact_path=artifact_path,
                        proposal_text=result.content,
                        exchange_logger=exchange_logger,
                        session=f"knowledge-proposal-repair-chunk{chunk_no}",
                        line_gate=line_gate,
                        retries=parse_retries,
                        avoid_models=avoided,
                        write_id=write_id,
                    )
                    if repair_report is not None:
                        chunk_result["knowledge_repair_report"] = repair_report
                        for category, entry in _applied_entry_pairs(repair_report):
                            applied_entries.add((category, entry))
                committed = knowledge_report.get("rev") is not None
                knowledge_report["committed"] = committed
                chunk_result["knowledge_report"] = knowledge_report
                if style_marks_section:
                    chunk_result["style_marks"] = _book_style_marks(
                        knowledge_root, result.content, kb_handles, style_subject_id,
                        chunk, working_rev, task_id or "knowledge-update", chunk_no,
                    )
                for category, entry in _applied_entry_pairs(knowledge_report):
                    applied_entries.add((category, entry))
                ledger_record = {
                    "status": "applied",
                    "task_fingerprint": task_fingerprint,
                    "chunk_index": chunk_no,
                    "window_ids": list(chunk.window_ids),
                    "input_hash": input_hash,
                    "material_hashes": material_hashes,
                    "proposal_text": result.content,
                    "knowledge_report": knowledge_report,
                    "applied_entries": _applied_entry_pairs(knowledge_report),
                    "rev_after": KnowledgeRepo.open(knowledge_root).rev,
                }
                _append_chunk_ledger(ledger_path, ledger_record)
                ledger[input_hash] = ledger_record
                applied_material_hashes.update(material_hashes)
                append_task_artifact(
                    artifact_path,
                    kind="knowledge_update_apply_report",
                    task_id=task_id,
                    payload={
                        "chunk": chunk_no,
                        "knowledge_report": knowledge_report,
                        **{k: v for k, v in chunk_result.items() if k == "style_marks"},
                    },
                )
            results.append(chunk_result)
            position += 1

    finally:
        knowledge_lock.close()
    return {
        "mode": materials.mode,
        "task_fingerprint": task_fingerprint,
        "chunks": results,
        "warnings": list(materials.warnings),
        "ledger_path": str(ledger_path),
        "name_check": name_check,
    }


def _book_refined_alignment_evidence(
    knowledge_root: str | Path, materials: KnowledgeMaterials, task_id: str
) -> None:
    """Deterministic evidence write-back (plan §5.4): the refined SRT
    keeping/overturning a misheard-attributed correction confirms/refutes
    exactly that claim. Runs before the LLM chunks -- it reads only the
    aligned materials -- and is fail-soft, idempotent telemetry; the style
    half of the feedback travels as ordinary entry proposals into the pinned
    style entry, plus the `<style_marks>` judgements (`_book_style_marks`)."""

    try:
        from .node.signals import refined_alignment_evidence

        confirmed, refuted = refined_alignment_evidence(
            KnowledgeRepo.open(knowledge_root).store,
            (
                (window.chunk_id, window.raw_text, window.product_text, window.refined_csv)
                for window in materials.windows
            ),
            task_id=task_id or "knowledge-update",
        )
        if confirmed or refuted:
            current_reporter().debug(
                f"refined alignment evidence: {confirmed} confirmed, {refuted} refuted"
            )
    except Exception as exc:  # telemetry must never sink the update
        current_reporter().debug(f"refined alignment evidence skipped: {exc}")


def _style_marks_target(
    knowledge_root: str | Path, writable_style_keys: Sequence[str], rev: int
) -> tuple[str, str | None]:
    """``(style subject id, convention section)`` the refined-alignment marks
    are asked for at this rev, or ``("", None)`` when no style is pinned (or
    it is not readable at ``rev``)."""

    if not writable_style_keys:
        return "", None
    from .style import STYLE_CATEGORY
    from .style_marks import convention_section

    resolved = KnowledgeRepo.open(knowledge_root).resolve(
        writable_style_keys[0], rev, category=STYLE_CATEGORY
    )
    if resolved is None:
        return "", None
    return resolved.subject_id, convention_section(STYLE_CATEGORY)


def _book_style_marks(
    knowledge_root: str | Path,
    content: str,
    handles: Any,
    style_subject_id: str,
    chunk: KnowledgeChunk,
    read_rev: int,
    task_id: str,
    chunk_no: int,
) -> Dict[str, Any]:
    """Check and book the chunk's `<style_marks>` (`style_marks.py`) against
    the refined rows THIS call rendered. Fail-soft telemetry like the
    deterministic refined evidence: a failure here is reported, never raised
    past an update that already committed."""

    from .style_marks import book_style_marks, refined_start_times

    try:
        report = book_style_marks(
            KnowledgeRepo.open(knowledge_root).store,
            content,
            handles=handles,
            style_subject_id=style_subject_id,
            refined_starts=refined_start_times(w.refined_csv for w in chunk.windows),
            read_rev=read_rev,
            task_id=task_id,
        )
    except Exception as exc:  # telemetry must never sink the update
        current_reporter().debug(f"style marks skipped (chunk {chunk_no}): {exc}")
        return {"booked": 0, "duplicates": 0, "dropped": [], "error": str(exc)}
    if report["dropped"]:
        current_reporter().debug(
            f"style marks: chunk {chunk_no} dropped {len(report['dropped'])}",
            {"dropped": report["dropped"]},
        )
    return report


# ---------------------------------------------------------------------------
# CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unified knowledge update from a finished correction task. The "
            "positional argument is the standard final SRT (out/<stem>/<stem>.srt); "
            "stable JSON, annotated CSV, research context and the task artifact "
            "dir derive from it unless overridden."
        )
    )
    parser.add_argument("final_srt", help="Path to the task's final SRT output.")
    parser.add_argument(
        "--refined-srt",
        help="User-refined SRT; switches to the refined_aligned evidence mode.",
    )
    parser.add_argument("--stable-json", help="Override the derived *-stable.json path.")
    parser.add_argument("--annotated-csv", help="Override the derived *-annotated.csv path.")
    parser.add_argument(
        "--research-context", help="Override the derived *-research-context.json path."
    )
    parser.add_argument(
        "--artifact-dir", help="Override the derived *.llm-artifacts directory."
    )
    parser.add_argument("--task-summary", default="", help="Short task summary.")
    parser.add_argument(
        "--task-id",
        default=None,
        help="Stable task id used in knowledge commit messages (default: the final SRT's stem).",
    )
    parser.add_argument(
        "--knowledge-root",
        default=(
            str(DEFAULT_KNOWLEDGE_ROOT)
            if DEFAULT_KNOWLEDGE_ROOT is not None
            else None
        ),
        help="Root directory of the local Markdown knowledge base (embedded git repo).",
    )
    parser.add_argument(
        "--prompt-dir",
        help="Write the per-chunk update prompts to this directory.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Call the configured LLM to generate proposals (spends quota); they are "
            "shown and retained, not written, unless --apply is also given. Default "
            "only writes/prints prompts."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="With --execute: write the proposals into the knowledge base.",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help=(
            "Ignore the chunk apply ledger and re-run every chunk "
            f"(default: skip chunks recorded in <artifact-dir>/{CHUNK_LEDGER_FILENAME})."
        ),
    )
    parser.add_argument(
        "--test-profile",
        action="store_true",
        help="Use gemini-3.5-flash-lite for model calls.",
    )
    from ..routing.model_routes import add_routing_arguments

    add_routing_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from ..routing.model_routes import install_runtime_routing

    install_runtime_routing(args)
    task_id = args.task_id or Path(args.final_srt).stem
    apply = args.execute and args.apply
    if apply:
        # like a correction run: a person's pending rendered/ edits go in before this task writes the base
        from .node.edit import harvest_rendered_edits_at_run_start

        harvest_rendered_edits_at_run_start(args.knowledge_root)
    try:
        report = run_knowledge_update(
            final_srt=args.final_srt,
            stable_json=args.stable_json,
            annotated_csv=args.annotated_csv,
            research_context=args.research_context,
            artifact_dir=args.artifact_dir,
            refined_srt=args.refined_srt,
            task_id=task_id,
            task_summary=args.task_summary,
            user_summary=bool(args.task_summary.strip()),
            knowledge_root=args.knowledge_root,
            test_profile=args.test_profile,
            execute=args.execute,
            apply=apply,
            prompt_dir=args.prompt_dir,
            resume=args.resume,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.execute:
        print(
            json.dumps(
                {
                    "mode": report["mode"],
                    # Without --apply the proposals are what the user ran it for; applied, the report says what changed.
                    "chunks": [
                        {
                            key: value
                            for key, value in chunk.items()
                            if key != "proposal_text" or not apply
                        }
                        for chunk in report["chunks"]
                    ],
                    "warnings": report["warnings"],
                    **({"name_check": report["name_check"]} if report.get("name_check") is not None else {}),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if not apply:
            print("proposals not applied; add --apply to write them into the knowledge base", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
