"""What survives a rerun, and what invalidates it.

The window ledger (`correction-windows.jsonl`), the boundary plan next to it,
and the two hashes that decide whether a committed window may be replayed: the
task fingerprint (does this task still have the same inputs) and the per-window
input hash (is this the same window). :class:`ResumeLedger` in ``context`` is
the only thing that writes them.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from finesub import jsonl
from ...chunking import render_window_preceding_as_csv, render_window_segments_as_csv, render_window_side_tracks
# Defined beside the task's mode record, so the speech pipeline can tell a started task without this stack.
from ...correction_mode import WINDOW_CACHE_FILENAME, WINDOW_PLAN_FILENAME  # noqa: F401
from ...chunking import SubtitleWindow
from ...prompt_compose import GROUPED_PROMPT_VERSION, PROMPT_VERSION, TRACKED_PROMPT_VERSION


def _entry_details_signature(text: str) -> str:
    """Identity of the rendered entry block a window was given.

    Only the signature enters the per-window input hash: the entry *bodies*
    come from a base that auto-commits between windows, and hashing them would
    let any other task's knowledge update discard this task's progress.
    """

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class WindowEntries:
    """What one window is shown of the knowledge base.

    ``details`` is the rendered ``<entry_details>`` block, ``keys`` the entries the budget let in and
    ``extent`` the lines it kept of a cut one (both for exposure logging). ``hints`` are the phonetic
    hint rows (`kb_phonetic_hints`, serial only), ``slimmed`` says the carried entries in ``details``
    were slimmed, and ``slim`` is that window's slimming record for the response artifact; all empty
    unless ``FINESUB_KB_SLIM`` is on.
    """

    details: str = ""
    keys: Tuple[str, ...] = ()
    extent: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    hints: str = ""
    slimmed: bool = False
    slim: Mapping[str, Any] | None = None

    @property
    def signature(self) -> str:
        """The window's entry identity: the block, and the hints when there are any."""

        return _entry_details_signature(self.details + (f"\n{self.hints}" if self.hints else ""))


# Resume identity has three layers, deliberately of different strictness.
#
#   L1  one uncommitted LLM call        exact input hash (session_checkpoint.py)
#   L2  one committed correction window WINDOW_INVALIDATION_INPUTS, below
#   L3  one committed stage artifact    research.research_reuse_key
#
# L1 is never relaxed: docs/llm_local_agent.md §4 makes its hash the submit
# compare-and-swap token and §12 makes it the single commit gate for the coming
# task runtime. L2 and L3 answer a different question -- not "was the config
# identical" but "can this committed result still be explained by the same
# source and structure" (docs/llm_local_agent.md §11: changing execution
# identity may invalidate an unsubmitted worker call, never a committed
# research/window/stage).
#
# L2 is an *include* list on purpose. A field nobody has classified stays out of
# the tuple below and therefore out of the fingerprint... which is the wrong
# default, so `_task_fingerprint` asserts the tuple covers its own payload and
# `test_llm_correction_translation` pins the tuple's contents. Forgetting to
# classify a new field then fails a test rather than silently reusing a window
# it should have invalidated.
WINDOW_INVALIDATION_INPUTS = (
    "test_profile",
    # The source subtitles, parsed rather than byte-hashed.
    "source_fingerprint",
    # Source media path+size. Deliberately not mtime: re-downloading or touching
    # the same audio is not a content change, and mtime made it look like one.
    "media_identity",
)
#
# Everything else is whitelisted, each for a stated reason:
#
#   prompt version         recorded per window (`window_prompt_version`), never a
#                          fingerprint input: a bump that only rewords the
#                          instructions keeps the committed windows, reported
#                          once per run. One that changes what the window is
#                          shown (columns, gap, local ids) changes the window's
#                          own input hash below and redoes it; one whose answer
#                          the current validator no longer passes redoes it at
#                          replay. The uncommitted call (L1) still matches on it.
#
#   extra_style / style   the run's translation style: the free-text one and
#                         the named entries. Changing either mid-run leaves the
#                         file half in one voice and half in another — a
#                         difference the user CAN see, and owner 2026-09-02
#                         judged it acceptable rather than pay for discarding
#                         every finished window. (`docs/llm_harness_behavior/resume-and-invalidation.md`
#                         「失效键白名单与故意排除项」 records the decision.)
#
#   execution_identity     model, preset, model group, thinking, policy, agent
#                          driver/effort/timeout. docs/llm_local_agent.md §11.
#                          This one line is what makes "switch model group and
#                          continue" work.
#   difficulty / variant   already per-window: each record carries the variant
#                          it really used and replays through that validator.
#   correction_media,      geometry knobs. The persisted boundary plan keeps
#   retrieval, continuity, chunk ids stable; pending leaves are refit against
#   output_scale, limits   the current envelope before dispatch.
#   knowledge entries      the knowledge base auto-commits, so any other task's
#                          update would otherwise discard this task's progress.
#                          The version actually used is recorded per window
#                          instead (docs/llm_local_agent.md §8).
#   task_update_feedback   only asks for an extra output block.
#   context_pack           window notes are addressed by source-id intervals.


def _task_fingerprint(
    *,
    test_profile: bool,
    source_fingerprint: str,
    media_identity: Mapping[str, Any],
) -> str:
    """Fingerprint the inputs that make a *committed* window unusable."""

    payload = {
        "test_profile": bool(test_profile),
        "source_fingerprint": source_fingerprint,
        "media_identity": dict(media_identity or {}),
    }
    unclassified = set(payload) - set(WINDOW_INVALIDATION_INPUTS)
    if unclassified:
        raise AssertionError(
            "fingerprint inputs missing from WINDOW_INVALIDATION_INPUTS: "
            + ", ".join(sorted(unclassified))
        )
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
    )


def _media_identity(path: str | Path | None) -> Dict[str, Any]:
    """Local source identity: path and size, never mtime.

    A re-download or a `touch` produces the same audio with a new mtime;
    treating that as a new source discarded every completed window.
    """

    if path is None:
        return {}
    resolved = Path(path).expanduser().resolve()
    try:
        stat = resolved.stat()
    except OSError:
        return {"path": str(resolved), "exists": False}
    return {"path": str(resolved), "exists": True, "size": stat.st_size}


def _window_input_hash(window: SubtitleWindow, entry_details_sig: str = "") -> str:
    """Hash a window's exact model input (ids, timings, text, clip origin,
    read-only preceding context, plus all injected entry keys+bodies).

    The input is the rendered CSV, so a prompt version bump that changes what
    a window is shown (a column, the gap's meaning, the local ids) makes every
    window another input; one that only rewords the instructions does not.

    A grouped window (three passes' pass 2) also hashes a fixed marker, so it
    and the single pass fallback window of the same chunk never answer for
    each other. Its lines carry pass 1's grouping (joined texts, 可并 seams),
    so a pass 1 judged again re-asks the window.

    The window's length ratio too: the thresholds its prompt states and its
    reply was validated against follow it, so a window at another ratio is
    another input, never replayed as this one. A capableC-tracked window's
    rows carry their track cells (`SubtitleWindow.speakers`), so they are
    hashed too.

    And the window's side tracks as rendered (`side_tracks`: the items in its clip range, each track's header
    with whether the recording carries its sound) when the task uses them -- an empty slice too, which is still
    a window shown the side-track rules. A task without them hashes as before."""

    from ...prompt_constants import Thresholds

    scale = Thresholds.at(window.length_scale).scale

    text = render_window_segments_as_csv(window)
    preceding = render_window_preceding_as_csv(window)
    grouped = "\x1fgrouped" if window.grouped else ""
    side = f"\x1fside={render_window_side_tracks(window)}" if window.side_tracks is not None else ""
    return (
        "sha256:"
        + hashlib.sha256(
            f"{preceding}\x1f{text}\x1f{entry_details_sig}{grouped}\x1fscale={scale!r}{side}".encode("utf-8")
        ).hexdigest()[:16]
    )


def window_prompt_version(window: SubtitleWindow) -> str:
    """The prompt version a window is answered under, recorded with it: a grouped window's
    `GROUPED_PROMPT_VERSION`, a capableC-tracked window's (it carries speaker material) `TRACKED_PROMPT_VERSION`,
    any other (single pass, or three passes' fallback) `PROMPT_VERSION`."""

    if window.speakers is not None:
        return TRACKED_PROMPT_VERSION
    return GROUPED_PROMPT_VERSION if window.grouped else PROMPT_VERSION


def _load_window_cache(path: Path, task_fingerprint: str) -> Dict[str, Dict[str, Any]]:
    """Load cached window records matching the stable source (last wins)."""

    cache: Dict[str, Dict[str, Any]] = {}
    for record in jsonl.iter_records(path):
        if record.get("task_fingerprint") != task_fingerprint:
            continue
        chunk_id = record.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id:
            cache[chunk_id] = record
    return cache


def _load_parallel_entry_set(
    path: Path | None, task_fingerprint: str
) -> List[str] | None:
    """The barrier's persisted session entry set for this fingerprint, if any.

    Recorded once per parallel task at the first barrier; a partial resume
    reuses it instead of recomputing the set from the *pending* windows only
    (which shrank it and split one task's "fixed" set in two). Keys are
    pinned; bodies re-render from the current KB (A.5 (5) exemption).
    """

    if path is None:
        return None
    result: List[str] | None = None
    for record in jsonl.iter_records(path):
        if record.get("task_fingerprint") != task_fingerprint:
            continue
        keys = record.get("parallel_entry_set")
        if isinstance(keys, list):
            result = [str(key) for key in keys if isinstance(key, str) and key]
    return result


# Serializes the window-cache append: the JSONL semantics are append-only and
# concurrency-safe, the bare write was not (docs/llm_harness_behavior/concurrency-and-slots.md「并行纠错与三链熔断」).
_WINDOW_CACHE_LOCK = threading.Lock()


def _append_window_cache(path: Path, record: Dict[str, Any]) -> None:
    with _WINDOW_CACHE_LOCK:
        jsonl.append(path, record)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.part{path.suffix}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)
