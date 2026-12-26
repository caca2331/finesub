"""The state one correction run shares between its windows.

:class:`CorrectionRun` is the former closure of ``execute_correction_windows``
written down: the caller's switches, the services the run talks to, the four
objects that answer a per-window question (media, geometry, ledger, carried
context) and the accumulators the windows fold into. The serial and parallel
drivers take one of these instead of being nested functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from finesub.media.clips import CLIP_AUDIO_SUFFIX, CLIP_VIDEO_SUFFIX
from finesub.reporting import current_reporter
from .progress import WindowProgress

from ...client import RoleClient
from ...media_upload import UploadedFileRef
from ...chunking import SubtitleWindow, split_window_in_half
from ...clip_prefetch import WindowClipPrefetcher
from ...routing.config import (
    CapabilityTier,
    ModelLimits,
    WINDOW_PLANNING_CONTEXT_RESERVE_TOKENS,
)
from ...exchange_log import ExchangeLogger
from ...grouping import Grouping, expand_sources
from ...knowledge.base import append_task_artifact, load_entry_texts
from ...knowledge.feedback import UNSEARCHED_ARTIFACT_KIND, UNSEARCHED_WINDOW
from ...output_protocol import (
    CsvValidationResult,
    TranslatedCsvSegment,
    merge_translated_csv_windows,
    validate_correction_window_output,
    window_merge_gaps,
)
from ...routing.profiles import TranslationProfile
from ...prompt_variants import resolve_variant
from ...prompts import ContextPack, render_advice_ledger
from ...session_checkpoint import SessionCheckpointStore
from ...token_budget import TokenCounter
from ...web_search import WebSearchClient
from .commit import _append_window_cache, _load_window_cache, _window_input_hash, window_prompt_version
from .flawed import BATCH_LEAST, FlawedBatchError
from .metadata import _window_audio_label


@dataclass
class _WindowRunOutcome:
    """What one window's attempt loop produced.

    Either ``validation`` is set (the window -- possibly narrowed to its
    first half by mid-loop splits -- passed), or ``restart_halves`` is: the
    final attempt still looked truncated, so both halves go back to the
    caller's queue as fresh units with their own retry budgets.
    """

    window: SubtitleWindow
    validation: CsvValidationResult | None = None
    next_advice: str = ""
    next_transfer: List[str] = field(default_factory=list)
    restart_halves: Tuple[SubtitleWindow, SubtitleWindow] | None = None


@dataclass
class CarriedContext:
    """What one window hands to the next: kept entries, and advice.

    Both are cumulative and both are read by every later window, which is why
    they were free-floating lists closed over by half the loop. The entry keys
    are also a resume input (they enter the per-window hash), so who may
    replace them matters: only a committed window's `<keep_entries>`.
    """

    knowledge_root: str | Path
    #: How many keys the chain may carry. Without a query round no window can
    #: ask for an entry back, so the chain is the only copy and gets the whole
    #: window budget rather than the increment-sized reserve.
    cap: int
    keys: List[str] = field(default_factory=list)
    #: (chunk_id, advice) in window order, rendered with labels for the prompt.
    advice: List[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def starting_from(
        cls,
        initial_keys: Sequence[str],
        *,
        knowledge_root: str | Path,
        cap: int,
    ) -> "CarriedContext":
        return cls(
            knowledge_root=knowledge_root,
            cap=cap,
            keys=list(dict.fromkeys(initial_keys))[:cap],
        )

    def entry_bodies(self) -> Dict[str, str]:
        """Current text for the carried keys, re-read rather than cached.

        The knowledge base auto-commits between windows, so a body held from
        window one is not necessarily what the base says now.
        """

        if not self.keys:
            return {}
        found, _missing = load_entry_texts(self.knowledge_root, self.keys)
        return found

    def rendered_advice(self) -> str:
        return render_advice_ledger(self.advice)

    def note_advice(self, chunk_id: str, advice: str) -> None:
        self.advice.append((chunk_id, advice))


@dataclass(frozen=True)
class WindowGeometry:
    """Everything that decides where a window's boundaries may fall.

    Splitting a window in half happens at five points in the correction loop,
    and each of them used to restate the same seven arguments. One of them
    quietly disagreeing with the planner is not a crash -- it is windows that
    split differently on resume than they did on the first run.
    """

    profile: TranslationProfile
    counter: TokenCounter
    limits: ModelLimits
    global_first_id: str
    global_last_id: str
    audio_duration: float | None

    #: How many times one planned window may be halved on retry. Each split
    #: doubles the calls that window costs, and a window that still does not
    #: fit after being halved is not a size problem any more — something else
    #: is wrong, and halving again just spends quota on the same failure.
    #: Past the cap the task stops with a RuntimeError.
    #:
    #: **Owner decision, 2026-09-02: 2. Changed to 1 on 2026-09-03.**
    MAX_SPLITS = 1

    @staticmethod
    def split_depth(window: SubtitleWindow) -> int:
        """How many times this window has already been halved.

        The rule lives on `SubtitleWindow`; this stays as the name the retry
        loop reads.
        """

        return window.split_depth

    def may_split(self, window: SubtitleWindow) -> bool:
        """Whether a **new** split of this window is still within budget.

        Both places that create splits ask here -- the retry loop and resume's
        refit. The refit used to recurse without asking, so a reused plan could
        keep halving past the cap on every resume; the cap is a property of the
        geometry, not of one code path.

        Replaying a leaf an *earlier* run committed is a different question and
        does not come through here: a finished artifact is not re-judged by
        today's parameters (README_DEV「复用的依据是任务身份」), so a cached
        `0001-a-a` from before the cap dropped still replays.
        """

        return self.split_depth(window) < self.MAX_SPLITS

    def split(self, window: SubtitleWindow):
        """The two halves of `window`, or None when it cannot be split."""

        return split_window_in_half(
            window,
            counter=self.counter,
            limits=self.limits,
            global_first_id=self.global_first_id,
            global_last_id=self.global_last_id,
            audio_duration=self.audio_duration,
            profile=self.profile,
            context_tokens=WINDOW_PLANNING_CONTEXT_RESERVE_TOKENS,
        )


@dataclass
class ResumeLedger:
    """What earlier passes of this task already committed, and where.

    Two things travel together everywhere resume is consulted -- the parsed
    records and the file they came from -- and `enabled` decides whether either
    is real. Keeping them apart meant every call site restating
    `if resume_enabled:` around a path that may be None.
    """

    enabled: bool
    path: Path | None
    task_fingerprint: str
    records: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: What this run committed, written or not (`--no-resume` writes nothing): pass 3 reads which knowledge
    #: entries each window was shown from here and from `records`
    committed: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: `--accept-flawed`: whether a window accepted flawed is replayed. Without it the window is asked again.
    accept_flawed: bool = False

    def load(self) -> None:
        if self.enabled and self.path is not None:
            self.records = _load_window_cache(self.path, self.task_fingerprint)

    def record(self, chunk_id: str) -> Dict[str, Any] | None:
        return self.records.get(chunk_id)

    def holds(self, chunk_id: str) -> bool:
        return self.enabled and chunk_id in self.records

    def commit(self, marker: Dict[str, Any]) -> None:
        """Append one record to the durable ledger and to this view of it."""

        chunk_id = marker.get("chunk_id")
        if isinstance(chunk_id, str):
            self.committed[chunk_id] = marker
        if not self.enabled or self.path is None:
            return
        _append_window_cache(self.path, marker)
        chunk_id = marker.get("chunk_id")
        if isinstance(chunk_id, str):
            self.records[chunk_id] = marker

    def append_only(self, record: Dict[str, Any]) -> None:
        """Append without claiming a window -- the parallel entry-set row."""

        if self.enabled and self.path is not None:
            _append_window_cache(self.path, record)

    def expand_cached_splits(
        self, window: SubtitleWindow, geometry: WindowGeometry
    ) -> List[SubtitleWindow]:
        """`window`, or the leaves an earlier pass actually split it into."""

        record = self.record(window.chunk_id) or {}
        split_into = record.get("split_into")
        if not (isinstance(split_into, list) and split_into):
            return [window]
        halves = geometry.split(window)
        if halves is None or [half.chunk_id for half in halves] != [
            str(part) for part in split_into
        ]:
            return [window]
        return [
            leaf
            for half in halves
            for leaf in self.expand_cached_splits(half, geometry)
        ]

    def replay(self, window: SubtitleWindow) -> CsvValidationResult | None:
        """The window's committed answer, validated again now, or None when the window has to be asked.

        The one replay check: the serial and parallel drivers, resume's refit and three passes' planning all
        ask here. None for no record, a split parent, another input (`input_hash_core`: the rendered rows
        and read-only context, entries aside), or an answer that no longer passes the current validator for
        the variant the record names. A record naming a variant or tier that no longer exists (a deleted
        variant) counts as one that no longer passes: it is redone, never an error. Which prompt version
        answered it is not asked (`commit.window_prompt_version`). A window accepted flawed is replayed as it was
        accepted, and only while the run accepts such windows; so is one of whose own searches some failed."""

        record = self.record(window.chunk_id) if self.enabled else None
        if not record or record.get("split_into"):
            return None
        flawed = bool(record.get("flawed"))
        if (flawed or record.get("unsearched") == UNSEARCHED_WINDOW) and not self.accept_flawed:
            return None
        if record.get("input_hash_core") != _window_input_hash(window):
            return None
        try:
            cached_tier = CapabilityTier(
                record.get("capability_tier", CapabilityTier.CAPABLE.value)
            )
            validation = validate_correction_window_output(
                str(record.get("content") or ""),
                window,
                variant=resolve_variant(record.get("variant") or None, cached_tier),
                # accepted with its `spk` column unfixed (owner Q10): replayed as it was accepted
                spk_unchecked=record.get("spk_unchecked") is True,
                # its `spk` cells passed when committed against the tracks it was shown then -- carried ones a
                # resume's refit or a parallel resume does not show yet: their form is checked, not the tracks;
                # the speaker book takes only the cells this run's window allows (`SpeakerBook.record`)
                spk_any_track=True,
                flawed=flawed,
            )
        except (TypeError, ValueError):
            return None
        return validation if validation.ok else None

    def leaf_is_replayable(self, window: SubtitleWindow) -> bool:
        return self.replay(window) is not None


@dataclass
class WindowMedia:
    """Which clip each round gets for a window, and the uploads behind them.

    Clip ownership is a switch question, not a round question (model-routing
    v2): a clip kind is cut iff *either* switch asks for it, and when both name
    the same kind the two rounds share one clip and one upload. That rule used
    to live in five closures over a dozen locals, which is why the sharing was
    easy to break by touching one of them.
    """

    profile: TranslationProfile
    audio_path: Path | None
    video_path: Path | None
    audio_label: str
    #: Uploads the caller already has (fast mode's round-1 clip), by chunk id.
    audio_clips: WindowClipPrefetcher | None = None
    video_clips: WindowClipPrefetcher | None = None
    #: Cuts an `.aac` on demand when a video-incapable target answers a video
    #: window. Built lazily: the ladder usually never fires.
    _make_ladder: Callable[[], WindowClipPrefetcher] | None = None
    _ladder: List[WindowClipPrefetcher] = field(default_factory=list)

    @property
    def correction_uses_video(self) -> bool:
        return bool(self.video_path) and self.profile.correction_use_video

    @property
    def correction_clips(self) -> WindowClipPrefetcher | None:
        if self.correction_uses_video:
            return self.video_clips
        return self.audio_clips if self.profile.correction_use_audio else None

    def correction_ref(self, window: SubtitleWindow) -> UploadedFileRef | None:
        prefetcher = self.correction_clips
        return prefetcher.get_ref(window) if prefetcher is not None else None

    def correction_label(self, window: SubtitleWindow) -> str:
        """How the correction prompt names the clip it was given."""

        use_video = self.correction_uses_video
        return _window_audio_label(
            self.video_path if use_video else self.audio_path,
            self.audio_label,
            window,
            clip_suffix=CLIP_VIDEO_SUFFIX if use_video else CLIP_AUDIO_SUFFIX,
        )

    def ladder_audio_ref(self, window: SubtitleWindow) -> UploadedFileRef | None:
        if self._make_ladder is None:
            return None
        if self.audio_clips is not None:
            return self.audio_clips.get_ref(window)
        if not self._ladder:
            self._ladder.append(self._make_ladder())
        return self._ladder[0].get_ref(window)

    def schedule_correction(self, window: SubtitleWindow) -> None:
        prefetcher = self.correction_clips
        if prefetcher is not None:
            prefetcher.schedule(window)

    def prefetch_next_correction(
        self, windows: Sequence[SubtitleWindow], index: int
    ) -> None:
        prefetcher = self.correction_clips
        if prefetcher is not None:
            prefetcher.prefetch_next(windows, index)

    def shutdown(self) -> None:
        for prefetcher in (self.audio_clips, self.video_clips, *self._ladder):
            if prefetcher is not None:
                prefetcher.shutdown()



@dataclass(frozen=True)
class RequestTurnProduct:
    """Everything a window's request turn produces for its delivery turn.

    ``requested_entry_keys`` (v17) are the canonical primary keys of the
    turn's resolved entry requests; the window loop merges them with the
    transfer set and renders the union once before the delivery turn.
    ``keep_entry_keys`` are carried entries the turn confirms as still
    relevant; merged into the transfer set for subsequent windows.
    """

    search_results: str = ""
    window_notes: str = ""
    requested_entry_keys: tuple[str, ...] = ()
    keep_entry_keys: tuple[str, ...] = ()
    #: The model's own request turn, replayed verbatim as the assistant
    #: message before the fill turn; "" = no turn ran, or the turn delivered
    #: (then ``delivered`` holds it and the conversation has no fill turn).
    request_reply: str = ""
    #: What the opening message showed as ``<entry_details>`` (the carried
    #: entries), so the delivery turn recomposes the exact same opening.
    carried_entries_text: str = ""
    requested_search: bool = False
    #: Why a search of the window's could not be asked, accepted under `--accept-flawed` (`web_search.settle_searches`).
    search_failure: str = ""
    requested_entries: bool = False
    #: The request turn already delivered the window: the attempt loop
    #: validates this ``LLMCallResult`` as attempt 0 instead of calling.
    delivered: Any = None
    #: `--style auto` on the fast window: the recorded `StyleChoice` and the
    #: picked style's full block, which rides in the fill turn. With no fill turn
    #: (no ``request_reply``): the style of a window that went on without a pick,
    #: shown in the opening, which then asks for none (`_compose_window_messages`);
    #: "" there: no default style either (a correct-only task). None = no style to give.
    style_choice: Any = None
    style_fill_block: str | None = None


@dataclass
class CorrectionRun:
    """One correction run's shared state, from planning to the final SRT.

    This is what ``execute_correction_windows`` used to close over. Three
    groups: what the caller asked for (switches, budgets, paths), what the run
    talks to (client, search, counters, loggers) and what the windows fold
    into. The four per-window helpers -- ``media``, ``geometry``, ``ledger``
    and ``carried`` -- each answer one question and are documented on their
    own classes.
    """

    # --- what the caller asked for -------------------------------------
    profile: TranslationProfile
    context_pack: ContextPack | None
    knowledge_root: str | Path
    knowledge_enabled: bool
    extra_style: str
    style_block: str
    task_update_feedback: bool
    test_profile: bool
    resume: bool
    # Two-tier retry (docs/llm_harness_behavior/validation-retry-and-merge.md「两档重试与单层拆窗」): repairs within one
    # session chain, then fresh-session replacements; total calls per window
    # are the product of the two (n+1) forms.
    max_retries_per_window: int
    max_replacements_per_window: int
    max_search_queries_per_window: int
    #: `--accept-flawed`: a window whose retries ran out keeps what passed and shows the source text for the rest
    #: (`flawed.salvage`), instead of stopping the task.
    accept_flawed: bool
    parallel_window_limit: int
    task_artifact_dir: str | Path | None
    task_id: str
    #: ``retrieval=local``: harness-side search runs and its results are
    #: injected. Whether a window may *request* is ``request_channel`` /
    #: ``agent_fetches`` (`task_graph.window_flow`).
    external_injection: bool
    #: How many knowledge keys the transfer chain may carry between windows.
    transfer_cap: int

    # --- what the run talks to -----------------------------------------
    client: RoleClient
    search_client: WebSearchClient | None
    token_counter: TokenCounter
    exchange_logger: ExchangeLogger | None
    session_checkpoint_store: SessionCheckpointStore
    planning_limits: ModelLimits
    content_filter_blacklist: set[str]
    knowledge_index_texts: Mapping[str, str]

    # --- per-window helpers --------------------------------------------
    media: WindowMedia
    geometry: WindowGeometry
    ledger: ResumeLedger
    carried: CarriedContext

    # --- run identity, recorded with every committed window -------------
    task_fingerprint: str
    knowledge_version: str

    # --- what the windows accumulate ------------------------------------
    #: Query-round products keyed by *base* chunk id, so -a/-b split halves
    #: and validation retries reuse one round.
    request_turn_cache: Dict[str, RequestTurnProduct] = field(default_factory=dict)
    #: Models the content filter blocked to exhaustion, keyed by *base* chunk id like the request turn: one
    #: window's session (request turn, deliveries, repairs, split halves, inline proofread) stays off them,
    #: the next window starts on the chain's first model again (`content_filter.run_injection_ladder`).
    filter_avoided_models: Dict[str, set[str]] = field(default_factory=dict)
    #: The selected game glossaries (`game_glossary.RunGlossary`); None when the task selected none.
    glossary: Any = None
    #: Task flow (plan §3), batched: the window asks for its inputs inside the
    #: correction task -- search where `retrieval=local`, entries where the
    #: base is readable (`task_graph.window_flow`).
    request_channel: bool = False
    #: Task flow, agentic strategy (stage C): the executor's tool session
    #: fetches for itself -- no harness request turn, no legacy query round.
    agent_fetches: bool = False
    #: A dropped entry can be asked for again -- by the request turn or by the
    #: executor itself (`task_graph.WindowFlow.window_requests`). Carried as
    #: the flow's own answer, never re-derived from the channels: a channel
    #: that is open only for the style pick asks for no entry, and reading it
    #: as "can ask back" would prune the transfer chain for nothing.
    window_requests: bool = False
    #: `--style auto` on a fast run whose window still has to pick
    #: (`knowledge.style.StyleCatalog`, auto-style-gaps plan A): batched, the
    #: request turn picks; agentic, the delivery does, and the first valid
    #: pick clears this and pins the style into ``style_block`` for any later
    #: half of a split window. None when the pick was made earlier (normal
    #: mode: the preparation task; a recorded pick on resume), when there is
    #: nothing to choose, or auto is off.
    style_catalog: Any = None
    #: The style block a window's pick settled on (batched request turn or
    #: agentic delivery; the first pick wins). Pass 3 reads the task's style
    #: from here when the pick happened in a window: ``style_block`` was empty
    #: for the batched turn, whose pick rides in the fill instead.
    picked_style_block: str | None = None
    token_rows: List[Dict[str, Any]] = field(default_factory=list)
    rendered_segments: List[TranslatedCsvSegment] = field(default_factory=list)
    #: Three passes: how pass 1 grouped the lines, so a grouped window's rows are stitched as the original
    #: lines they stand for (`commit_window`).
    grouping: Grouping | None = None
    #: A single-judged task: where its windows' `spk` answers are written (`speaker_book.SpeakerBook`).
    speaker_book: Any = None
    #: Each window is proofread in its own conversation before it is committed (`--llm-proofread-inline`).
    inline_proofread: bool = False
    #: One warning per window, not one per retry-loop pass.
    warned_parallel_replays: set[str] = field(default_factory=set)
    #: Set by the planner once the window list is known; both drivers count
    #: through it, and splits grow its denominator.
    progress: WindowProgress | None = None
    #: Tallies for the closing summary, bumped where the thing happens:
    #: they are for the one-line report, not an audit trail --
    #: `correction-windows.jsonl` already holds the per-window truth. Bumped
    #: through the methods below: parallel lanes count from worker threads,
    #: and a bare `+=` is a read-modify-write that can drop counts.
    repair_rounds: int = 0
    content_filter_recoveries: int = 0
    #: three passes: the windows whose committed answer left their lines read 可并 apart (`degeneration`)
    unmerged_windows: list[str] = field(default_factory=list)
    #: the windows asked again because their answer was held, with why (`degeneration.Draw.held_for`)
    redone_windows: list[tuple[str, list[str]]] = field(default_factory=list)
    #: the inline proofread turn's outcome per window this run committed, by status (`inline_proofread`)
    proofread_windows: Dict[str, int] = field(default_factory=dict)
    #: windows replayed from the ledger that another prompt version answered: version -> count (`note_replay`)
    older_prompt_windows: Dict[str, int] = field(default_factory=dict)
    #: windows this run accepted flawed, with how many of their sources show their own text (`note_accepted`)
    flawed_windows: Dict[str, int] = field(default_factory=dict)
    #: windows this run asked and a model answered (neither replays nor what the content filter blocked): how many,
    #: and how many of them were accepted flawed
    answered_windows: int = 0
    answered_flawed: int = 0
    #: windows an earlier run accepted flawed and this one replayed: the same count (`note_replay`)
    replayed_flawed: Dict[str, int] = field(default_factory=dict)
    #: and those it accepted without all their searches
    replayed_unsearched: List[str] = field(default_factory=list)
    _tally_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def count_repair_round(self) -> None:
        with self._tally_lock:
            self.repair_rounds += 1

    def count_content_filter_recovery(self) -> None:
        with self._tally_lock:
            self.content_filter_recoveries += 1

    def avoided_models(self, window: SubtitleWindow) -> set[str]:
        """The window's session-long set of models to stay off (`filter_avoided_models`)."""

        with self._tally_lock:
            return self.filter_avoided_models.setdefault(window.chunk_id.split("-", 1)[0], set())

    def note_accepted(self, chunk_id: str, uncorrected: int | None = None, *, blocked: bool = False) -> None:
        """Count a window this run asked, now in the ledger; ``uncorrected``: accepted flawed, with that many of its
        sources showing their own text. Raises once flawed windows are most of the run (`flawed.FlawedBatchError`).
        ``blocked``: by the content filter, which says something of the material and nothing of the model or the
        settings, so it counts neither way there (owner 2026-12-22)."""

        with self._tally_lock:
            if uncorrected is not None:
                self.flawed_windows[chunk_id] = uncorrected
            if blocked:
                return
            self.answered_windows += 1
            if uncorrected is None:
                return
            self.answered_flawed += 1
            flawed, answered = self.answered_flawed, self.answered_windows
        if flawed >= BATCH_LEAST and flawed * 2 > answered:
            raise FlawedBatchError(
                f"{flawed} of the {answered} correction windows answered in this run failed all their retries: the model or "
                "a setting is likely wrong, so --accept-flawed stops here. Fix that, then run the task once without "
                "--accept-flawed (--no-accept-flawed where the config sets it): the windows already accepted are asked "
                "again only that way.")

    def note_unmerged(self, chunk_id: str) -> None:
        with self._tally_lock:
            self.unmerged_windows.append(chunk_id)

    def note_redone(self, chunk_id: str, signals: list[str]) -> None:
        with self._tally_lock:
            self.redone_windows.append((chunk_id, signals))

    def note_proofread(self, chunk_id: str, status: str) -> None:
        with self._tally_lock:
            self.proofread_windows[status] = self.proofread_windows.get(status, 0) + 1

    def record_unsearched(self, window: SubtitleWindow, scope: str, error: str) -> None:
        """Record that ``window`` stands without all its searches (``scope``: whose they were), for the knowledge update
        to leave it out (`knowledge.materials.load_unsearched_windows`) and for the task report."""

        if self.task_artifact_dir:
            append_task_artifact(self.task_artifact_dir, kind=UNSEARCHED_ARTIFACT_KIND, task_id=self.task_id, payload={
                "chunk_id": window.chunk_id, "scope": scope, "error": error,
                "start": round(window.segments[0].start, 3), "end": round(window.segments[-1].end, 3)})

    def note_replay(self, window: SubtitleWindow) -> None:
        """Count a window replayed from the ledger when another prompt version answered it, or when it was accepted
        flawed or without all its searches, as the drivers commit it: a record read but not replayed is not counted."""

        record = self.ledger.record(window.chunk_id) or {}
        if record.get("unsearched"):  # again: a run since may have stopped on an answer that passed
            self.record_unsearched(window, record["unsearched"], "kept from an earlier run")
        if record.get("unsearched") == UNSEARCHED_WINDOW:
            with self._tally_lock:
                self.replayed_unsearched.append(window.chunk_id)
        if record.get("flawed"):
            with self._tally_lock:
                self.replayed_flawed[window.chunk_id] = len(record["flawed"].get("uncorrected") or ())
        recorded = str(record.get("prompt_version") or "")
        if recorded == window_prompt_version(window):
            return
        with self._tally_lock:
            key = recorded or "（未记录）"
            self.older_prompt_windows[key] = self.older_prompt_windows.get(key, 0) + 1

    def commit_window(
        self,
        current: SubtitleWindow,
        validation: CsvValidationResult,
        next_advice: str,
    ) -> None:
        """Fold one window's result into the accumulated output + advice ledger.

        Continuity for later windows is input-only since v13 (the read-only
        preceding-context block planned into each window), so committing no
        longer feeds any prompt state besides the advice ledger.
        """

        source_ids, rows = current.source_ids, validation.segments
        overlap_ids = [segment.id for segment in current.overlap_segments]
        if current.grouped and self.grouping is not None:
            # Stitched on the original lines: a grouped window and a single pass one next to it answer the
            # overlap in different units, and the core's rows must replace whole original lines.
            members = self.grouping.members()
            source_ids = [member for source in source_ids for member in members.get(source, (source,))]
            overlap_ids = [member for source in overlap_ids for member in members.get(source, (source,))]
            rows = expand_sources(rows, self.grouping)
        merged = merge_translated_csv_windows(self.rendered_segments, source_ids, rows, overlap_ids=overlap_ids)
        missing, duplicated = window_merge_gaps(self.rendered_segments, source_ids, rows, merged, overlap_ids=overlap_ids)
        if missing or duplicated:
            # Warn, never raise: the windows are paid for, and a hole or a doubled line is cheaper to fix by hand
            # than a rerun.
            gaps = "；".join(part for part in (
                "丢了源段 " + ",".join(missing) if missing else "",
                "重复了源段 " + ",".join(duplicated) if duplicated else "") if part)
            current_reporter().warning(
                "correction-merge-coverage", f"窗口 {current.chunk_id} 与前文拼接后{gaps}",
                impact="成品字幕在这些源段处缺一行或叠着两行", action="对照 -raw.srt 手动补上或删掉")
        self.rendered_segments = merged
        if self.speaker_book is not None:
            # the reply as committed (this run's or the ledger's): its `<tracks>` table names the tracks
            committed = self.ledger.committed.get(current.chunk_id) or self.ledger.record(current.chunk_id) or {}
            self.speaker_book.record(current, validation.segments, str(committed.get("content") or ""))
        if next_advice.strip():
            self.carried.note_advice(current.chunk_id, next_advice)
        # Here rather than in the drivers: every window that finishes -- freshly
        # corrected or replayed from the ledger, serial or parallel -- lands
        # exactly once on this line.
        if self.progress is not None:
            self.progress.unit_done(current.chunk_id)
