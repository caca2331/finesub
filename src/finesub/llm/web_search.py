"""Local web search + extract agent: Exa first, then the providers of `SEARCH_PROVIDER_ORDER`.

Gemini 3 free-tier google_search grounding is unavailable, so correction and
research calls do not enable native search directly. The harness runs retrieval
locally and injects rendered results into prompts. Two kinds of retrieval are
supported:

* **search** — keyword/neural web search (Exa → Parallel → Nimble → Tavily → Gemma4).
* **extract** — deep single-URL page-content extraction (Exa → Tavily → Gemma4).

Neither has a local fallback: once every provider fails, the request returns
an error result rather than a degraded one, and it says whether a provider answered
that it has nothing or none could be asked (`QuerySearchResult.unserved`): where a
preparation task or a window has such a query, the run stops unless
it accepts that (`settle_searches`). A scraped-HTML
fallback used to sit at the end of the search chain and was removed in 0.5.0 --
it answered a provider outage with silently empty results, which reads exactly
like "the web has nothing on this" and is the one answer retrieval must never
invent.

Exa, Parallel, Nimble and Tavily answer without a key too, up to a free allowance.
That door is asked first and the user's keys (``EXA_KEYS``,
``PARALLEL_KEYS``, ``NIMBLE_KEYS``, ``TAVILY_KEYS``) after it, so keys last; then
the next provider. Gemma4 needs a ``GEMINI_FREE`` key. A key, or a keyless door,
that is refused is left alone for a while (`ApiKeyPool`). Both searches and extracts accept an
optional one-sentence *guided query* that biases what the provider
highlights/extracts from a page without changing the search keywords (Exa
``highlights.query`` / Gemma4 prompt goals / Tavily extract ``query``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Collection, List, Mapping, Optional, Sequence
from urllib.parse import unquote, urljoin, urlsplit
import uuid

import httpx

from finesub.api_http import (
    HOST_BREAKER,
    Gate,
    HostUnreachableError,
    api_http_client,
    current_route,
    is_connect_failure,
    is_retryable_http_error,
    track_reach,
)
from finesub import key_freeze
from finesub import state as state_store
from finesub.reporting import current_reporter, redact_credentials
from finesub.paths import resolve_state_file
from .http import llm_http_client
from finesub import api_keys
from .output_tags import GUIDED_QUERY_SEPARATOR, neutralize_closing_tags

if TYPE_CHECKING:
    from .injection_budget import RenderedBlock


#: How long a refused key is left alone. Every refusal is worth asking about again before long -- credits are topped up
#: or reset on the 1st, a daily limit passes -- and asking costs one quick request, where a day's freeze cost the best
#: provider for the rest of the day.
DEFAULT_KEY_LOCK_SECONDS = 60 * 60

TAVILY_KEYS_ENV = "TAVILY_KEYS"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
DEFAULT_TAVILY_POOL_SIZE = 3

EXA_KEYS_ENV = "EXA_KEYS"
EXA_SEARCH_URL = "https://api.exa.ai/search"
EXA_CONTENTS_URL = "https://api.exa.ai/contents"
DEFAULT_EXA_POOL_SIZE = 3
# Exa deep-search content freshness / chunk knobs (per the Exa contents API).
EXA_MAX_AGE_HOURS = 168
TAVILY_EXTRACT_CHUNKS_PER_SOURCE = 5
DEFAULT_SEARCH_MAX_RESULTS = 10
EXTRA_INFO_URL_EXTRACT_LIMIT = 8

# Rendering caps (tokens). Per-snippet/answer/content caps are soft formatting
# limits inside a section; the per-section and whole-block budgets are the
# harness contract (see injection_budget / config.injection_block_token_limit).
SEARCH_SNIPPET_MAX_TOKENS = 600
EXTRACT_CONTENT_MAX_TOKENS = 1_800
_ERROR_TEXT_MAX_TOKENS = 200

EXA_PROVIDER = "exa"
TAVILY_PROVIDER = "tavily"
PARALLEL_PROVIDER = "parallel"
NIMBLE_PROVIDER = "nimble"
PARALLEL_KEYS_ENV = "PARALLEL_KEYS"
NIMBLE_KEYS_ENV = "NIMBLE_KEYS"
# The keyless doors (tried 2026-12-25). Exa and Parallel offer theirs over MCP only, one `tools/call` a request; Nimble's
# and Tavily's are their ordinary endpoints. Exa's plain `web_search_exa` answers in prose, the advanced tool in the
# REST API's JSON, and takes the same highlight goal.
EXA_MCP_URL = "https://mcp.exa.ai/mcp?tools=web_search_advanced_exa,web_fetch_exa"
PARALLEL_MCP_URL = "https://mcp.parallel.ai/mcp"
PARALLEL_SEARCH_URL = "https://api.parallel.ai/v1/search"
NIMBLE_SEARCH_URL = "https://api.nimbleway.com/v2/search"
_TAVILY_KEYLESS_HEADERS = {"X-Tavily-Access-Mode": "keyless"}
#: Stands where a key would, so a keyless door gets the same freeze row and log line as a key.
KEYLESS_ENTRY_ID = "keyless"
#: A refusal without a key that says to come back within this many seconds is waited out: Exa answers several requests
#: at once with "Retry-After: 1".
KEYLESS_WAIT_SECONDS = 5.0
KEYLESS_WAITS = 2
#: Still refused after those waits: the shortest rest, so an allowance used up for longer than its `Retry-After` says
#: does not cost every query the waits again.
KEYLESS_REST_SECONDS = 60.0
#: A keyless door answers in a few seconds or not at all, and its provider's keys come after it: not the 60 s a deep
#: search may take, and no second try after a timeout.
KEYLESS_TIMEOUT_SECONDS = 20.0
#: Characters of a page asked of Exa without a key; what reaches the prompt is cut to `EXTRACT_CONTENT_MAX_TOKENS`.
EXA_FETCH_MAX_CHARACTERS = 10_000
GEMMA4_PROVIDER = "gemma4"
GEMMA4_MODEL = "gemini/gemma-4-26b-a4b-it"
GEMMA4_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMMA4_MODEL.removeprefix('gemini/')}:generateContent"
)
DEFAULT_GEMMA4_POOL_SIZE = 2
#: An answer is at most eight lines; the room above that is for a query whose sources say a lot.
GEMMA4_MAX_OUTPUT_TOKENS = 4096
#: One request; the answers seen took 3-13 s (2026-12-25).
GEMMA4_TIMEOUT_SECONDS = 20.0
#: No retry starts later than this after a query's first request, and sooner once Gemma4 has failed the query before.
#: In Google's overloaded hours most requests get a 503, and an agent's tool call (agy: three minutes for all its
#: queries, asked one by one) must not wait out the whole backoff ladder for each.
GEMMA4_RETRY_SECONDS = 35.0
GEMMA4_FAILING_RETRY_SECONDS = 15.0

#: HTTP timeout for the keyed search/extract providers.
#:
#: Was 30s, which sat inside the providers' own spread rather than outside it:
#: measured 2026-09-16 over one research-heavy task, six of fifteen Exa queries
#: read-timed out and every one of them succeeded on the retry in 24.5-30.0s --
#: the ceiling was cutting off calls that were about to return. A timeout that
#: fires on healthy-but-slow calls costs the wait twice (the abandoned call,
#: then the retry) and buys nothing, so it belongs above the spread.
#:
#: The price is paid by a provider that hangs instead, and `TIMEOUT_RETRIES`
#: bounds it: a timeout is retried once, not through the generic `max_retries`
#: (which made the worst wait before the next provider ~544s per query).
DEFAULT_SEARCH_TIMEOUT_SECONDS = 60.0
#: The connect phase is not the provider being slow: a handshake that has not
#: finished in 10 s is a host the network will not let through, and waiting the
#: full read timeout for it cost a minute per query per provider.
SEARCH_CONNECT_TIMEOUT_SECONDS = 10.0

#: How often one request that timed out is sent again on the same key. Once:
#: in the 2026-09-16 measurement above every timeout recovered on its first
#: retry, and a provider that times out twice is more likely hanging than slow
#: -- each further retry would cost a whole timeout (60s for
#: most) before the next provider is tried.
TIMEOUT_RETRIES = 1

# Provider order lives in one place so fallback-position experiments are a
# constant edit instead of a search/extract control-flow rewrite.
SEARCH_PROVIDER_ORDER = (
    EXA_PROVIDER,
    PARALLEL_PROVIDER,
    NIMBLE_PROVIDER,
    TAVILY_PROVIDER,
    GEMMA4_PROVIDER,
)
EXTRACT_PROVIDER_ORDER = (
    EXA_PROVIDER,
    TAVILY_PROVIDER,
    GEMMA4_PROVIDER,
)

_URL_PATTERN = re.compile(r"""https?://[^\s<>"'\)\]\}，。；]+""", re.IGNORECASE)


def extract_urls_from_text(text: str, *, limit: int = EXTRA_INFO_URL_EXTRACT_LIMIT) -> List[str]:
    """Deduped HTTP(S) URLs from free text (e.g. ``--extra-info``), order preserved."""

    seen: set[str] = set()
    urls: List[str] = []
    for match in _URL_PATTERN.finditer(text or ""):
        url = match.group(0).rstrip(".,;:)")
        if url in seen:
            continue
        seen.add(url)
        urls.append(url)
        if len(urls) >= max(0, int(limit)):
            break
    return urls


def guided_query_key(guided: str) -> str:
    """Dedup key for a guided query: strict on purpose.

    A loose key would fold "look at this page again, but for X" into the
    earlier fetch for Y and drop it -- exactly the request worth keeping.
    Re-asking with a reworded focus only costs the model its own budget.
    """

    return " ".join((guided or "").split()).lower()


def request_label(text: str, guided: str = "") -> str:
    """The name one retrieval request goes by in budgets and reports.

    Request identity is ``(query-or-url, guided query)`` everywhere -- the
    guided query changes what the provider highlights and extracts, so the
    same page read for a different purpose is a different request. The label
    carries both so a rendered section can name the request it answers
    instead of being matched back to it by list position.
    """

    guided = (guided or "").strip()
    return f"{text}{GUIDED_QUERY_SEPARATOR}{guided}" if guided else text


# Statuses that are about the key rather than the request; what each one leads to is `_KeyUnusableError`'s.
# Tavily: bad key, plan/quota limits.
_TAVILY_KEY_ERROR_STATUSES = {401, 403, 429, 432, 433}
# Exa: auth, payment, rate/quota.
_EXA_KEY_ERROR_STATUSES = {401, 402, 403, 429}
# Gemini: auth, quota.
_GEMMA4_KEY_ERROR_STATUSES = {401, 403, 429}
# Parallel, Nimble, and every keyless door: auth, payment, rate/allowance.
_DEFAULT_KEY_ERROR_STATUSES = {401, 402, 403, 429}


def _default_state_path() -> Path:
    return resolve_state_file()


def _key_id_for_secret(secret: str) -> str:
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


@dataclass(frozen=True)
class SearchApiKey:
    key_id: str
    key: str


#: The `SearchFallbackEvent.reason` of a provider that answered the query with an empty list.
NO_RESULTS = "no_results"


@dataclass(frozen=True)
class SearchFallbackEvent:
    provider: str
    reason: str
    detail: str = ""
    key_id: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "reason": self.reason,
            "detail": self.detail,
            "key_id": self.key_id,
        }


@dataclass(frozen=True)
class SearchResultItem:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class QuerySearchResult:
    query: str
    provider: str = ""
    items: tuple[SearchResultItem, ...] = ()
    answer: str = ""
    error: str = ""
    fallbacks: tuple[SearchFallbackEvent, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Stamped back from the request by ``search_many`` so a result can name
    # the request it answers without the caller relying on list positions.
    guided_query: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and (bool(self.items) or bool(self.answer))

    @property
    def unserved(self) -> str:
        """Why no provider could be asked; "" for a query one of them answered, if only with nothing."""

        return "" if any(event.reason == NO_RESULTS for event in self.fallbacks) else self.error

    @property
    def request_label(self) -> str:
        return request_label(self.query, self.guided_query)


@dataclass(frozen=True)
class SearchRequest:
    """A search query plus an optional one-sentence extraction-focus hint.

    ``guided_query`` biases what the provider highlights on a result page (Exa
    ``highlights.query``); it must not alter the search keywords themselves and
    is ignored by providers that have no highlight concept (Tavily search).
    """

    query: str
    guided_query: str = ""


@dataclass(frozen=True)
class ExtractRequest:
    """A URL to deep-extract plus an optional one-sentence focus hint."""

    url: str
    guided_query: str = ""


@dataclass(frozen=True)
class QueryExtractResult:
    url: str
    provider: str = ""
    title: str = ""
    content: str = ""
    error: str = ""
    fallbacks: tuple[SearchFallbackEvent, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # See ``QuerySearchResult.guided_query``.
    guided_query: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.content)

    @property
    def request_label(self) -> str:
        return request_label(self.url, self.guided_query)


def _request_text(request: "SearchRequest | ExtractRequest") -> str:
    """What this request was for, for a log line: the query, or the URL."""

    return getattr(request, "query", "") or getattr(request, "url", "")


def load_search_api_key_entries(env_name: str) -> List[SearchApiKey]:
    """Read named API keys without exposing key material in persistent state."""

    from . import llm_runtime

    pool_by_env = {
        EXA_KEYS_ENV: api_keys.EXA_POOL,
        PARALLEL_KEYS_ENV: api_keys.PARALLEL_POOL,
        NIMBLE_KEYS_ENV: api_keys.NIMBLE_POOL,
        TAVILY_KEYS_ENV: api_keys.TAVILY_POOL,
        "GEMINI_FREE": api_keys.GEMINI_FREE_POOL,
    }
    pool_name = pool_by_env.get(env_name)
    if pool_name is None:
        return [
            SearchApiKey(key_id=_key_id_for_secret(key), key=key)
            for key in llm_runtime._get_key_list(env_name, llm_runtime._read_dotenv())
        ]
    return [
        SearchApiKey(key_id=entry.key_id, key=entry.key)
        for entry in api_keys.resolve_pool(pool_name, llm_runtime._read_dotenv())
    ]


#: The family of search keys' rows in `key_freeze`: `search/<provider>/<key id>`.
FREEZE_FAMILY = "search"


class ApiKeyPool:
    """Persistent key pool that prefers the most recently successful key.

    A key refused after its retries is frozen in `key_freeze`, for `lock_seconds` unless the provider named a time (row
    `search/<provider>/<key id>`), read on every choice, so `finesub quota thaw` in another
    process puts it back at the next choice.
    """

    def __init__(
        self,
        provider: str,
        entries: Sequence[SearchApiKey],
        *,
        state_path: str | Path | None = None,
        lock_seconds: float = DEFAULT_KEY_LOCK_SECONDS,
        now_func: Callable[[], float] = time.time,
    ) -> None:
        self.provider = provider
        self.entries = list(entries)
        self.state_path = Path(state_path) if state_path else _default_state_path()
        self.lock_seconds = float(lock_seconds)
        self.now_func = now_func

    def available_entries(self) -> list[SearchApiKey]:
        now = self.now_func()
        state = self._provider_state()
        indexed = [
            (idx, entry)
            for idx, entry in enumerate(self.entries)
            if not self._is_locked(entry.key_id, now)
        ]
        indexed.sort(
            key=lambda item: (
                state.get(item[1].key_id, {}).get("last_used_at") is not None,
                float(state.get(item[1].key_id, {}).get("last_used_at") or -1.0),
                -item[0],
            ),
            reverse=True,
        )
        return [entry for _, entry in indexed]

    def locked_key_ids(self) -> list[str]:
        now = self.now_func()
        return [
            entry.key_id
            for entry in self.entries
            if self._is_locked(entry.key_id, now)
        ]

    def mark_used(self, entry: SearchApiKey) -> None:
        with self._section() as section:
            keys = section.setdefault("keys", {})
            keys.setdefault(entry.key_id, {})["last_used_at"] = self.now_func()
            for row in keys.values():  # where locks used to live, on every key of the provider
                if isinstance(row, dict):
                    for stale in ("locked_until", "locked_at", "lock_reason"):
                        row.pop(stale, None)
        if self._is_locked(entry.key_id, self.now_func()):
            key_freeze.thaw([self._freeze_row(entry.key_id)], state_path=self.state_path)

    def lock(self, entry: SearchApiKey, reason: str, *, seconds: float | None = None) -> None:
        """Leave `entry` alone for `seconds`: what the provider asked for, else the pool's `lock_seconds`."""

        now = datetime.fromtimestamp(self.now_func(), timezone.utc)
        key_freeze.freeze(
            self._freeze_row(entry.key_id),
            now + timedelta(seconds=self.lock_seconds if seconds is None else seconds),
            " ".join(reason.split())[:160],
            now=now,
            state_path=self.state_path,
        )

    def _freeze_row(self, key_id: str) -> str:
        return key_freeze.row_key(FREEZE_FAMILY, self.provider, key_id)

    def _section(self):
        """Locked read-modify-write of this provider's slice of .state."""

        return state_store.state_section(self.provider, self.state_path)

    def _provider_state(self) -> dict[str, dict[str, Any]]:
        return state_store.read_section(self.provider, self.state_path).get("keys", {})

    def _is_locked(self, key_id: str, now: float) -> bool:
        moment = datetime.fromtimestamp(now, timezone.utc)
        return key_freeze.frozen(
            self._freeze_row(key_id), now=moment, state_path=self.state_path
        ) is not None



def _select_pool(
    entries: Sequence[SearchApiKey],
    *,
    pool_selector: Sequence[str],
    pool_size: int,
) -> list[SearchApiKey]:
    if pool_selector:
        selected = [
            entry
            for entry in entries
            if entry.key_id in pool_selector or entry.key in pool_selector
        ]
        if len(selected) > max(0, int(pool_size)):
            current_reporter().warning(
                "key-pool-oversized",
                f"API key pool selects {len(selected)} keys; the recommended "
                f"maximum is {max(0, int(pool_size))}",
                impact="过大的池可能触发供应商风控",
            )
        return selected
    return list(entries[: max(0, int(pool_size))])


def _as_search_request(item: "str | SearchRequest") -> SearchRequest:
    if isinstance(item, SearchRequest):
        return SearchRequest(query=(item.query or "").strip(), guided_query=item.guided_query)
    return SearchRequest(query=(str(item) or "").strip())


@dataclass(frozen=True)
class _Door:
    """One way to ask a provider: without a key, or with the keys of its pool."""

    provider: str
    url: str
    pool: ApiKeyPool
    ask: Callable[[Any, str], Any]
    keyless: bool = False

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname or ""


class WebSearchClient:
    """Fallback-chain retrieval in `SEARCH_PROVIDER_ORDER` / `EXTRACT_PROVIDER_ORDER`, each provider's keyless door
    before its keys. With every door shut the request is an error result.
    """

    def __init__(
        self,
        *,
        exa_keys: Optional[Sequence[str]] = None,
        exa_pool: Optional[Sequence[str]] = None,
        exa_pool_size: int = DEFAULT_EXA_POOL_SIZE,
        exa_lock_seconds: float = DEFAULT_KEY_LOCK_SECONDS,
        gemma_keys: Optional[Sequence[str]] = None,
        gemma_pool_size: int = DEFAULT_GEMMA4_POOL_SIZE,
        gemma_lock_seconds: float = DEFAULT_KEY_LOCK_SECONDS,
        gemma_rate_limiter: Any | None = None,
        tavily_keys: Optional[Sequence[str]] = None,
        tavily_pool: Optional[Sequence[str]] = None,
        tavily_pool_size: int = DEFAULT_TAVILY_POOL_SIZE,
        tavily_lock_seconds: float = DEFAULT_KEY_LOCK_SECONDS,
        parallel_keys: Optional[Sequence[str]] = None,
        nimble_keys: Optional[Sequence[str]] = None,
        keyless_providers: Collection[str] = api_keys.KEYLESS_SEARCH_PROVIDERS,
        state_path: str | Path | None = None,
        now_func: Callable[[], float] = time.time,
        max_results: int = DEFAULT_SEARCH_MAX_RESULTS,
        timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS,
        query_interval_seconds: float = 1.5,
        client_factory: Callable[..., Any] = llm_http_client,
        sleep_func: Callable[[float], None] = time.sleep,
        max_retries: int = 7,
        provider_flags: Mapping[str, bool] | None = None,
        execution_settings: Any | None = None,
    ) -> None:
        configured_flags = {
            EXA_PROVIDER: api_keys.provider_enabled(api_keys.EXA_POOL),
            GEMMA4_PROVIDER: api_keys.provider_enabled(
                api_keys.GEMMA4_GROUNDED_PROVIDER
            ),
            TAVILY_PROVIDER: api_keys.provider_enabled(api_keys.TAVILY_POOL),
            PARALLEL_PROVIDER: api_keys.provider_enabled(api_keys.PARALLEL_POOL),
            NIMBLE_PROVIDER: api_keys.provider_enabled(api_keys.NIMBLE_POOL),
        }
        if provider_flags is not None:
            configured_flags.update(
                {str(name): bool(enabled) for name, enabled in provider_flags.items()}
            )
        if execution_settings is None:
            from .routing.execution_policy import load_execution_settings

            execution_settings = load_execution_settings()
        # agent-only forbids Gemini model APIs. Exa/Tavily remain valid
        # retrieval services, but Gemma4 grounded is generateContent and must
        # not sneak around the execution backend policy as a search fallback.
        if execution_settings.policy_id == "agent-only":
            configured_flags[GEMMA4_PROVIDER] = False
        self.provider_flags = configured_flags

        if exa_keys is None:
            self.exa_entries = (
                load_search_api_key_entries(EXA_KEYS_ENV)
                if self.provider_flags[EXA_PROVIDER]
                else []
            )
        else:
            self.exa_entries = _select_pool(
                self._entries_for(exa_keys, EXA_KEYS_ENV),
                pool_selector=list(exa_pool or ()),
                pool_size=exa_pool_size,
            )
        self.exa_pool = ApiKeyPool(
            "exa",
            self.exa_entries,
            state_path=state_path,
            lock_seconds=exa_lock_seconds,
            now_func=now_func,
        )
        from .routing.config import GEMINI_FREE_TIER

        if gemma_keys is None:
            self.gemma_entries = (
                load_search_api_key_entries(GEMINI_FREE_TIER)
                if self.provider_flags[GEMMA4_PROVIDER]
                else []
            )
        else:
            self.gemma_entries = _select_pool(
                self._entries_for(gemma_keys, GEMINI_FREE_TIER),
                pool_selector=(),
                pool_size=gemma_pool_size,
            )
        self.gemma_pool = ApiKeyPool(
            GEMMA4_PROVIDER,
            self.gemma_entries,
            state_path=state_path,
            lock_seconds=gemma_lock_seconds,
            now_func=now_func,
        )
        if gemma_rate_limiter is None:
            from .rate_limit import ModelRateLimiter, shared_rate_limiter

            # The process's one limiter unless a ledger is named: a client per
            # call (the MCP server's tools, each stage's own) would otherwise
            # restart the Gemma4 windows from zero each time -- no throttling,
            # and a 429 costs the query its time.
            gemma_rate_limiter = (
                ModelRateLimiter(state_path=state_path)
                if state_path is not None
                else shared_rate_limiter(enabled=True)
            )
        self.gemma_rate_limiter = gemma_rate_limiter
        self._gemma4_failing = False
        if tavily_keys is None:
            self.tavily_entries = (
                load_search_api_key_entries(TAVILY_KEYS_ENV)
                if self.provider_flags[TAVILY_PROVIDER]
                else []
            )
        else:
            self.tavily_entries = _select_pool(
                self._entries_for(tavily_keys, TAVILY_KEYS_ENV),
                pool_selector=list(tavily_pool or ()),
                pool_size=tavily_pool_size,
            )
        self.tavily_pool = ApiKeyPool(
            "tavily",
            self.tavily_entries,
            state_path=state_path,
            lock_seconds=tavily_lock_seconds,
            now_func=now_func,
        )
        plain_pools = {
            name: ApiKeyPool(
                name,
                (self._entries_for(keys, env_name) if self.provider_flags[name] else []),
                state_path=state_path,
                now_func=now_func,
            )
            for name, env_name, keys in (
                (PARALLEL_PROVIDER, PARALLEL_KEYS_ENV, parallel_keys),
                (NIMBLE_PROVIDER, NIMBLE_KEYS_ENV, nimble_keys),
            )
        }
        self.keyless_pools = {
            name: ApiKeyPool(
                name,
                [SearchApiKey(key_id=KEYLESS_ENTRY_ID, key="")],
                state_path=state_path,
                now_func=now_func,
            )
            for name in keyless_providers
            if self.provider_flags[name]
        }

        def doors(
            provider: str, keyless_url: str, keyless_ask: Callable, url: str, ask: Callable, pool: ApiKeyPool
        ) -> list[_Door]:
            found = [_Door(provider, url, pool, ask)] if self.provider_flags[provider] and pool.entries else []
            if provider in self.keyless_pools:
                found.insert(0, _Door(provider, keyless_url, self.keyless_pools[provider], keyless_ask, keyless=True))
            return found

        by_provider = {
            EXA_PROVIDER: doors(
                EXA_PROVIDER, EXA_MCP_URL, self._exa_search_keyless, EXA_SEARCH_URL, self._exa_search, self.exa_pool),
            PARALLEL_PROVIDER: doors(
                PARALLEL_PROVIDER, PARALLEL_MCP_URL, self._parallel_search_keyless,
                PARALLEL_SEARCH_URL, self._parallel_search, plain_pools[PARALLEL_PROVIDER]),
            NIMBLE_PROVIDER: doors(
                NIMBLE_PROVIDER, NIMBLE_SEARCH_URL, self._nimble_search,
                NIMBLE_SEARCH_URL, self._nimble_search, plain_pools[NIMBLE_PROVIDER]),
            TAVILY_PROVIDER: doors(
                TAVILY_PROVIDER, TAVILY_SEARCH_URL, self._tavily_search,
                TAVILY_SEARCH_URL, self._tavily_search, self.tavily_pool),
            GEMMA4_PROVIDER: doors(
                GEMMA4_PROVIDER, "", self._gemma4_search, GEMMA4_GENERATE_URL, self._gemma4_search, self.gemma_pool),
        }
        self._search_doors = [door for name in SEARCH_PROVIDER_ORDER for door in by_provider[name]]
        by_provider = {
            EXA_PROVIDER: doors(
                EXA_PROVIDER, EXA_MCP_URL, self._exa_extract_keyless, EXA_CONTENTS_URL, self._exa_extract, self.exa_pool),
            TAVILY_PROVIDER: doors(
                TAVILY_PROVIDER, TAVILY_EXTRACT_URL, self._tavily_extract,
                TAVILY_EXTRACT_URL, self._tavily_extract, self.tavily_pool),
            GEMMA4_PROVIDER: doors(
                GEMMA4_PROVIDER, "", self._gemma4_extract, GEMMA4_GENERATE_URL, self._gemma4_extract, self.gemma_pool),
        }
        self._extract_doors = [door for name in EXTRACT_PROVIDER_ORDER for door in by_provider[name]]
        #: Parallel asks for one id through a conversation and uses it for its free-tier limits.
        self._parallel_session = uuid.uuid4().hex
        self.max_results = max_results
        self.timeout_seconds = timeout_seconds
        self.query_interval_seconds = query_interval_seconds
        self.client_factory = client_factory
        self.sleep_func = sleep_func
        self.max_retries = int(max_retries)
        self._last_query_at: float | None = None
        # Serializes _pace across threads (parallel query rounds share one
        # client): the read-sleep-write on _last_query_at is a check-then-act.
        self._pace_lock = threading.Lock()

    def has_provider(self) -> bool:
        """Whether any search provider is enabled and has what it needs (it may still be locked or fail when asked)."""

        return bool(self._search_doors)

    @staticmethod
    def _entries_for(
        keys: Optional[Sequence[str]], env_name: str
    ) -> list[SearchApiKey]:
        if keys is not None:
            return [SearchApiKey(key_id=_key_id_for_secret(key), key=key) for key in keys]
        return load_search_api_key_entries(env_name)

    #: How much of a query or URL a log line carries. Long enough to recognise
    #: which request this was, short enough that the line stays one line.
    _LABEL_CHARS = 120

    @classmethod
    def _one_line(cls, text: str) -> str:
        """Collapse, redact, trim -- in that order.

        A provider error quotes the request URL, and a user's own endpoint or
        proxy may be written `https://user:token@host`. This file exists to be
        sent to a developer, so it follows the same rule `doctor` output does.
        """

        collapsed = " ".join(redact_credentials(str(text)).split())
        if len(collapsed) <= cls._LABEL_CHARS:
            return collapsed
        return collapsed[: cls._LABEL_CHARS - 1] + "…"

    def _report_request(
        self,
        provider: str,
        label: str,
        status: str,
        elapsed: float | None,
        attempt: int,
    ) -> None:
        """One line per provider request: who, what for, how it went.

        Status plus a one-line description, deliberately -- result bodies and
        extracted page text belong in the artifacts, not in the file a user
        sends when something went wrong. Both halves are trimmed: a provider
        that answers an error with a page of HTML would otherwise put all of it
        on this line.
        """

        fields: dict[str, object] = {"provider": provider, "status": self._one_line(status)}
        if label:
            fields["for"] = self._one_line(label)
        if elapsed is not None:
            fields["sec"] = f"{elapsed:.2f}"
        if attempt:
            fields["retry"] = attempt
        current_reporter().debug("web search request", fields)

    def _try_door(
        self,
        door: _Door,
        request: "SearchRequest | ExtractRequest",
        *,
        errors: List[str],
        fallbacks: List[SearchFallbackEvent],
    ) -> Any | None:
        """Ask ``request`` of one door, key by key; None means on to the next door.

        A refusal of the key locks it (not a 403) and continues to the next; any
        other provider error records the event and stops the pool -- at once
        when re-sending could not help (a 400 for a bad URL or an overlong
        query, an answer with nothing usable in it), after the retries when it
        could (`_worth_retrying`); a timeout gets `TIMEOUT_RETRIES` of them, and a
        keyless door never more than one, having others behind it.

        Every provider request in the harness passes through here -- search and
        extract -- so this is where the run log learns
        that retrieval happened at all, the query or URL included: short by
        nature, unlike a prompt, and the one detail that makes the line worth
        reading.
        """

        pool, provider, label = door.pool, door.provider, _request_text(request)
        if not pool.available_entries():
            fallbacks.append(
                SearchFallbackEvent(
                    provider=provider,
                    reason="all_pool_keys_locked",
                    detail=",".join(pool.locked_key_ids()),
                )
            )
            return None
        host = door.host
        route = current_route()
        # Granted only when something will be sent: a probe holds its slot until `probing` below ends.
        gate = HOST_BREAKER.gate_optional(host, route)
        if gate is Gate.SKIP:
            errors.append(f"{provider}: {HostUnreachableError(host, route)}")
            fallbacks.append(
                SearchFallbackEvent(provider=provider, reason="host_unreachable", detail=host)
            )
            return None
        # A probe is one request: it asks whether the host is back, nothing more.
        max_retries = 0 if gate is Gate.PROBE else self.max_retries
        if door.keyless:
            max_retries = min(max_retries, KEYLESS_WAITS)
        retry_until = float("inf")
        if provider == GEMMA4_PROVIDER:
            retry_until = time.monotonic() + (
                GEMMA4_FAILING_RETRY_SECONDS if self._gemma4_failing else GEMMA4_RETRY_SECONDS
            )
        with HOST_BREAKER.probing(host, route, gate):
            sent = False
            for entry in pool.available_entries():
                timeouts = 0
                for attempt in range(max_retries + 1):  # 1 original + max_retries
                    # Asked again before every re-send: another thread may have reached the verdict meanwhile.
                    if sent and HOST_BREAKER.unreachable(host, route):
                        errors.append(f"{provider}: {HostUnreachableError(host, route)}")
                        fallbacks.append(
                            SearchFallbackEvent(provider=provider, reason="host_unreachable", detail=host)
                        )
                        return None
                    sent = True
                    delay = 0.5 * (2**attempt)
                    last = attempt >= max_retries
                    try:
                        started = time.monotonic()
                        result = door.ask(request, entry.key)
                        pool.mark_used(entry)
                        if provider == GEMMA4_PROVIDER:
                            self._gemma4_failing = False
                        self._report_request(
                            provider, label, "ok", time.monotonic() - started, attempt
                        )
                        return result
                    except _KeyUnusableError as exc:
                        self._report_request(
                            provider, label, f"key-unusable: {exc}", None, attempt
                        )
                        spent = last or attempt >= exc.retries
                        delay = max(delay, exc.retry_after or 0.0) if exc.retries else delay
                        if spent or time.monotonic() + delay > retry_until:
                            if provider == GEMMA4_PROVIDER:
                                self._gemma4_failing = True
                            errors.append(f"{provider}: {exc}")
                            # Out of time is not refused for good: a 429 may be over with its minute.
                            locks = exc.locks and spent
                            if locks:
                                rest = exc.retry_after and max(exc.retry_after, KEYLESS_REST_SECONDS)
                                pool.lock(entry, str(exc), seconds=rest)
                            fallbacks.append(
                                SearchFallbackEvent(
                                    provider=provider,
                                    reason="key_locked" if locks else "key_refused",
                                    detail=str(exc),
                                    key_id=entry.key_id,
                                )
                            )
                            break  # proceed to next key
                        self.sleep_func(delay)
                    except Exception as exc:
                        self._report_request(
                            provider, label, f"{type(exc).__name__}: {exc}", None, attempt
                        )
                        # A refused or reset connect is retried like a timeout -- once --
                        # not through the backoff ladder meant for an overloaded provider.
                        timeouts += _is_timeout(exc) or is_connect_failure(exc)
                        if (
                            last
                            or (door.keyless and attempt >= 1)
                            or time.monotonic() + delay > retry_until
                            or not _worth_retrying(exc)
                            or timeouts > (0 if door.keyless else TIMEOUT_RETRIES)
                        ):
                            if provider == GEMMA4_PROVIDER:
                                self._gemma4_failing = _worth_retrying(exc)
                            errors.append(f"{provider}: {exc}")
                            fallbacks.append(
                                SearchFallbackEvent(
                                    provider=provider,
                                    reason=NO_RESULTS if isinstance(exc, _NothingFound) else "provider_error",
                                    detail=str(exc),
                                    key_id=entry.key_id,
                                )
                            )
                            return None  # stop pool search (equivalent to break of outer loop)
                        self.sleep_func(delay)
        return None

    def search(self, query: str, guided_query: str = "") -> QuerySearchResult:
        query = (query or "").strip()
        if not query:
            return QuerySearchResult(query=query, error="empty query")
        results = self.search_many([SearchRequest(query=query, guided_query=guided_query)])
        return results[0] if results else QuerySearchResult(query=query, error="empty query")

    def extract(self, url: str, guided_query: str = "") -> QueryExtractResult:
        """Deep-extract a single URL's page content (`EXTRACT_PROVIDER_ORDER`)."""

        url = (url or "").strip()
        if not url:
            return QueryExtractResult(url=url, error="empty url")
        results = self.extract_many([ExtractRequest(url=url, guided_query=guided_query)])
        return results[0] if results else QueryExtractResult(url=url, error="empty url")

    def search_many(
        self,
        queries: Sequence["str | SearchRequest"],
        *,
        max_queries: int | None = None,
    ) -> List[QuerySearchResult]:
        """Search deduplicated queries in order, keeping at most ``max_queries``.

        Items may be plain strings or :class:`SearchRequest` (query + optional
        guided query). Dedup is by ``(query, guided query)``: the guided query
        changes what the provider highlights, so the same keywords aimed at a
        different question are a second request, not a repeat. Results come
        back one per surviving request, in order, each stamped with its guided
        query.
        """

        seen: set[tuple[str, str]] = set()
        selected: List[SearchRequest] = []
        for item in queries:
            request = _as_search_request(item)
            normalized = (request.query.lower(), guided_query_key(request.guided_query))
            if not request.query or normalized in seen:
                continue
            seen.add(normalized)
            selected.append(request)
            if max_queries is not None and len(selected) >= max_queries:
                break
        results: list[QuerySearchResult | None] = [None] * len(selected)
        errors: list[list[str]] = [[] for _ in selected]
        fallbacks: list[list[SearchFallbackEvent]] = [[] for _ in selected]

        pending = list(range(len(selected)))
        for door in self._search_doors:
            pending = [idx for idx in pending if not self._ask(door, idx, selected, results, errors, fallbacks)]
        for idx in pending:
            results[idx] = QuerySearchResult(
                query=selected[idx].query,
                error="; ".join(errors[idx]) or _nobody_asked(fallbacks[idx]),
                fallbacks=tuple(fallbacks[idx]),
            )
        # Providers build results without knowing the focus hint; stamp it
        # here, where request and result are still index-aligned, so nothing
        # downstream has to reconstruct that pairing by position.
        return [
            replace(result, guided_query=selected[idx].guided_query)
            for idx, result in enumerate(results)
            if result is not None
        ]

    def extract_many(
        self,
        requests: Sequence[ExtractRequest],
        *,
        max_urls: int | None = None,
    ) -> List[QueryExtractResult]:
        """Extract deduplicated URLs in order, keeping at most ``max_urls``.

        Dedup is by ``(url, guided query)``: re-reading one page for a
        different purpose returns different content, so it is a second
        request. See :meth:`search_many`.
        """

        seen: set[tuple[str, str]] = set()
        selected: List[ExtractRequest] = []
        for request in requests:
            url = (request.url or "").strip()
            key = (url, guided_query_key(request.guided_query))
            if not url or key in seen:
                continue
            seen.add(key)
            selected.append(ExtractRequest(url=url, guided_query=request.guided_query))
            if max_urls is not None and len(selected) >= max_urls:
                break
        results: list[QueryExtractResult | None] = [None] * len(selected)
        errors: list[list[str]] = [[] for _ in selected]
        fallbacks: list[list[SearchFallbackEvent]] = [[] for _ in selected]

        pending = list(range(len(selected)))
        for door in self._extract_doors:
            pending = [idx for idx in pending if not self._ask(door, idx, selected, results, errors, fallbacks)]
        for idx in pending:
            results[idx] = QueryExtractResult(
                url=selected[idx].url,
                error="; ".join(errors[idx]) or "no extract provider available",
                fallbacks=tuple(fallbacks[idx]),
            )
        # See ``search_many``: stamp the focus hint while indexes still align.
        return [
            replace(result, guided_query=selected[idx].guided_query)
            for idx, result in enumerate(results)
            if result is not None
        ]

    def _ask(
        self,
        door: _Door,
        idx: int,
        selected: Sequence[Any],
        results: list[Any],
        errors: list[list[str]],
        fallbacks: list[list[SearchFallbackEvent]],
    ) -> bool:
        """Put request `idx` to `door`; True when `results` now has its answer."""

        if door.pool.available_entries():
            self._pace()
        result = self._try_door(door, selected[idx], errors=errors[idx], fallbacks=fallbacks[idx])
        if result is None:
            return False
        results[idx] = replace(result, fallbacks=tuple(fallbacks[idx]))
        return True

    def _pace(self) -> None:
        # Sleeping under the lock is the point: concurrent callers queue up
        # and depart one interval apart instead of all reading the same
        # _last_query_at and firing together.
        with self._pace_lock:
            now = time.monotonic()
            if self._last_query_at is not None:
                wait = self.query_interval_seconds - (now - self._last_query_at)
                if wait > 0:
                    self.sleep_func(wait)
            self._last_query_at = time.monotonic()

    def _post_json(
        self,
        url: str,
        *,
        payload: Mapping[str, Any],
        api_key: str,
        headers: Mapping[str, str],
        key_error_statuses: set[int],
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        response = self._post(
            url,
            payload=payload,
            api_key=api_key,
            headers=headers,
            key_error_statuses=key_error_statuses,
            timeout_seconds=timeout_seconds,
        )
        data = response.json()
        return data if isinstance(data, Mapping) else {}

    def _post(
        self,
        url: str,
        *,
        payload: Mapping[str, Any],
        api_key: str,
        headers: Mapping[str, str],
        key_error_statuses: set[int],
        timeout_seconds: float | None = None,
    ) -> Any:
        seconds = timeout_seconds or self.timeout_seconds
        if not api_key:
            seconds = min(seconds, KEYLESS_TIMEOUT_SECONDS)
        timeout = httpx.Timeout(seconds, connect=min(SEARCH_CONNECT_TIMEOUT_SECONDS, seconds))
        with track_reach(url), self.client_factory(timeout=timeout) as client:
            response = client.post(url, json=dict(payload), headers=dict(headers))
        if response.status_code in key_error_statuses:
            body = _error_body(response.text, api_key)
            raise _KeyUnusableError(
                f"HTTP {response.status_code}: {body}",
                status_code=response.status_code,
                keyless=not api_key,
                retry_after=response.headers.get("retry-after"),
            )
        if response.status_code >= 400:
            body = _error_body(response.text, api_key)
            raise _ProviderHTTPError(response.status_code, body)
        return response

    def _mcp_call(self, url: str, tool: str, arguments: Mapping[str, Any]) -> str:
        """What one MCP tool call answered, asked without a key."""

        response = self._post(
            url,
            payload={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments},
            },
            api_key="",
            headers={"Accept": "application/json, text/event-stream"},
            key_error_statuses=_DEFAULT_KEY_ERROR_STATUSES,
        )
        text, failed = _mcp_text(response.text)
        if failed and "rate limit" in text.lower():  # Exa's comes as a tool error in a 200 too (2026-12-25), over in seconds
            raise _KeyUnusableError(
                f"tool call failed: {text[:200]}", status_code=429, keyless=True,
                retry_after=response.headers.get("retry-after", "2"),
            )
        if failed or not text:
            raise RuntimeError(f"tool call failed: {text[:200]}")
        return text

    def _nimble_search(self, request: SearchRequest, api_key: str) -> QuerySearchResult:
        # No parameter for a goal; `country: JP, locale: ja` brought it no closer to Exa (2026-12-25).
        data = self._post_json(
            NIMBLE_SEARCH_URL,
            payload={"query": request.query, "max_results": self.max_results},
            api_key=api_key,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            key_error_statuses=_DEFAULT_KEY_ERROR_STATUSES,
        )
        return _search_result(
            request, NIMBLE_PROVIDER, data, lambda item: str(item.get("description") or ""))

    def _parallel_search_keyless(self, request: SearchRequest, _api_key: str) -> QuerySearchResult:
        text = self._mcp_call(PARALLEL_MCP_URL, "web_search", {
            "objective": (request.guided_query or request.query).strip(),
            "search_queries": [request.query],
            "session_id": self._parallel_session,
        })
        # The tool takes no result count and answers with ten.
        return _search_result(
            request, PARALLEL_PROVIDER, _json_mapping(text), _parallel_snippet, limit=self.max_results)

    def _parallel_search(self, request: SearchRequest, api_key: str) -> QuerySearchResult:
        # `mode` is left at its default, `advanced`, the most thorough one.
        data = self._post_json(
            PARALLEL_SEARCH_URL,
            payload={
                "objective": (request.guided_query or request.query).strip(),
                "search_queries": [request.query],
                "advanced_settings": {"max_results": self.max_results},
            },
            api_key=api_key,
            headers={"x-api-key": api_key},
            key_error_statuses=_DEFAULT_KEY_ERROR_STATUSES,
        )
        return _search_result(request, PARALLEL_PROVIDER, data, _parallel_snippet)

    def _exa_search_keyless(self, request: SearchRequest, _api_key: str) -> QuerySearchResult:
        goal = (request.guided_query or request.query).strip()
        text = self._mcp_call(EXA_MCP_URL, "web_search_advanced_exa", {
            "query": request.query,
            "objective": goal,
            "numResults": self.max_results,
            "type": "auto",
            "enableHighlights": True,
            "highlightsQuery": goal,
        })
        return _search_result(request, EXA_PROVIDER, _json_mapping(text), _exa_snippet)

    def _exa_extract_keyless(self, request: ExtractRequest, _api_key: str) -> QueryExtractResult:
        arguments: dict[str, Any] = {"urls": [request.url], "maxCharacters": EXA_FETCH_MAX_CHARACTERS}
        if request.guided_query.strip():
            arguments["query"] = request.guided_query.strip()
        # "# <title>", a few "Name: value" lines, a blank line, the page.
        head, _, content = self._mcp_call(EXA_MCP_URL, "web_fetch_exa", arguments).partition("\n\n")
        if not head.startswith("# ") or not content.strip():
            raise RuntimeError(f"no page text: {head[:200]}")
        return QueryExtractResult(
            url=request.url, provider=EXA_PROVIDER, title=head.split("\n", 1)[0][2:].strip(), content=content.strip())

    def _exa_search(self, request: SearchRequest, api_key: str) -> QuerySearchResult:
        highlight_query = (request.guided_query or request.query).strip()
        payload = {
            "query": request.query,
            "numResults": self.max_results,
            "type": "deep",
            "contents": {
                "highlights": {"query": highlight_query},
                "summary": True,
                "maxAgeHours": EXA_MAX_AGE_HOURS,
            },
        }
        data = self._post_json(
            EXA_SEARCH_URL,
            payload=payload,
            api_key=api_key,
            headers={"x-api-key": api_key},
            key_error_statuses=_EXA_KEY_ERROR_STATUSES,
        )
        return _search_result(request, EXA_PROVIDER, data, _exa_snippet)

    def _tavily_search(self, request: SearchRequest, api_key: str) -> QuerySearchResult:
        payload = {
            "query": request.query,
            "auto_parameters": True,
            "include_answer": "advanced",
            "max_results": self.max_results,
        }
        data = self._post_json(
            TAVILY_SEARCH_URL,
            payload=payload,
            api_key=api_key,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else _TAVILY_KEYLESS_HEADERS,
            key_error_statuses=_TAVILY_KEY_ERROR_STATUSES,
        )
        return _search_result(
            request, TAVILY_PROVIDER, data, lambda item: str(item.get("content") or ""))

    def _exa_extract(self, request: ExtractRequest, api_key: str) -> QueryExtractResult:
        url = request.url
        payload: dict[str, Any] = {
            "ids": [url],
            "summary": True,
            "maxAgeHours": EXA_MAX_AGE_HOURS,
        }
        guided = request.guided_query.strip()
        if guided:
            payload["highlights"] = {"query": guided}
        data = self._post_json(
            EXA_CONTENTS_URL,
            payload=payload,
            api_key=api_key,
            headers={"x-api-key": api_key},
            key_error_statuses=_EXA_KEY_ERROR_STATUSES,
        )
        item = next(
            (row for row in data.get("results", []) if isinstance(row, Mapping)), {}
        )
        content = _exa_snippet(item)
        if not content:
            raise RuntimeError("exa contents returned no content")
        return QueryExtractResult(url=url, provider="exa", title=str(item.get("title", "")), content=content)

    def _tavily_extract(self, request: ExtractRequest, api_key: str) -> QueryExtractResult:
        url = request.url
        payload: dict[str, Any] = {
            "urls": [url],
            "chunks_per_source": TAVILY_EXTRACT_CHUNKS_PER_SOURCE,
        }
        guided = request.guided_query.strip()
        if guided:
            payload["query"] = guided
        data = self._post_json(
            TAVILY_EXTRACT_URL,
            payload=payload,
            api_key=api_key,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else _TAVILY_KEYLESS_HEADERS,
            key_error_statuses=_TAVILY_KEY_ERROR_STATUSES,
        )
        item = next(
            (row for row in data.get("results", []) if isinstance(row, Mapping)), {}
        )
        content = str(item.get("raw_content") or item.get("content") or "").strip()
        if not content:
            failed = data.get("failed_results") or []
            reason = ""
            if failed and isinstance(failed[0], Mapping):
                reason = str(failed[0].get("error", ""))
            raise RuntimeError(
                "tavily extract returned no content" + (f": {reason}" if reason else "")
            )
        return QueryExtractResult(url=url, provider="tavily", content=content)

    def _gemma4_ask(self, prompt: str, *, api_key: str) -> tuple[str, dict[str, Any]]:
        """One grounded answer: its text and Google's grounding metadata.

        Thinking is off: on 2026-12-25 a grounded query took 3-13 s without it, 27-56 s with it (Gemma 4 31B: 50-140 s).
        Google hands over no result text of its own, only links and which sentence of the answer rests on which, so the
        model has to write down what it found: told to search and stop, it returns nothing to use.
        """

        from .routing.config import GEMINI_FREE_TIER, ModelEndpoint
        from .token_budget import default_token_counter

        endpoint = ModelEndpoint(GEMINI_FREE_TIER, GEMMA4_MODEL)
        # Per key, as the main path books its calls (`llm_runtime`): each free
        # key has its own RPM/TPM, so one shared bucket ran a pool at one
        # key's pace.
        key_id = next(
            (entry.key_id for entry in self.gemma_entries if entry.key == api_key),
            _key_id_for_secret(api_key),
        )
        self.gemma_rate_limiter.acquire(
            endpoint, default_token_counter().count_text(prompt), key_id=key_id
        )
        response = self._post_json(
            GEMMA4_GENERATE_URL,
            payload={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "tools": [{"google_search": {}}],
                "generationConfig": {
                    "maxOutputTokens": GEMMA4_MAX_OUTPUT_TOKENS,
                    "temperature": 0.2,
                    "thinkingConfig": {"thinkingLevel": "minimal"},
                },
            },
            api_key=api_key,
            headers={"x-goog-api-key": api_key},
            key_error_statuses=_GEMMA4_KEY_ERROR_STATUSES,
            timeout_seconds=min(GEMMA4_TIMEOUT_SECONDS, self.timeout_seconds),
        )
        text = _gemma4_response_text(response)
        grounding = gemini_grounding_metadata(response)
        if not text or not gemini_grounding_chunks(grounding):
            raise _UngroundedAnswer("Gemma4 answered without a search result")
        return text, {
            "web_search_queries": gemini_grounding_queries(grounding),
            "grounding_chunks": gemini_grounding_chunks(grounding),
        }

    def _gemma4_search(self, request: SearchRequest, api_key: str) -> QuerySearchResult:
        query, guided_query = request.query, request.guided_query
        text, metadata = self._gemma4_ask(
            _gemma4_prompt(
                query,
                "Then list what the results say, one line per source: the source's title, then its facts relevant to "
                f"{guided_query.strip() or 'the query'}, in the source's own words and language, not translated. "
                "At most 8 lines.",
            ),
            api_key=api_key,
        )
        return QuerySearchResult(
            query=query,
            provider=GEMMA4_PROVIDER,
            items=tuple(
                SearchResultItem(title=chunk["title"], url=chunk["url"], snippet="")
                for chunk in metadata["grounding_chunks"][: self.max_results]
            ),
            answer=text,
            metadata=metadata,
        )

    def _gemma4_extract(self, request: ExtractRequest, api_key: str) -> QueryExtractResult:
        url, guided_query = request.url, request.guided_query
        # Percent-escapes decoded: the model copies the address into its search.
        decoded = unquote(url)
        text, metadata = self._gemma4_ask(
            _gemma4_prompt(
                decoded,
                "Then write down what the page at that address says"
                + (f" about: {guided_query.strip()}" if guided_query.strip() else "")
                + f". Only that page counts; if the results do not include it, answer {_GEMMA4_PAGE_NOT_FOUND}.",
            ),
            api_key=api_key,
        )
        # A source's title is its site's domain: with none of this site's among them, the text is about other pages.
        host = "." + (urlsplit(url).hostname or "").lower()
        on_site = any(
            chunk["title"] and host.endswith("." + chunk["title"].lower().removeprefix("www."))
            for chunk in metadata["grounding_chunks"]
        )
        if _GEMMA4_PAGE_NOT_FOUND in text or not on_site:
            raise RuntimeError("Gemma4 did not find this page")
        return QueryExtractResult(url=url, provider=GEMMA4_PROVIDER, content=text, metadata=metadata)


def _exa_snippet(item: Mapping[str, Any]) -> str:
    """Clean an Exa search/contents row to text (summary + highlights).

    Only the textual fields are kept; image/favicon URLs are intentionally
    dropped so they never reach the model.
    """

    parts: List[str] = []
    summary = str(item.get("summary") or "").strip()
    if summary:
        parts.append(summary)
    highlights = item.get("highlights")
    if isinstance(highlights, (list, tuple)):
        for highlight in highlights:
            text = str(highlight or "").strip()
            if text:
                parts.append(text)
    if not parts:
        text = str(item.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


_GEMMA4_PAGE_NOT_FOUND = "PAGE_NOT_FOUND"


def _gemma4_prompt(query: str, then: str) -> str:
    return (
        f"Use the Google Search tool once with exactly this query: {query}\n{then}\n"
        "No introduction, no analysis, no further searches."
    )


def _gemma4_response_text(response: Mapping[str, Any]) -> str:
    candidates = response.get("candidates")
    if not isinstance(candidates, Sequence) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return ""
    content = first.get("content")
    if not isinstance(content, Mapping):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, Sequence):
        return ""
    return "".join(
        str(part.get("text") or "") for part in parts if isinstance(part, Mapping) and not part.get("thought")
    ).strip()


# The three readers below are about the *Gemini response shape*, not about the
# Gemma4 search provider that first needed them: `client.py` reads the same
# `groundingMetadata` off a `google_search` reply to build its URL ledger. One
# owner, so a shape change is found once.
def gemini_grounding_metadata(response: Mapping[str, Any]) -> Mapping[str, Any]:
    candidates = response.get("candidates")
    if not isinstance(candidates, Sequence) or not candidates:
        return {}
    first = candidates[0]
    if not isinstance(first, Mapping):
        return {}
    metadata = first.get("groundingMetadata") or first.get("grounding_metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def gemini_grounding_chunks(metadata: Mapping[str, Any]) -> list[dict[str, str]]:
    raw_chunks = metadata.get("groundingChunks") or metadata.get("grounding_chunks") or []
    chunks: list[dict[str, str]] = []
    if not isinstance(raw_chunks, Sequence):
        return chunks
    for chunk in raw_chunks:
        if not isinstance(chunk, Mapping):
            continue
        web = chunk.get("web")
        if not isinstance(web, Mapping):
            continue
        url = str(web.get("uri") or web.get("url") or "").strip()
        title = str(web.get("title") or "").strip()
        if url or title:
            chunks.append({"url": url, "title": title})
    return chunks


def gemini_grounding_queries(metadata: Mapping[str, Any]) -> list[str]:
    """The queries the model actually ran, in the order it reports them."""

    raw_queries = (
        metadata.get("webSearchQueries") or metadata.get("web_search_queries") or []
    )
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        return []
    return [str(item) for item in raw_queries]


class _NothingFound(RuntimeError):
    """The provider ran the query and its list of results is empty."""


class _UngroundedAnswer(RuntimeError):
    """Gemma4 lost its search on the way (an empty turn, or text with no source), which happens at random and mostly
    comes back within two seconds."""


class _KeyUnusableError(RuntimeError):
    """The provider refused the key, not the request as such; try the next key, then the next provider.

    What the status is worth:

    * 429 comes back on its own when it is a rate limit, so it walks the backoff ladder first.
    * 403 does not say whose fault it is. Exa answers a query its content policy blocks with one, Gemini has given them
      to valid keys and taken the same call a moment later, and a proxy sends its own. One more try, and never a lock.
    * 401, 402, Tavily's 432/433: bad key or credits spent. The same answer comes back, so the key is locked at once.

    Without a key any of them shuts the door for as long as its `Retry-After` says (Nimble's free day, Tavily's burst), an
    hour when it says nothing (Exa's 403 to a proxied connection); a wait of seconds is waited out first.
    """

    def __init__(
        self, message: str, *, status_code: int, keyless: bool = False, retry_after: str | None = None
    ) -> None:
        super().__init__(message)
        #: How long to leave the door alone, by the provider's own word; None: the pool's default.
        self.retry_after: float | None = None
        if keyless:
            if (retry_after or "").strip().isdigit():
                self.retry_after = min(max(float(retry_after), 1.0), 24 * 3600.0)
            self.locks = True
            self.retries = KEYLESS_WAITS if (self.retry_after or float("inf")) <= KEYLESS_WAIT_SECONDS else 0
            return
        self.locks = status_code != 403
        self.retries = {429: 1_000, 403: 1}.get(status_code, 0)


def _search_result(
    request: SearchRequest,
    provider: str,
    data: Mapping[str, Any],
    snippet: Callable[[Mapping[str, Any]], str],
    *,
    limit: int | None = None,
) -> QuerySearchResult:
    """A provider's `results` rows as ours.

    Nothing at all is a failure, so the next door is asked: an endpoint may change its answer without notice, and an
    empty success would read as "the web has nothing on this"."""

    items = tuple(
        SearchResultItem(title=str(item.get("title") or ""), url=str(item.get("url") or ""), snippet=snippet(item))
        for item in data.get("results") or []
        if isinstance(item, Mapping)
    )
    answer = str(data.get("answer") or "")
    if not items and not answer:
        # Without the list itself the endpoint said something else, which is no word on what the web has.
        raise (_NothingFound if isinstance(data.get("results"), list) else RuntimeError)("answered with no results")
    return QuerySearchResult(query=request.query, provider=provider, items=items[:limit], answer=answer)


def _parallel_snippet(item: Mapping[str, Any]) -> str:
    return "\n".join(str(text) for text in item.get("excerpts") or [])


def _mcp_text(body: str) -> tuple[str, bool]:
    """What a `tools/call` said, from a plain JSON-RPC body or its one SSE event, and whether that is an error."""

    line = next((line[5:] for line in body.split("\n") if line.startswith("data:")), body)
    message = json.loads(line)
    if "error" in message:
        return str(message["error"]), True
    result = message.get("result") or {}
    text = "".join(str(part.get("text") or "") for part in result.get("content") or [])
    return text, bool(result.get("isError"))


def _json_mapping(text: str) -> Mapping[str, Any]:
    data = json.loads(text)
    return data if isinstance(data, Mapping) else {}


def _error_body(text: str, api_key: str) -> str:
    """The start of an error body, safe to quote: the key goes before the cut,
    so a key that straddles it cannot leave its first half behind."""

    return (text.replace(api_key, "[redacted]") if api_key else text)[:200]


class _ProviderHTTPError(RuntimeError):
    """Any other error status, carried as `status_code` so the retry rule reads
    the status rather than the wording."""

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code


def _worth_retrying(exc: BaseException) -> bool:
    """Whether the same request on the same key could plausibly succeed.

    The rule every API caller shares (`api_http.is_retryable_http_error`: a
    dropped connection, a timeout, 408/409/425/429/5xx), plus a Gemma4 answer
    that skipped its search. Everything else -- a 400, an answer with no usable
    content -- comes back the same way, and retrying it only spent the
    backoff (about a minute at the default `max_retries`).
    """

    return isinstance(exc, _UngroundedAnswer) or is_retryable_http_error(exc)


def _is_timeout(exc: BaseException) -> bool:
    """A request that got no (complete) answer in time -- httpx's own timeouts
    and the whole-call deadline (`DeadlineExceeded` is one of them)."""

    return isinstance(exc, (httpx.TimeoutException, TimeoutError))


def _cap_soft(
    text: str, limit: int, count_tokens: Callable[[str], int]
) -> str:
    from .token_truncate import cap_tokens

    return cap_tokens((text or "").strip(), limit, count_tokens, marker="…")


def search_result_sections(
    results: Sequence[QuerySearchResult],
    *,
    count_tokens: Callable[[str], int],
    max_snippet_tokens: int = SEARCH_SNIPPET_MAX_TOKENS,
) -> List[tuple[str, str]]:
    """Per-query ``(label, text)`` sections.

    The label is the request identity (``query`` or ``query >> guided``), so
    a caller can tell which request a rendered section answers without
    matching by position. The section body still shows the bare query.
    """

    sections: List[tuple[str, str]] = []
    for result in results:
        lines = [f"--- query: {result.query} ---"]
        if result.unserved:
            lines.append(
                f"（搜索失败：{_cap_soft(result.unserved, _ERROR_TEXT_MAX_TOKENS, count_tokens)}）"
            )
        elif result.error:
            lines.append("（没有搜到结果）")
        else:
            lines.append(f"provider: {result.provider}")
            if result.answer:
                lines.append(
                    f"answer: {_cap_soft(result.answer, max_snippet_tokens, count_tokens)}"
                )
            for item in result.items:
                head = " ".join(part for part in (item.title, f"({item.url})" if item.url else "") if part)
                if head:
                    lines.append(f"- {head}")
                snippet = _cap_soft(item.snippet, max_snippet_tokens, count_tokens)
                if snippet:
                    lines.append(f"  {snippet}")
        sections.append((result.request_label, neutralize_closing_tags("\n".join(lines))))
    return sections


def extract_result_sections(
    results: Sequence[QueryExtractResult],
    *,
    count_tokens: Callable[[str], int],
    max_content_tokens: int = EXTRACT_CONTENT_MAX_TOKENS,
) -> List[tuple[str, str]]:
    """Per-URL ``(label, text)`` deep-extract sections.

    Label is the request identity (``url`` or ``url >> guided``); see
    :func:`search_result_sections`.
    """

    sections: List[tuple[str, str]] = []
    for result in results:
        lines = [f"--- 深度提取 url: {result.url} ---"]
        if result.error:
            lines.append(
                f"（提取失败：{_cap_soft(result.error, _ERROR_TEXT_MAX_TOKENS, count_tokens)}）"
            )
        else:
            lines.append(f"provider: {result.provider}")
            if result.title:
                lines.append(f"title: {result.title}")
            content = _cap_soft(result.content, max_content_tokens, count_tokens)
            if content:
                lines.append(content)
        sections.append((result.request_label, neutralize_closing_tags("\n".join(lines))))
    return sections


def render_search_results(
    results: Sequence[QuerySearchResult],
    *,
    max_total_tokens: int,
    count_tokens: Callable[[str], int] | None = None,
    max_section_tokens: int | None = None,
    max_snippet_tokens: int = SEARCH_SNIPPET_MAX_TOKENS,
) -> "RenderedBlock":
    """Token-budgeted rendering grouped by query, for prompt injection.

    Returns a :class:`~finesub.llm.injection_budget.RenderedBlock`; use ``.text`` for
    the injection and ``.report()`` for artifacts. ``included``/``truncated``/
    ``dropped`` carry query strings.
    """

    from .routing.config import INJECTION_SECTION_MAX_TOKENS
    from .injection_budget import EMPTY_BLOCK, render_budgeted_block

    if not results:
        return EMPTY_BLOCK
    if count_tokens is None:
        from .token_budget import default_token_counter

        count_tokens = default_token_counter().count_text
    return render_budgeted_block(
        search_result_sections(
            results, count_tokens=count_tokens, max_snippet_tokens=max_snippet_tokens
        ),
        count_tokens=count_tokens,
        section_limit=(
            max_section_tokens if max_section_tokens is not None else INJECTION_SECTION_MAX_TOKENS
        ),
        block_limit=max_total_tokens,
    )


def render_extract_results(
    results: Sequence[QueryExtractResult],
    *,
    max_total_tokens: int,
    count_tokens: Callable[[str], int] | None = None,
    max_section_tokens: int | None = None,
    max_content_tokens: int = EXTRACT_CONTENT_MAX_TOKENS,
) -> "RenderedBlock":
    """Token-budgeted rendering of deep-extract results grouped by URL."""

    from .routing.config import INJECTION_SECTION_MAX_TOKENS
    from .injection_budget import EMPTY_BLOCK, render_budgeted_block

    if not results:
        return EMPTY_BLOCK
    if count_tokens is None:
        from .token_budget import default_token_counter

        count_tokens = default_token_counter().count_text
    return render_budgeted_block(
        extract_result_sections(
            results, count_tokens=count_tokens, max_content_tokens=max_content_tokens
        ),
        count_tokens=count_tokens,
        section_limit=(
            max_section_tokens if max_section_tokens is not None else INJECTION_SECTION_MAX_TOKENS
        ),
        block_limit=max_total_tokens,
    )


class SearchUnservedError(RuntimeError):
    """A query of a preparation task or a window could be asked of no provider: the run stops there, unless
    `--accept-flawed` (owner 2026-12-25)."""


#: The reason a preparation accepted in that state is `flawed` for.
SEARCH_FAILED = "search_failed"


def unserved_searches(raw_response: Any) -> list[str]:
    """`QuerySearchResult.unserved` of each query an agent's session put through the harness's `web_search`, one it
    asked again and got served left out; empty where it made none, or searched with its own tool, whose failures the
    harness cannot see."""

    agent = raw_response.get("agent") if isinstance(raw_response, Mapping) else None
    events = agent.get("events") if isinstance(agent, Mapping) else None
    rows = [(str(event.get("query") or ""), str(event["unserved"])) for event in events or ()
            if isinstance(event, Mapping) and "unserved" in event]
    served = {query for query, reason in rows if query and not reason}
    return [reason for query, reason in rows if not reason or query not in served]


def search_failed(raw_response: Any) -> bool:
    """An agent's answer whose session had a search fail: not one to replay, since a resume is there to search."""

    return any(unserved_searches(raw_response))


def _nobody_asked(fallbacks: Sequence[SearchFallbackEvent]) -> str:
    """The error of a request sent to no provider: all of them resting, or none there to ask."""

    resting = [event.provider for event in fallbacks if event.reason == "all_pool_keys_locked" and event.detail]
    if resting:
        return f"every provider is resting after a refusal or a spent quota: {', '.join(dict.fromkeys(resting))}"
    return "no provider available: none is enabled (config.toml [providers]) with a key it needs"


def settle_searches(unserved: Sequence[str], *, where: str, accept_flawed: bool) -> str:
    """What one preparation task's or window's searches came to; ``unserved``: per query, `QuerySearchResult.unserved`.

    "" when each was asked. Otherwise, one being enough (what comes after would most likely fail too, owner
    2026-12-25): `SearchUnservedError`, or under ``accept_flawed`` a warning and the reason, for the caller to mark
    what it makes without them (nothing of it goes into the knowledge base).
    """

    failed = [reason for reason in unserved if reason]
    if not failed:
        return ""
    # The first: it met the refusals, after which the providers rest and later queries are sent nowhere.
    reason = redact_credentials(" ".join(failed[0].split()))
    reason = reason if len(reason) <= _UNSERVED_REASON_CHARS else reason[: _UNSERVED_REASON_CHARS - 1] + "…"
    what = f"{where}的 {len(unserved)} 条联网搜索有 {len(failed)} 条没搜成（{reason}）"
    if not accept_flawed:
        raise SearchUnservedError(
            f"{what}。网络恢复或额度重置后用原命令再跑，会从这里重新搜；免费额度用完的可以填自己的搜索 Key。"
            "不想等就加 --accept-flawed（或在 config.toml 写 [run] accept_flawed = true）继续："
            "没搜成的不带结果，专名可能不准，这部分也不写进知识库")
    current_reporter().warning(
        "search-failed", f"{what}，按 --accept-flawed 继续", impact="没搜成的不带结果，专名可能不准；这部分不写进知识库",
        action="删掉译后字幕、不带 --accept-flawed 再续跑（配置里开着就写 --no-accept-flawed），就会重新搜")
    return reason


#: How much of a search's error the messages of `settle_searches` quote.
_UNSERVED_REASON_CHARS = 300


def search_results_metadata(results: Sequence[QuerySearchResult]) -> List[dict[str, Any]]:
    """Compact per-query metadata for task artifacts (no full snippets)."""

    rows: List[dict[str, Any]] = []
    for result in results:
        row = {
            "query": result.query,
            "provider": result.provider,
            "item_count": len(result.items),
            "has_answer": bool(result.answer),
            "error": result.error,
            "urls": [item.url for item in result.items if item.url][:10],
            "fallbacks": [event.to_dict() for event in result.fallbacks],
        }
        if result.metadata:
            row["provider_metadata"] = _compact_provider_metadata(result.metadata)
        rows.append(row)
    return rows


def extract_results_metadata(
    results: Sequence[QueryExtractResult],
) -> List[dict[str, Any]]:
    """Compact per-URL extract metadata for task artifacts (no full content)."""

    rows: List[dict[str, Any]] = []
    for result in results:
        row = {
            "url": result.url,
            "provider": result.provider,
            "content_chars": len(result.content),
            "error": result.error,
            "fallbacks": [event.to_dict() for event in result.fallbacks],
        }
        if result.metadata:
            row["provider_metadata"] = _compact_provider_metadata(result.metadata)
        rows.append(row)
    return rows


def _compact_provider_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    queries = metadata.get("web_search_queries")
    if isinstance(queries, Sequence) and not isinstance(queries, (str, bytes)):
        compact["web_search_queries"] = [str(item) for item in queries][:10]
    chunks = metadata.get("grounding_chunks")
    if isinstance(chunks, Sequence) and not isinstance(chunks, (str, bytes)):
        compact["grounding_chunks"] = [
            {
                "title": str(chunk.get("title") or "")[:300],
                "url": str(chunk.get("url") or "")[:1000],
            }
            for chunk in chunks
            if isinstance(chunk, Mapping)
        ][:10]
    return compact


#: Hosts whose search-result links redirect to the page found (Gemini's and agy's grounding links): the name check
#: (`knowledge/name_check_step.py`) follows one hop, so the session and the evidence see the page itself.
SEARCH_REDIRECT_HOSTS = frozenset({"vertexaisearch.cloud.google.com"})
#: One redirect hop asks for headers only.
REDIRECT_TIMEOUT_SECONDS = 15


def is_search_redirect(url: str) -> bool:
    return (urlsplit(url).hostname or "").lower() in SEARCH_REDIRECT_HOSTS


def follow_search_redirect(url: str) -> str:
    """The page a search redirect link points to: its ``Location``, one hop, the page itself not read. The link
    unchanged when it is no redirect link, its host is judged unreachable (`HOST_BREAKER`, an optional caller), the
    request fails or answers with no redirect."""

    if not is_search_redirect(url):
        return url
    host = urlsplit(url).hostname or url
    route = current_route()
    gate = HOST_BREAKER.gate_optional(host, route)
    if gate is Gate.SKIP:
        return url
    location = ""
    with HOST_BREAKER.probing(host, route, gate):
        try:
            with api_http_client(timeout=REDIRECT_TIMEOUT_SECONDS) as client, track_reach(url, route=route):
                with client.stream("GET", url) as response:
                    if response.is_redirect:
                        location = response.headers.get("location", "").strip()
        except httpx.HTTPError:
            return url
    target = urljoin(url, location) if location else ""
    return target if target.startswith(("http://", "https://")) else url
