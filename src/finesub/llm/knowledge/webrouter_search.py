"""Optional keyless searches for the local name check. No page extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Sequence
from urllib.parse import urlsplit

from finesub import api_http, api_keys
from ..web_search import QuerySearchResult, SearchResultItem

BATCH_SECONDS = 20.0
QUERY_SECONDS = 6.0


def unavailable_reason() -> str:
    try:
        import web_router
    except ImportError:
        return "未安装 WebRouter 或其依赖，请在源码环境安装 .[harness,webrouter]"
    if getattr(web_router, "__version__", None) != "0.19.0":
        return "中文定名核查需要 webrouter==0.19.0，请在源码环境安装 .[harness,webrouter]"
    return ""


def _usable_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return parts.scheme in ("https", "http") and bool(parts.hostname) and parts.username is None
    except (ValueError, TypeError):
        return False


@dataclass(frozen=True)
class WebRouterSearch:
    max_results: int
    execution_settings: Any

    def search_many(self, queries: Sequence[str]) -> list[QuerySearchResult]:
        # The name checker already deduplicated queries and assigned them to claims.
        deadline = time.monotonic() + BATCH_SECONDS
        return [self._search(query, deadline) for query in queries]

    def _search(self, query: str, deadline: float) -> QuerySearchResult:
        from web_router import WebRouter
        from web_router.constants import AUTO_KEYLESS

        def failed(reason: str) -> QuerySearchResult:
            return QuerySearchResult(query=query, provider="webrouter", error=reason)

        if not query.strip() or re.search(r"://|\bwww\.", query, re.IGNORECASE):
            return failed("WebRouter 只接受不含网址的查询词")
        if not api_keys.provider_enabled(api_keys.WEBROUTER_PROVIDER):
            return failed("WebRouter 已停用")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return failed("WebRouter 本批搜索已超时")

        # Re-read proxy and provider switches for each query, including changes during a batch.
        disabled = {name for name, flag in (("exa-mcp", api_keys.EXA_POOL), ("tavily", api_keys.TAVILY_POOL))
                    if not api_keys.provider_enabled(flag)}
        chain = [(name, opts) for name, opts in AUTO_KEYLESS if name not in disabled]
        try:
            with api_http.api_http_client(timeout=min(QUERY_SECONDS, remaining)) as client:
                # Nimble takes a client. Other providers build HTTPX clients from keyword options.
                options = api_http.client_kwargs()
                config = {name: options for name, _ in chain if name != "nimble"}
                config["nimble"] = {"http_client": client}
                config["auto"] = {"chain": chain}
                with WebRouter(use_environment=False, provider_config=config) as router:
                    timeout = min(QUERY_SECONDS, deadline - time.monotonic())
                    if timeout <= 0:
                        return failed("WebRouter 本批搜索已超时")
                    response = router.search(query, max_results=self.max_results, timeout=timeout, data_apis=False)
            items = tuple(
                SearchResultItem(title=hit.title, url=hit.url, snippet=hit.description or "")
                for hit in response.results[:self.max_results]
                if hit.title and hit.url and _usable_url(hit.url)
            )
        except Exception as exc:
            # Provider errors may contain the query, response body or proxy credentials.
            return failed(f"WebRouter 搜索失败（{type(exc).__name__}）")
        if not items:
            return failed("WebRouter 没有返回可用的搜索结果")
        return QuerySearchResult(query=query, provider=f"webrouter/{response.provider}", items=items)
