"""Optional keyless searches for the local name check. No page extraction.

WebRouter runs as its own command (`uvx`), in a separate process: FineSub never imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence
from urllib.parse import urlsplit

from finesub import api_http, api_keys
from finesub_bootstrap.processes import no_window
from ..web_search import QuerySearchResult, SearchResultItem

PACKAGE = "webrouter==0.19.0"
BATCH_SECONDS = 20.0
QUERY_SECONDS = 6.0
#: Room for the process to start and stop around the command's own `--timeout`.
PROCESS_SLACK_SECONDS = 2.0
#: The first run downloads the pinned package; no search is sent while preparing it.
SETUP_SECONDS = 120.0

#: Everything uv needs to start, find its cache and Python, and reach the package index. No provider keys.
_BASE_ENV = (
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL",
    "SYSTEMROOT", "LOCALAPPDATA", "APPDATA", "USERPROFILE",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
    "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX",
    "UV_DEFAULT_INDEX", "UV_NATIVE_TLS",
)
_PROXY_ENV = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
              "NO_PROXY", "no_proxy")

# Reasons and errors reach the task report, so none quotes the command's output: it may echo the query.
NO_UV = "WebRouter 需要 uv（uvx），安装方法见 https://docs.astral.sh/uv/"
SETUP_FAILED = f"无法准备 WebRouter，请确认 uv 能下载 {PACKAGE}"
SKIPPED_SERVICES = "已停用 exa 或 tavily，而 WebRouter 的免 Key 顺序包含这两家，所以不使用 WebRouter"

_prepared = False


def _uvx() -> str | None:
    return shutil.which("uvx")


def _command(uvx: str, *args: str) -> list[str]:
    return [uvx, "--python", ">=3.11", "--from", PACKAGE, "webrouter", *args]


def _environment() -> dict[str, str]:
    """The allowed variables, with `[api] proxy` applied the way `api_http.client_kwargs` reads it."""

    env = {name: os.environ[name] for name in _BASE_ENV if name in os.environ}
    options = api_http.client_kwargs()
    if options.get("trust_env"):
        env.update({name: os.environ[name] for name in _PROXY_ENV if name in os.environ})
    elif options.get("proxy"):
        env.update(HTTPS_PROXY=options["proxy"], HTTP_PROXY=options["proxy"])
    else:
        env["NO_PROXY"] = "*"
    return env


def _run(args: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    # In the temp folder, so no project .env sits next to the process.
    return subprocess.run(args, cwd=tempfile.gettempdir(), env=_environment(), stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=timeout, check=False, creationflags=no_window())


def _skipped_services() -> bool:
    # The command cannot leave services out of its keyless order, so a disabled one keeps WebRouter off.
    return not (api_keys.provider_enabled(api_keys.EXA_POOL) and api_keys.provider_enabled(api_keys.TAVILY_POOL))


def unavailable_reason() -> str:
    """Why the WebRouter route cannot be used, or "". The first call downloads the pinned package once."""

    global _prepared
    if _skipped_services():
        return SKIPPED_SERVICES
    uvx = _uvx()
    if uvx is None:
        return NO_UV
    if _prepared:
        return ""
    try:
        done = _run(_command(uvx, "--version"), SETUP_SECONDS)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return SETUP_FAILED
    if done.returncode != 0 or PACKAGE.split("==")[1] not in done.stdout.decode("utf-8", "replace"):
        return SETUP_FAILED
    _prepared = True
    return ""


def _usable_url(url: Any) -> bool:
    try:
        parts = urlsplit(url)
        return parts.scheme in ("https", "http") and bool(parts.hostname) and parts.username is None
    except (ValueError, TypeError, AttributeError):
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
        def failed(reason: str) -> QuerySearchResult:
            return QuerySearchResult(query=query, provider="webrouter", error=reason)

        if not query.strip() or re.search(r"://|\bwww\.", query, re.IGNORECASE):
            return failed("WebRouter 只接受不含网址的查询词")
        # Re-read the switches for each query, including changes during a batch.
        if not api_keys.provider_enabled(api_keys.WEBROUTER_PROVIDER):
            return failed("WebRouter 已停用")
        if _skipped_services():
            return failed(SKIPPED_SERVICES)
        timeout = min(QUERY_SECONDS, deadline - time.monotonic())
        if timeout <= 0:
            return failed("WebRouter 本批搜索已超时")
        uvx = _uvx()
        if uvx is None:
            return failed(NO_UV)
        args = _command(uvx, "search", "-n", str(self.max_results), "--no-data-apis",
                        "--timeout", f"{timeout:g}", "--", query)
        try:
            done = _run(args, timeout + PROCESS_SLACK_SECONDS)
        except subprocess.TimeoutExpired:
            return failed("WebRouter 搜索超时")
        except (OSError, ValueError) as exc:
            # ValueError: an unusable `[api] proxy`; its message is already shown where the setting is read.
            return failed(f"WebRouter 搜索失败（{type(exc).__name__}）")
        if done.returncode != 0:
            return failed(f"WebRouter 搜索失败（退出码 {done.returncode}）")
        try:
            data = json.loads(done.stdout.decode("utf-8"))
            hits, provider = data["results"], str(data.get("provider") or "auto")
            if not isinstance(hits, list):
                raise TypeError
        except (ValueError, KeyError, TypeError, AttributeError):
            return failed("WebRouter 返回的内容无法解析")
        items = tuple(
            SearchResultItem(title=hit["title"], url=hit["url"],
                             snippet=hit.get("description") if isinstance(hit.get("description"), str) else "")
            for hit in hits
            if isinstance(hit, dict) and isinstance(hit.get("title"), str) and hit["title"]
            and _usable_url(hit.get("url"))
        )[:self.max_results]
        if not items:
            return failed("WebRouter 没有返回可用的搜索结果")
        return QuerySearchResult(query=query, provider=f"webrouter/{provider}", items=items)
