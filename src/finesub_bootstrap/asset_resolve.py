"""Turn a `ResolvableAsset` into a pinned `DownloadAsset` by asking the host.

Why this exists at all is written down on `ResolvableAsset`; the short version is
that some upstreams replace the bytes behind a stable name on every build, and the
name itself when their release line moves, so the only way to both follow them and
still verify what arrived is to ask the host which file is current and what it
should hash to.

Two properties this deliberately keeps:

* The answer comes from the release API over its own TLS connection, not from the
  file transfer. A proxy that rewrote the download would have to rewrite the API
  response too, and the runtime resources do not go through the CN file mirror in
  the first place (only `model_fetch` does).
* Resolution happens once, above the downloader, producing an ordinary pinned
  asset. Everything downstream -- resume bounds, progress totals, the size and
  digest checks -- keeps working on a pinned asset and needs no notion of a
  moving one.

The trade this makes, and why only ffmpeg gets it, is
`docs/download-routes.md`, "会动的上游：ffmpeg 与 `digest_from`".
"""

from __future__ import annotations

import re
from urllib.parse import quote

import httpx

from finesub_bootstrap.http_client import (
    CONNECT_TIMEOUT_SEC,
    connection_error,
    create_client,
    is_connection_failure,
    network_routes,
)
from finesub_bootstrap.models import DownloadAsset, ResolvableAsset

_API_HOST = "https://api.github.com"
_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "finesub-bootstrap",
}


class AssetResolutionError(RuntimeError):
    """The host could not tell us what the current bytes should hash to."""


def resolve_asset(asset: DownloadAsset | ResolvableAsset) -> DownloadAsset:
    """Return `asset` pinned: unchanged if it already is, resolved if it is not."""

    if isinstance(asset, DownloadAsset):
        return asset

    owner, repo, tag = asset.release_parts()
    entry = _pick_asset(owner, repo, tag, asset.name_pattern)
    name = entry["name"]

    size = entry.get("size")
    if not isinstance(size, int) or size <= 0:
        raise AssetResolutionError(f"GitHub 返回的 {name} 大小无效：{size!r}")

    # Built here rather than taken from the API's `browser_download_url`, so the
    # host the bytes come from is the one the manifest names, whatever the API
    # answered.
    return DownloadAsset(
        url=(
            f"https://github.com/{owner}/{repo}/releases/download/"
            f"{quote(tag, safe='')}/{quote(name, safe='')}"
        ),
        size=size,
        sha256=_digest_of(entry),
    )


_SHA256_PREFIX = "sha256:"


def _digest_of(entry: dict) -> str:
    """The entry's sha256 in hex, or "" if the host recorded none."""

    digest = str(entry.get("digest") or "")
    if not digest.startswith(_SHA256_PREFIX) or len(digest) != len(_SHA256_PREFIX) + 64:
        return ""
    return digest[len(_SHA256_PREFIX):]


def _version_key(name: str) -> tuple[int, ...]:
    """Every number in `name`, in order: `n9.10` sorts above `n9.9`."""

    return tuple(int(number) for number in re.findall(r"\d+", name))


def _pick_asset(owner: str, repo: str, tag: str, name_pattern: str) -> dict:
    """The newest complete asset whose name matches; it always has a digest."""

    # `/releases/tags/<tag>` and not `/releases/latest`: a tag literally named
    # "latest" -- which is what BtbN publishes -- is an ordinary tag, and the
    # `latest` endpoint means "newest release", which is not the same thing.
    endpoint = (
        f"{_API_HOST}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
        f"/releases/tags/{quote(tag, safe='')}"
    )
    payload = _get_json(endpoint)
    pattern = re.compile(name_pattern)
    matching = [
        entry
        for entry in payload.get("assets") or []
        if isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and pattern.fullmatch(entry["name"])
    ]
    if not matching:
        raise AssetResolutionError(
            f"{owner}/{repo} 的 tag {tag} 下没有名字匹配 {name_pattern} 的资产"
        )
    # Normally one: BtbN keeps a single minor per major under `latest`. A new
    # minor is listed while it is still uploading (`state` "open", no digest
    # yet), so only finished ones with a digest compete, and the older finished
    # one is taken over a newer one that is not ready.
    complete = [
        entry
        for entry in matching
        if entry.get("state") == "uploaded" and _digest_of(entry)
    ]
    if not complete:
        # GitHub only started recording asset digests recently, so an old asset
        # can answer without one. There is nothing safe to fall back to: naming
        # the gap beats installing an unverified executable.
        newest = max(matching, key=lambda entry: _version_key(entry["name"]))
        raise AssetResolutionError(
            f"GitHub 未提供 {newest['name']} 的 sha256 摘要（或它还没上传完），"
            f"无法校验下载内容；请稍后重试，仍不行请报告问题（tag {tag}）"
        )
    return max(complete, key=lambda entry: _version_key(entry["name"]))


def _get_json(endpoint: str) -> dict:
    timeout = httpx.Timeout(connect=CONNECT_TIMEOUT_SEC, read=30.0, write=30.0, pool=20.0)
    attempts: list[tuple[str, BaseException]] = []
    for route in network_routes():
        try:
            with create_client(route, timeout=timeout, headers=_HEADERS) as client:
                response = client.get(endpoint)
                _raise_for_rate_limit(response)
                response.raise_for_status()
                payload = response.json()
        except Exception as error:
            if not is_connection_failure(error):
                raise
            attempts.append((route.label, error))
            continue
        if not isinstance(payload, dict):
            raise AssetResolutionError(f"{endpoint} 返回了意外的内容")
        return payload
    raise connection_error(attempts)


def _raise_for_rate_limit(response: httpx.Response) -> None:
    # Unauthenticated API calls are 60/hour per IP. One install spends one, so
    # this is only reachable behind shared egress -- but there it is a plain
    # "come back later", and it must not read as a broken download.
    if response.status_code not in {403, 429}:
        return
    if response.headers.get("x-ratelimit-remaining") != "0":
        return
    raise AssetResolutionError(
        "GitHub API 速率限制已用尽（未认证为每小时 60 次，按 IP 计），"
        "请稍后重试；此调用用于确定要下载的文件及其 sha256 摘要"
    )
