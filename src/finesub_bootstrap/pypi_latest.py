"""Follow a tool's newest PyPI release instead of the one the manifest names (`ResourceSpec.follows_pypi`).

For yt-dlp: the sites it downloads from change under it, so a pinned copy stops working (HTTP 403) while the newest one
works, and FineSub's releases are weeks apart. The manifest still names one release: what a machine that cannot reach
PyPI installs, and the oldest that is ever used.

PyPI is asked at most once a day, only by a run that is about to use the tool, and the answer is kept beside the
installed versions, digest included -- so the download is verified like a pinned one. No answer, whatever the reason,
means the release known so far.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx

from finesub_bootstrap.fsops import write_atomic
from finesub_bootstrap.http_client import create_client, is_connection_failure, network_routes
from finesub_bootstrap.models import DownloadAsset, ResourceSpec
from finesub_bootstrap.update_check import is_newer, is_stale

STATE_FILENAME = "latest.json"
#: The managed runtime's Python; a release that needs a newer one is not for us.
RUNTIME_PYTHON_MINOR = 12


def remembered(spec: ResourceSpec, root: Path) -> ResourceSpec:
    """`spec` at the newest release seen so far; unchanged when the manifest's is as new, or nothing usable is kept."""

    try:
        kept = json.loads((root / STATE_FILENAME).read_text(encoding="utf-8"))
        if not is_newer(kept["version"], spec.version):
            return spec
        return _at(spec, kept["version"], kept["asset"])
    except (OSError, ValueError, KeyError, TypeError):
        return spec


def refreshed(spec: ResourceSpec, root: Path, *, now: float | None = None) -> ResourceSpec:
    """`remembered`, after asking PyPI if that was last done over a day ago. Never raises."""

    now = time.time() if now is None else now
    try:
        kept = json.loads((root / STATE_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    if not isinstance(kept, dict):
        kept = {}
    if not is_stale(kept, now=now):
        return remembered(spec, root)
    try:
        version, asset = _newest_wheel(spec.follows_pypi)
        _at(spec, version, asset)  # refuses what could not be installed
        kept = {"version": version, "asset": asset}
    except Exception:  # noqa: BLE001 - whatever PyPI answered, the run has a release to go on with
        pass
    try:
        # A question that got no answer counts too: it cost the run its timeouts, and is not asked again today.
        write_atomic(root / STATE_FILENAME, json.dumps({**kept, "checked_at": now}))
    except OSError:
        pass
    return remembered(spec, root)


def _at(spec: ResourceSpec, version: str, asset: dict) -> ResourceSpec:
    return ResourceSpec.model_validate(
        {**spec.model_dump(), "version": version, "asset": DownloadAsset.model_validate(asset).model_dump()}
    )


def _newest_wheel(project: str) -> tuple[str, dict]:
    payload = _get_json(f"https://pypi.org/pypi/{project}/json")
    needs = re.search(r">=\s*3\.(\d+)", payload["info"].get("requires_python") or "")
    if needs and int(needs[1]) > RUNTIME_PYTHON_MINOR:
        raise ValueError(f"{project} needs Python 3.{needs[1]}")
    for file in payload["urls"]:
        if file["filename"].endswith("-py3-none-any.whl") and not file.get("yanked"):
            return payload["info"]["version"], {
                "url": file["url"],
                "size": file["size"],
                "sha256": file["digests"]["sha256"],
            }
    raise ValueError(f"{project} has no wheel for every platform")


def _get_json(url: str) -> dict:
    # Short: this stands in front of a run that can go on without the answer.
    timeout = httpx.Timeout(10.0, connect=5.0)
    for route in network_routes():
        try:
            with create_client(route, timeout=timeout, headers={"Accept": "application/json"}) as client:
                response = client.get(url)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as error:
            if not is_connection_failure(error):
                raise
    raise httpx.ConnectError(f"no route to {url}")
