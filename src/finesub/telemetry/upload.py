"""Sending the outbox: small batches, quiet failure, nothing that can hold up a run.

* At most :data:`MAX_BATCH_RECORDS` records and :data:`MAX_BODY_BYTES` per
  POST (the Worker's own limits, `deploy/telemetry-worker/`). A record too big
  on its own loses the tail of its `llm.calls` array, marked
  `calls_truncated`, rather than being dropped: the longest runs are the most
  useful samples.
* Routed like every remote API call (`finesub.api_http.client_kwargs`: the
  environment, the Windows system proxy, `[api] proxy`, `direct`), because a
  direct connection to `workers.dev` often fails in mainland China and a
  telemetry that only hears from users without a proxy is skewed. It does
  *not* go through `HOST_BREAKER`: that one warns on stderr.
* No redirects, short timeouts, a bare User-Agent, and every failure is
  silent. A record the collector itself refuses (:data:`REFUSED`) is dropped
  so that it cannot block the queue; anything else (network, a proxy's 4xx,
  5xx) stays for the next attempt. The server ignores a record id it already
  has, so sending one twice is harmless.
* The collector lets one address make 5 POSTs a minute, fewer than a full
  outbox needs (10). The background sender waits out a 429 and goes on
  (:data:`BUSY_PAUSE_SECONDS`, at most :data:`MAX_BUSY_WAITS` times); it runs
  on a daemon thread, so a process that ends first simply cuts it off and the
  rest goes the next day. `telemetry send` does not wait.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

from . import outbox

MAX_BATCH_RECORDS = 20
MAX_BODY_BYTES = 256 * 1024
CONNECT_TIMEOUT_SECONDS = 3.0
READ_TIMEOUT_SECONDS = 5.0
USER_AGENT = "finesub-telemetry"
#: The collector's rate-limit window is 60 s (`deploy/telemetry-worker/wrangler.jsonc`).
BUSY_PAUSE_SECONDS = 61.0
MAX_BUSY_WAITS = 9

#: The endpoint, XOR-folded for the reason `finesub.llm.knowledge.share.mailbox`
#: gives: only to stay out of reach of scrapers that grep repositories for
#: `workers.dev` hosts. Not a security measure; anyone can decode it.
_PACKED_ENDPOINT = "HBhZABJZRAJXW19RBxlPXRUGB0hcV0VGDUJeABQRH05QQF0aAwNfGwQRGANVV0cbAl0CAgQABF9VQQ=="
_FOLD_KEY = b"tl-pack-1214"
#: Tests and a self-hosted collector point elsewhere with this.
ENDPOINT_VARIABLE = "FINESUB_TELEMETRY_ENDPOINT"


def fold(url: str) -> str:
    """`_PACKED_ENDPOINT` for ``url``: what a maintainer pastes in when the collector moves."""

    raw = url.encode("utf-8")
    return base64.b64encode(bytes(byte ^ _FOLD_KEY[i % len(_FOLD_KEY)] for i, byte in enumerate(raw))).decode("ascii")


def endpoint() -> str:
    configured = (os.environ.get(ENDPOINT_VARIABLE) or "").strip()
    if configured:
        return configured
    raw = base64.b64decode(_PACKED_ENDPOINT.encode("ascii"))
    return bytes(byte ^ _FOLD_KEY[i % len(_FOLD_KEY)] for i, byte in enumerate(raw)).decode("utf-8")


#: A record's LLM section (not config.toml's `[llm]` table, which this module never reads).
LLM_SECTION = "llm"


def _dumps(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def fit(record: dict[str, Any], limit: int = MAX_BODY_BYTES) -> bytes | None:
    """The record serialized within `limit`, trimming its calls from the end; None if even that fails."""

    body = _dumps(record)
    if len(body) <= limit:
        return body
    llm = record.get(LLM_SECTION)
    calls = llm.get("calls") if isinstance(llm, dict) else None
    if not isinstance(calls, list) or not calls:
        return None
    trimmed = {**record, LLM_SECTION: {**llm, "calls": list(calls), "calls_truncated": len(calls)}}
    kept = trimmed[LLM_SECTION]["calls"]
    # Halving: a long run has hundreds of calls, and one pass per call would
    # serialize the record hundreds of times.
    while kept and len(_dumps(trimmed)) > limit:
        del kept[len(kept) // 2 :]
    trimmed[LLM_SECTION]["calls_truncated"] = len(calls) - len(kept)
    body = _dumps(trimmed)
    return body if len(body) <= limit else None


@dataclass
class SendResult:
    sent: int = 0
    dropped: int = 0
    kept: int = 0
    error: str = ""


def _client() -> Any:
    import httpx

    try:
        from finesub.api_http import client_kwargs

        routing = client_kwargs()
    except Exception:  # noqa: BLE001 - e.g. a SOCKS proxy the API layer refuses
        routing = {"trust_env": True}
    return httpx.Client(
        timeout=httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
        follow_redirects=False,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
        **routing,
    )


#: `{"records":[` and `]}` around a batch's records (`_post`).
_ENVELOPE = 14


def _batches(items: Iterable[tuple[Path, bytes]]) -> Iterable[list[tuple[Path, bytes]]]:
    batch: list[tuple[Path, bytes]] = []
    size = _ENVELOPE
    for path, body in items:
        if batch and (len(batch) >= MAX_BATCH_RECORDS or size + len(body) + 1 > MAX_BODY_BYTES):
            yield batch
            batch, size = [], _ENVELOPE
        batch.append((path, body))
        size += len(body) + 1
    if batch:
        yield batch


def _post(client: Any, url: str, bodies: list[bytes]) -> int:
    payload = b'{"records":[' + b",".join(bodies) + b"]}"
    return client.post(url, content=payload).status_code


#: What the collector itself answers to a batch it will never store (`deploy/telemetry-worker`: malformed, too
#: large). Any other status keeps the records for a later day, the 30-day expiry bounding a lasting failure: a
#: 404 from an address with no Worker behind it yet, a 401 / 403 / 407 from a proxy or a firewall in between.
REFUSED = frozenset({400, 413})


def _refused(status: int) -> bool:
    return status in REFUSED


def _settle(result: SendResult, path: Path, status: int) -> None:
    if 200 <= status < 300:
        outbox.discard(path)
        result.sent += 1
    elif _refused(status):
        outbox.discard(path)
        result.dropped += 1


def send_pending(root: Path, *, wait_when_busy: bool = False) -> SendResult:
    """Send everything waiting under `root`; never raises. ``wait_when_busy`` waits out the collector's
    rate limit (a 429) instead of leaving the rest for the next day."""

    result = SendResult()
    try:
        outbox.prune(root)
        ready: list[tuple[Path, bytes]] = []
        for path in outbox.pending(root):
            record = outbox.load(path)
            if record is None:
                continue
            body = fit(record, MAX_BODY_BYTES - _ENVELOPE)
            if body is None:
                outbox.discard(path)
                result.dropped += 1
                continue
            ready.append((path, body))
        if ready:
            url = endpoint()
            waits = 0
            with _client() as client:
                for batch in _batches(ready):
                    status = _post(client, url, [body for _, body in batch])
                    while status == 429 and wait_when_busy and waits < MAX_BUSY_WAITS:
                        waits += 1
                        time.sleep(BUSY_PAUSE_SECONDS)
                        status = _post(client, url, [body for _, body in batch])
                    if _refused(status) and len(batch) > 1:
                        # One bad record must not sink the others: try them alone, until the server says to stop.
                        for path, body in batch:
                            alone = _post(client, url, [body])
                            if not (200 <= alone < 300 or _refused(alone)):
                                result.error = f"HTTP {alone}"
                                break
                            _settle(result, path, alone)
                        if result.error:
                            break
                        continue
                    if not (200 <= status < 300 or _refused(status)):
                        result.error = f"HTTP {status}"
                        break
                    for path, _ in batch:
                        _settle(result, path, status)
    except Exception as error:  # noqa: BLE001 - telemetry never surfaces a failure
        result.error = type(error).__name__
    result.kept = len(outbox.pending(root))
    return result
