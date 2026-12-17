"""Usage telemetry: on by default, de-identified, and never in a run's way.

What is collected, what is not, and how to switch it off is the user manual's
`docs/manual/guide/telemetry.md`; the design and the owner's decisions are the
maintainer's plan. In short: numbers, names and categories -- models,
channels, switches, timings, token usage per call, error classes and warning
codes -- and never subtitles, prompts, answers, file names, paths, URLs, keys
or proxy addresses.

How a front end uses it::

    run = telemetry.begin("transcribe")       # sends earlier records in the background
    ...                                        # the work
    run.add_source(...)                        # one record per source, into the outbox
    run.finish()                               # waits a moment for the sender, never longer

Everything here swallows its own failures: a run never fails, slows down or
prints an error because of telemetry. The first record ever written prints a
notice on stderr; it is sent on a later run, so the user can read the notice
(and `finesub telemetry show`) before anything leaves the machine.

Layout: `switch` (on/off and the state file), `outbox` (one file per record),
`upload` (batched POST), `machine` (install facts), `collect` / `deid` (reading
a finished task's records into the schema), `__main__` (the command).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping
import uuid

from . import outbox, switch

SCHEMA_VERSION = 1
#: One background send a day per install, like the version notice.
SEND_INTERVAL = timedelta(hours=24)
#: How long `finish` waits for a send still in flight before the process exits.
FINISH_JOIN_SECONDS = 0.2
MANUAL_URL = "https://github.com/caca2331/finesub/blob/main/docs/manual/guide/telemetry.md"

NOTICE = (
    "FineSub 会收集匿名的用量数据（模型、开关、耗时、token 用量、错误类别等，不含字幕、文件名、路径、网址与 key），"
    "用来改进项目；数据在下次运行时才发送。\n"
    "  看会发什么：finesub telemetry show（源码运行用 python -m finesub.telemetry show）\n"
    "  关掉：finesub telemetry off，或设环境变量 FINESUB_NO_TELEMETRY=1\n"
    f"  说明：{MANUAL_URL}"
)


def _prune_empty(value: Any) -> Any:
    """Drop None, "", empty containers -- records carry no empty values."""

    if isinstance(value, Mapping):
        cleaned = {key: _prune_empty(item) for key, item in value.items()}
        return {key: item for key, item in cleaned.items() if item not in (None, "", {}, [])}
    if isinstance(value, list):
        return [_prune_empty(item) for item in value]
    return value


def network_facts() -> dict[str, Any]:
    """Whether API calls go through a proxy (scheme and where it was set, never its address)."""

    from .deid import proxy_scheme

    facts: dict[str, Any] = {}
    try:
        # The setting itself, not `api_http.configured_proxy`: that one raises on a SOCKS proxy (which is still a
        # proxy here) the same way a broken config.toml raises (which says nothing about one).
        from finesub import settings

        value = settings.PROXY.resolve()
        if value is None:
            value = settings.LEGACY_LLM_PROXY.resolve()
        configured = str(value).strip() or None if value is not None else None
    except Exception:  # noqa: BLE001
        configured = None
    if configured is not None:
        if configured.lower() == "direct":
            facts["proxy"] = {"used": False, "source": "direct"}
        else:
            facts["proxy"] = {"used": True, "source": "config", "scheme": proxy_scheme(configured)}
    else:
        environment = next(
            (os.environ[name] for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy")
             if os.environ.get(name)),
            "",
        )
        if environment:
            facts["proxy"] = {"used": True, "source": "env", "scheme": proxy_scheme(environment)}
        else:
            try:
                import urllib.request

                system = urllib.request.getproxies()
            except Exception:  # noqa: BLE001
                system = {}
            shown = system.get("https") or system.get("all") or system.get("http") or ""
            facts["proxy"] = (
                {"used": True, "source": "system", "scheme": proxy_scheme(shown)} if shown else {"used": False}
            )
    if os.environ.get("HF_ENDPOINT"):
        facts["hf_mirror"] = True
    try:
        from finesub_bootstrap import download_routes
        from finesub_bootstrap.paths import default_data_root

        data_root = default_data_root()
        cached = download_routes.cached_region(data_root)
        region = download_routes.forced_region() or (cached.region if cached is not None else "")
        if region:
            facts["download_region"] = region
        degraded = [
            resource for resource in download_routes.OVERRIDES
            if download_routes.is_degraded(data_root, resource)
        ]
        if degraded:
            facts["download_degraded"] = degraded
    except Exception:  # noqa: BLE001
        pass
    return facts


@dataclass
class Run:
    """One invocation of an entry point. Inert (every method a no-op) when telemetry is off."""

    entry: str
    active: bool = False
    started: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_monotonic: float = field(default_factory=time.monotonic)
    root: Path | None = None
    batch_id: str = ""
    _sender: threading.Thread | None = None
    _written: int = 0
    #: `install` and `network`, the same for every source of this run: computed once.
    _machine: dict[str, Any] | None = None

    def report(self, build: Callable[[], Mapping[str, Any]], *, batch_size: int = 1) -> None:
        """`add_source(build())`, where building the sections may fail too: an entry point's
        report never raises into it and costs nothing when telemetry is off."""

        if not self.active:
            return
        try:
            sections = build()
        except Exception:  # noqa: BLE001 - telemetry never breaks a run
            return
        self.add_source(sections, batch_size=batch_size)

    def add_source(self, sections: Mapping[str, Any], *, batch_size: int = 1) -> None:
        """Write one source's record to the outbox (sections from `record`)."""

        if not self.active or self.root is None:
            return
        try:
            state = switch.State.load(self.root)
            if not switch.decide(state).active:  # turned off while this run was going
                self.active = False
                return
            install_id = state.ensure_install_id()
            if self._machine is None:
                from .machine import install_facts

                self._machine = {"install": install_facts(), "network": network_facts()}
            record: dict[str, Any] = {
                "schema": SCHEMA_VERSION,
                "record_id": uuid.uuid4().hex,
                "install_id": install_id,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "entry": self.entry,
                **self._machine,
                **dict(sections),
            }
            if batch_size > 1:
                if not self.batch_id:
                    self.batch_id = uuid.uuid4().hex
                record["batch"] = {"id": self.batch_id, "size": batch_size}
            record = _prune_empty(record)
            if outbox.put(self.root, record) is None:
                return
            outbox.prune(self.root)  # a long batch between daily sends stays within the cap
            self._written += 1
            if not state.notice_shown:
                print(NOTICE, file=sys.stderr)  # product output: the one-time notice is owed to the user, whatever the reporter
                state.notice_shown = True
            state.save()
        except Exception:  # noqa: BLE001 - telemetry never breaks a run
            return

    def finish(self) -> None:
        if self._sender is not None:
            self._sender.join(FINISH_JOIN_SECONDS)


def begin(entry: str) -> Run:
    """Start telemetry for one entry-point run; sends earlier records on a daemon thread."""

    try:
        root = switch.telemetry_dir()
        state = switch.State.load(root)
        decision = switch.decide(state)
        run = Run(entry=entry, active=decision.active, root=root)
        if run.active:
            run._sender = _start_send(root, state)
        return run
    except Exception:  # noqa: BLE001
        return Run(entry=entry)


def _start_send(root: Path, state: switch.State) -> threading.Thread | None:
    """At most once a day, and only when something is waiting; the first run never sends."""

    last = state.last_send_time()
    now = datetime.now(timezone.utc)
    if last is not None and now - last < SEND_INTERVAL:
        return None
    if not outbox.pending(root):
        return None
    state.last_send = now.isoformat(timespec="seconds")
    state.save()

    def _send() -> None:
        try:
            from .upload import send_pending

            send_pending(root, wait_when_busy=True)
        except Exception:  # noqa: BLE001
            pass

    thread = threading.Thread(target=_send, name="finesub-telemetry", daemon=True)
    thread.start()
    return thread
