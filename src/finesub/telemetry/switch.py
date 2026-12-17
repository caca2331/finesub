"""Is telemetry on, and which setting said so; the per-install state file.

Precedence, highest first (owner 2026-12-13: on by default, the user can turn
it off): ``FINESUB_NO_TELEMETRY`` / ``DO_NOT_TRACK`` in the environment, then
``[telemetry] enabled`` in ``config.toml``, then the choice ``finesub telemetry
on|off`` stored in the state file, then on. CI and pytest silence it whatever
the settings say: those runs are not anybody's usage.

The state file is a convenience, not a gate: unreadable means "start over"
(a new install id, the notice once more), and a corrupt one never turns the
switch on against a setting that says off, because the environment and the
config are read first.

Standard library plus `finesub.paths` / `finesub.settings` only: the installed
shell runs `finesub telemetry` on its own interpreter, which may be 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import uuid

_HEX32 = re.compile(r"[0-9a-f]{32}")

#: Environment variables that switch telemetry off. `DO_NOT_TRACK` is the
#: cross-tool convention (consoledonottrack.com).
OFF_VARIABLES = ("FINESUB_NO_TELEMETRY", "DO_NOT_TRACK")
_FALSE_WORDS = {"", "0", "false", "no", "off"}

STATE_NAME = "state.json"


def telemetry_dir() -> Path:
    from finesub.paths import resolve_telemetry_dir

    return resolve_telemetry_dir()


def _flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() not in _FALSE_WORDS


def silenced_by() -> str:
    """Why this process must neither write nor send, whatever the settings say; "" when it may."""

    if _flag("CI"):
        return "CI"
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "pytest"
    return ""


@dataclass(frozen=True)
class Decision:
    enabled: bool
    #: What decided it, for `telemetry status`: an environment variable's name,
    #: "config.toml", "telemetry on|off", or "default".
    source: str
    #: Set when CI or a test run overrides an otherwise-on switch.
    silenced: str = ""

    @property
    def active(self) -> bool:
        return self.enabled and not self.silenced


def _configured() -> tuple[bool | None, str]:
    """`[telemetry] enabled`, or None when the file does not say; plus a problem, if reading failed.

    A broken `config.toml` stops a real run elsewhere anyway (`finesub.config`
    raises); here it only means the file has no say, and `status` shows why.
    """

    try:
        from finesub import settings

        return settings.TELEMETRY_ENABLED.configured(), ""
    except Exception as error:  # noqa: BLE001 - a status line must not crash on its subject
        return None, f"config.toml unreadable: {type(error).__name__}"


def decide(state: "State | None" = None) -> Decision:
    silenced = silenced_by()
    for name in OFF_VARIABLES:
        if _flag(name):
            return Decision(False, name, silenced)
    configured, _ = _configured()
    if configured is not None:
        return Decision(bool(configured), "config.toml", silenced)
    state = state if state is not None else State.load()
    if state.choice in ("on", "off"):
        return Decision(state.choice == "on", f"telemetry {state.choice}", silenced)
    return Decision(True, "default", silenced)


def config_problem() -> str:
    return _configured()[1]


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class State:
    install_id: str = ""
    #: "on", "off" or "" (never chosen).
    choice: str = ""
    notice_shown: bool = False
    #: ISO time of the last background send attempt; at most one a day.
    last_send: str = ""
    path: Path | None = None

    @classmethod
    def load(cls, directory: Path | None = None) -> "State":
        directory = directory if directory is not None else telemetry_dir()
        path = directory / STATE_NAME
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(path=path)
        if not isinstance(raw, dict):
            return cls(path=path)
        return cls(
            install_id=str(raw.get("install_id") or ""),
            choice=str(raw.get("choice") or "") if raw.get("choice") in ("on", "off") else "",
            notice_shown=raw.get("notice_shown") is True,
            last_send=str(raw.get("last_send") or ""),
            path=path,
        )

    def ensure_install_id(self) -> str:
        """The install id, made anew when missing or not the 32-hex form the collector accepts
        (a hand-edited state file would otherwise have every record refused, silently)."""

        if not _HEX32.fullmatch(self.install_id or ""):
            self.install_id = uuid.uuid4().hex
        return self.install_id

    def last_send_time(self) -> datetime | None:
        try:
            value = datetime.fromisoformat(self.last_send)
        except ValueError:
            return None
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    def save(self) -> bool:
        """Write atomically. Whether it was written: a run ignores a failure (the next run starts over), the
        `off` and `reset-id` commands must not."""

        if self.path is None:
            return False
        body: dict[str, Any] = {
            "install_id": self.install_id,
            "choice": self.choice,
            "notice_shown": self.notice_shown,
            "last_send": self.last_send,
        }
        return write_json_atomic(self.path, body)


def write_json_atomic(path: Path, body: Any) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(body, stream, ensure_ascii=False, separators=(",", ":"))
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except OSError:
        return False
    return True
