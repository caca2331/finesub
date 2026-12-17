"""Records waiting to be sent: one file per record, so processes never overwrite each other.

A file is written whole (temporary name, then rename) and removed only once
the server has taken it, so a crash leaves either nothing or a complete
record. The name starts with the UTC time it was written, which is what the
age limit and the order of sending read.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

from .switch import write_json_atomic

MAX_RECORDS = 200
MAX_AGE = timedelta(days=30)
_STAMP = "%Y%m%dT%H%M%SZ"


def outbox_dir(root: Path) -> Path:
    return root / "outbox"


def put(root: Path, record: dict[str, Any], *, now: datetime | None = None) -> Path | None:
    now = now or datetime.now(timezone.utc)
    path = outbox_dir(root) / f"{now.strftime(_STAMP)}-{record['record_id']}.json"
    return path if write_json_atomic(path, record) else None


def _written_at(path: Path) -> datetime | None:
    try:
        return datetime.strptime(path.name.split("-", 1)[0], _STAMP).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def pending(root: Path) -> list[Path]:
    """Waiting records, oldest first."""

    directory = outbox_dir(root)
    try:
        files = [path for path in directory.iterdir() if path.suffix == ".json" and not path.name.startswith(".")]
    except OSError:
        return []
    return sorted(files, key=lambda path: path.name)


def prune(root: Path, *, now: datetime | None = None) -> int:
    """Drop what is too old or past the count limit (the oldest go first); returns how many."""

    now = now or datetime.now(timezone.utc)
    files = pending(root)
    doomed = [path for path in files if (_written_at(path) or now) < now - MAX_AGE]
    kept = [path for path in files if path not in doomed]
    if len(kept) > MAX_RECORDS:
        doomed += kept[: len(kept) - MAX_RECORDS]
    removed = 0
    for path in doomed:
        if discard(path):
            removed += 1
    return removed


def load(path: Path) -> dict[str, Any] | None:
    """The record, or None for one that cannot be read (which is then removed)."""

    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        discard(path)
        return None
    if not isinstance(record, dict) or not record.get("record_id"):
        discard(path)
        return None
    return record


def discard(path: Path) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return True


def clear(root: Path) -> int:
    return sum(1 for path in pending(root) if discard(path))
