"""A delivered subtitle file that is about to be replaced keeps what it held as a dated copy beside it.

Two things rewrite a subtitle a task already delivered: a resumed run finishing a pass 3 that stopped
(the final SRT held pass 2's subtitles) and the speaker judge run again on a finished task (the final
ASS's colours). Either may meet a file the user edited by hand, so the old content is kept as
`<stem>.<YYYYMMDD-HHMMSS><suffix>` -- unless it is identical to the new one or to a version the
pipeline itself wrote (owner 2026-12-18). The copies are the user's, never cleaned up by the task.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterable


def read_bytes(path: Path) -> bytes | None:
    """`path`'s bytes, None when it does not exist."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def copy_path(path: Path) -> Path:
    """A free name beside `path` for its dated copy: `<stem>.<YYYYMMDD-HHMMSS><suffix>`, `-2`, `-3`… on a clash."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
    n = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}.{stamp}-{n}{path.suffix}")
        n += 1
    return candidate


def _told(path: Path, copy: Path, what: str = "was replaced") -> Path:
    print(f"Warning: {path.name} {what}; what it held before is kept as {copy.name}",  # product output
          file=sys.stderr)
    return copy


def keep_replaced(path: Path, previous: bytes | None, *, ours: Iterable[bytes | None] = ()) -> Path | None:
    """After `path` was written anew: `previous` (its bytes before, None when it did not exist) written to a dated
    copy when it differs from what `path` holds now and from each of `ours` (versions the pipeline wrote, which
    no one needs back). The copy's path, None when none was needed."""
    if previous is None or previous == read_bytes(path) or previous in set(ours):
        return None
    copy = copy_path(path)
    copy.write_bytes(previous)
    return _told(path, copy)


def set_aside(path: Path) -> Path | None:
    """Move `path` to its dated copy, so that whatever renders it next writes it from scratch; None when it does
    not exist."""
    if not path.exists():
        return None
    return _told(path, path.replace(copy_path(path)), "no longer matches its subtitles' speakers and is set aside")
