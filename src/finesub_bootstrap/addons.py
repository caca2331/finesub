"""Optional package sets installed beside the managed runtime, on demand.

An add-on is an extra of `pyproject.toml` that the runtime lock leaves out because few users need it and it is big
(`kb-phonetic`: the reading library for the game glossary's sound matching on Japanese sources, ~330 MB installed).
It is installed with the runtime's own install path (`RuntimeEnvironment.install_into`: regional lock first, official
fallback, the live proxy route, the shared uv cache) into ``<runtime dir>/addons/<id>``, which the shell puts on the
worker's PYTHONPATH -- the way yt-dlp is reached. So the runtime stays exactly its lock: its health check never sees
an add-on's packages, and neither a repair nor a rebuild takes them away.

The add-on's lock (``pylock.win-py312.<id>.toml``, cut by `scripts/make_addon_lock.py`) lists only packages the
runtime lock lacks, because PYTHONPATH sits ahead of site-packages. A marker in the add-on directory records which
lock it was installed from; a different lock (FineSub upgraded) makes it `outdated`, files its RECORDs list going
missing (or the marker itself) make it `damaged`, and only a `ready` one is put on the path.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

from finesub_bootstrap import runtime_health
from finesub_bootstrap.environment import LogCallback, RuntimeEnvironment, lock_content_digest
from finesub_bootstrap.fsops import remove_tree, replace_path, write_atomic
from finesub_bootstrap.paths import AppPaths


@dataclass(frozen=True, slots=True)
class Addon:
    id: str
    lock: Path
    #: What the user is told before it downloads: the wheels, then what they unpack to.
    download_size: str
    installed_size: str
    #: Why someone would want it, one clause, for the announcement and the failure warning.
    purpose: str


KB_PHONETIC = Addon(
    id="kb-phonetic",
    lock=Path(__file__).with_name("pylock.win-py312.kb-phonetic.toml"),
    download_size="约 105 MB",
    installed_size="约 330 MB",
    purpose="日语素材的游戏专名读音匹配",
)

ADDONS = (KB_PHONETIC,)

MARKER = "finesub-addon.json"


def root(paths: AppPaths, addon: Addon) -> Path:
    return paths.runtime / "addons" / addon.id


def _marker(addon: Addon) -> dict[str, str]:
    # The content digest, as the runtime's marker records its lock: comments and line endings are no reason to reinstall.
    return {"addon": addon.id, "lockHash": lock_content_digest(addon.lock)}


def state(paths: AppPaths, addon: Addon) -> str:
    """`absent`, `outdated`, `damaged` or `ready`."""

    directory = root(paths, addon)
    if not os.path.lexists(directory):
        return "absent"
    try:
        recorded = json.loads((directory / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "damaged"  # installed once (the directory is only ever swapped in whole), its marker lost since
    try:
        if recorded != _marker(addon):
            return "outdated"
    except OSError:  # the release ships no lock for it: nothing to hold it to
        return "outdated"
    report = runtime_health.check_runtime(directory, addon.lock)
    if report is None or report.mismatched:
        return "damaged"
    return "ready"


def install(runtime: RuntimeEnvironment, addon: Addon, *, log: LogCallback | None = None, force: bool = False) -> bool:
    """Install (or reinstall) ``addon`` into staging, hold it to its lock, then swap it in. False when another process
    made it `ready` while this one waited for the install lock (unless ``force``).

    Raises what the install raises (`subprocess.CalledProcessError` from uv, `OSError`, `FileNotFoundError` for a
    missing uv or runtime Python) and `RuntimeError` for a tree that does not match its lock even after the runtime's
    one mend (`RuntimeEnvironment.install_into`); the old directory is then untouched. The swap moves the old
    directory aside first, which on Windows fails whole while a worker has its extension modules loaded.
    """

    directory = root(runtime.paths, addon)
    staging = directory.with_name(f"{addon.id}.staging")
    previous = directory.with_name(f"{addon.id}.previous")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with runtime.holding_install_lock(log=log):
        if not force and state(runtime.paths, addon) == "ready":
            return False
        for leftover in (staging, previous):
            if os.path.lexists(leftover):
                remove_tree(leftover)
        try:
            runtime.install_into(staging, addon.lock, log=log)
            write_atomic(staging / MARKER, json.dumps(_marker(addon), sort_keys=True))
            had_one = os.path.lexists(directory)
            if had_one:
                replace_path(directory, previous)
            try:
                replace_path(staging, directory)
            except BaseException:  # an interrupt while the swap-in waits out a handle too
                if had_one and not os.path.lexists(directory):
                    try:
                        replace_path(previous, directory)
                    except OSError:
                        pass  # left as `<id>.previous`; the next install clears it
                raise
        except BaseException:
            if os.path.lexists(staging):
                remove_tree(staging)
            raise
        if had_one:
            try:
                remove_tree(previous)
            except OSError:
                pass  # the next install clears it
    return True
