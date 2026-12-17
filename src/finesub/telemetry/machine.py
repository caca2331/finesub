"""Facts about this install and machine, as tiers and names: nothing that identifies a person.

Never loads anything heavy: the GPU is described only when the run already
imported torch (the pipeline did; the telemetry CLI did not), and then through
`finesub.speech.runtime.device`, the one module allowed to ask torch about the
card. Every probe is guarded; a fact that cannot be read is left out.
"""

from __future__ import annotations

import importlib.util
import locale
import os
import platform
import shutil
import sys
from typing import Any, Callable

from finesub_bootstrap.paths import SHELL_VERSION_ENV

from .deid import CPU_CORE_EDGES, RAM_GB_EDGES, VRAM_GB_EDGES, size_tier

#: Agent CLIs the LLM layer can drive (`docs/llm_local_agent.md`); only whether each is on PATH.
AGENT_CLIS = ("agy", "codex", "claude", "codebuddy", "opencode", "gemini", "dsh")
#: The `kb-phonetic` extra (`llm.kb_phonetic_hints._missing_reader`); found, not imported.
KB_PHONETIC_MODULES = ("pyopenjtalk", "pykakasi", "rapidfuzz")



def _guarded(probe: Callable[[], Any]) -> Any:
    try:
        return probe()
    except Exception:  # noqa: BLE001 - a fact we cannot read is a fact left out
        return None


def finesub_version() -> str:
    from importlib.metadata import PackageNotFoundError, version


    for name in ("finesub", "finesub-cli"):
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return os.environ.get(SHELL_VERSION_ENV, "")


def install_kind() -> str:
    """`source` (a checkout), `installer` (the packaged app), `cli` (the runtime the installed CLI starts) or
    `pip` (a bare wheel)."""

    from finesub import paths

    if paths.own_checkout_root() is not None:
        return "source"
    if paths._packaged_paths() is not None:  # noqa: SLF001 - same package
        return "installer"
    if os.environ.get(SHELL_VERSION_ENV):
        return "cli"
    return "pip"


def _ui_language() -> str:
    if os.name == "nt":
        import ctypes

        code = ctypes.windll.kernel32.GetUserDefaultUILanguage()  # type: ignore[attr-defined]
        return locale.windows_locale.get(code, "")
    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(name, "")
        if value and value not in ("C", "POSIX"):
            return value.split(".", 1)[0]
    return ""


def _ram_gib() -> float | None:
    if os.name == "nt":
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("available_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.length = ctypes.sizeof(_Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return None
        return status.total_physical / 1024**3
    if hasattr(os, "sysconf"):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    return None


def _gpu() -> dict[str, Any]:
    """Only when torch is already loaded: importing it here would cost seconds on a CLI call."""

    if "torch" not in sys.modules:
        return {}
    from finesub.speech.runtime import device

    facts: dict[str, Any] = {}
    found = _guarded(device.accelerator)
    if found is not None and found.vendor:
        facts["vendor"] = found.vendor
        if found.name:
            facts["name"] = found.name
        if found.arch:
            facts["arch"] = found.arch
    vram = _guarded(device.total_vram_gib)
    if vram:
        facts["vram"] = size_tier(vram, VRAM_GB_EDGES)
    runtime = _guarded(device.gpu_runtime_version)
    if runtime:
        facts["runtime"] = runtime
    torch = sys.modules["torch"]
    facts["torch"] = str(getattr(torch, "__version__", ""))
    return {key: value for key, value in facts.items() if value}


def _module_version(name: str) -> str:
    module = sys.modules.get(name)
    return str(getattr(module, "__version__", "")) if module is not None else ""


def _tools() -> dict[str, Any]:
    tools: dict[str, Any] = {}
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        tools["ffmpeg"] = "bundled" if "FineSub" in ffmpeg or "finesub" in ffmpeg else "system"
    if shutil.which("yt-dlp") or _guarded(lambda: importlib.util.find_spec("yt_dlp")):
        tools["yt_dlp"] = True
    if os.environ.get("FINESUB_TOKEN_COUNTER") or shutil.which("tokcount"):
        tools["tokcount"] = True
    if all(_guarded(lambda name=name: importlib.util.find_spec(name)) for name in KB_PHONETIC_MODULES):
        tools["kb_phonetic"] = True
    agents = [name for name in AGENT_CLIS if shutil.which(name)]
    if agents:
        tools["agent_clis"] = agents
    return tools


def install_facts() -> dict[str, Any]:
    """The per-install part of every record."""

    facts: dict[str, Any] = {
        "version": _guarded(finesub_version),
        "kind": _guarded(install_kind),
        "os": platform.system().lower(),
        "os_release": platform.release(),
        "arch": platform.machine().lower(),
        "python": "%d.%d" % sys.version_info[:2],
        "ui_language": _guarded(_ui_language),
        "encoding": _guarded(lambda: locale.getpreferredencoding(False).lower()),
        "cpu_cores": size_tier(os.cpu_count(), CPU_CORE_EDGES),
        "ram": size_tier(_guarded(_ram_gib), RAM_GB_EDGES),
        "gpu": _guarded(_gpu),
        "ctranslate2": _module_version("ctranslate2"),
        "tools": _guarded(_tools),
    }
    return {key: value for key, value in facts.items() if value not in (None, "", {}, [])}
