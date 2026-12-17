"""The de-identifying rules telemetry applies to every value it ships (plan「去敏的实现规矩」).

Names the user chose -- a model, a preset, a custom provider -- are kept: they say which models people use and
expose nothing by themselves (owner 2026-12-14). What can point at a person or a file is folded instead: a value
that looks like a path or an address, a proxy (its scheme only), a link (its well-known site only), an
exception from a third-party package (its top-level package only).

Standard library only, and nothing here raises: telemetry must never cost a run.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Iterable
from urllib.parse import urlsplit

LOCAL_PATH = "<local-path>"
URL = "<url>"

#: A drive letter at the start (`C:`), or one starting a path inside the value (`x C:\...`, `file:D:/...`).
_DRIVE = re.compile(r"^[A-Za-z]:|(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
_URL_PREFIXES = ("http://", "https://")
_PATH_PREFIXES = ("/", "~/", "~\\", "./", ".\\", "../", "..\\")
#: A model name with a version pin, such as Vertex's `model@20250514`: the one `@` that is not an address or a
#: login (`user@host`, `user:pass@localhost:8080`).
_VERSION_PIN = re.compile(r"[^@\s]+@\d{4,8}")
#: A host without a scheme: an IPv4 address (`192.168.1.50:11434`) or `localhost` with a port.
_HOST = re.compile(r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![0-9.])|\blocalhost:\d")
#: An enum-like value a record carries (`quality`, `three-pass`, `capableC-tracked`, `cuda:0`): one word, no dot,
#: slash or space, so prose, paths and file names never pass for one.
CODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_:+-]{0,63}$")


def fold_name(value: Any) -> str:
    """A model / preset / provider name as telemetry ships it: as it is, unless it looks like a path or an
    address. ``org/repo`` (one slash, none leading) is a hub id and stays."""

    try:
        text = str(value).strip()
        if not text:
            return ""
        lowered = text.lower()
        if lowered.startswith(_URL_PREFIXES) or "://" in text or _HOST.search(lowered):
            return URL
        if "@" in text and not _VERSION_PIN.fullmatch(text):
            return URL
        if "\\" in text or _DRIVE.search(text) or text.startswith(_PATH_PREFIXES) or text in (".", "..", "~"):
            return LOCAL_PATH
        if text.count("/") > 1:
            return LOCAL_PATH
        if _exists(text):
            return LOCAL_PATH
        return text
    except Exception:  # noqa: BLE001 - a name we cannot judge is not shipped
        return LOCAL_PATH


def _exists(text: str) -> bool:
    try:
        return os.path.exists(os.path.expanduser(text))
    except (OSError, ValueError):
        return False


PROXY_SCHEMES = ("http", "https", "socks", "other")


def proxy_scheme(value: Any) -> str:
    """The proxy's scheme as a closed enum (`PROXY_SCHEMES`); never the address. No ``://``: ``other``."""

    try:
        text = str(value or "").strip().lower()
        if "://" not in text:
            return "other"
        scheme = text.split("://", 1)[0]
        if scheme in ("http", "https"):
            return scheme
        if scheme.startswith("socks"):
            return "socks"
        return "other"
    except Exception:  # noqa: BLE001
        return "other"


#: Host suffix -> site name. Public video / audio sites a user may hand `finesub` a link to; the rest are `other`.
_SITES: tuple[tuple[str, str], ...] = (
    ("youtube.com", "youtube"), ("youtu.be", "youtube"), ("youtube-nocookie.com", "youtube"),
    ("bilibili.com", "bilibili"), ("b23.tv", "bilibili"), ("bilibili.tv", "bilibili"),
    ("twitch.tv", "twitch"),
    ("nicovideo.jp", "niconico"), ("nico.ms", "niconico"),
    ("x.com", "x"), ("twitter.com", "x"),
    ("tiktok.com", "tiktok"), ("douyin.com", "douyin"),
    ("vimeo.com", "vimeo"),
    ("soundcloud.com", "soundcloud"),
    ("dailymotion.com", "dailymotion"),
    ("kick.com", "kick"),
    ("facebook.com", "facebook"), ("fb.watch", "facebook"),
    ("instagram.com", "instagram"),
    ("reddit.com", "reddit"),
    ("weibo.com", "weibo"), ("weibo.cn", "weibo"),
    ("acfun.cn", "acfun"),
    ("ixigua.com", "ixigua"),
    ("youku.com", "youku"),
    ("iqiyi.com", "iqiyi"),
    ("v.qq.com", "tencent-video"),
    ("huya.com", "huya"), ("douyu.com", "douyu"),
    ("afreecatv.com", "soop"), ("sooplive.co.kr", "soop"), ("sooplive.com", "soop"),
    ("chzzk.naver.com", "chzzk"),
    ("rumble.com", "rumble"),
    ("archive.org", "archive.org"),
    ("bandcamp.com", "bandcamp"),
    ("podcasts.apple.com", "apple-podcasts"),
    ("spotify.com", "spotify"),
    ("streamable.com", "streamable"),
)


def site_of(url: Any) -> str:
    """The well-known site a link points to (`_SITES`), else ``other``: never the link, its path or its host."""

    try:
        text = str(url or "").strip()
        if "://" not in text:
            text = "//" + text
        host = (urlsplit(text).hostname or "").lower().rstrip(".")
        if not host:
            return "other"
        for suffix, name in _SITES:
            if host == suffix or host.endswith("." + suffix):
                return name
        return "other"
    except Exception:  # noqa: BLE001
        return "other"


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def exception_name(exc_type_name: Any, module: Any) -> str:
    """How an exception is shipped: the class name for `finesub*` and the standard library, the top-level package
    for anyone else (its class names may say what the user ran)."""

    try:
        name = str(exc_type_name or "").strip()
        top = str(module or "").strip().split(".", 1)[0]
        if not _IDENTIFIER.match(name):
            name = ""
        if top and not _IDENTIFIER.match(top):
            top = ""
        if not top or top == "builtins" or top.startswith("finesub") or _stdlib(top):
            return name or top or "unknown"
        return top
    except Exception:  # noqa: BLE001
        return "unknown"


def _stdlib(top: str) -> bool:
    names = getattr(sys, "stdlib_module_names", None)  # 3.10+
    if names is not None:
        return top in names or top.lstrip("_") in names
    return False


def size_tier(n: Any, edges: Iterable[float]) -> str:
    """``n`` as a tier label over ascending ``edges``: ``<4``, ``4-8``, ..., ``64+``. "" when ``n`` is no number."""

    try:
        if isinstance(n, bool) or n is None:
            return ""
        value = float(n)
        if value != value:  # NaN
            return ""
        bounds = sorted(float(edge) for edge in edges)
        if not bounds:
            return ""
        if value < bounds[0]:
            return f"<{_label(bounds[0])}"
        for low, high in zip(bounds, bounds[1:]):
            if low <= value < high:
                return f"{_label(low)}-{_label(high)}"
        return f"{_label(bounds[-1])}+"
    except Exception:  # noqa: BLE001
        return ""


def _label(edge: float) -> str:
    return str(int(edge)) if float(edge).is_integer() else f"{edge:g}"


#: Tier edges the record uses (`machine.install_facts`): changing one moves records between buckets, so do it
#: with a schema bump.
VRAM_GB_EDGES = (4, 6, 8, 12, 16, 24, 32, 48, 80)
RAM_GB_EDGES = (4, 8, 16, 32, 64, 128)
CPU_CORE_EDGES = (2, 4, 8, 12, 16, 24, 32, 64)
