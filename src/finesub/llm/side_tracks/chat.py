"""Chat tracks (弹幕, `tracks.KIND_CHAT`) from what viewers typed: a YouTube live chat as yt-dlp saves it
(`.live_chat.json`), a Bilibili video's danmaku XML (`<d p="秒,...">`) or a subtitle file whose cues start with
`@author: ` (an earlier pipeline turned YouTube chat into such an SRT).

What is written is what the model reads, so the filtering happens here, deterministically (plan phase 4a):
emoji codes go, then comments left empty or only laughter and flooding; a comment is cut at `MAX_CHARS`;
identical comments in one bucket merge into one with their ``count``. Every comment left is kept: which ones a
correction window is shown is `condense`'s, per task. Super Chats are never filtered out. A comment from before the stream is dropped: YouTube pins it at 0 ms
(its `timestampText` alone is negative), the old pipeline's subtitle form at 0 s, so a comment at 0 in the file is
one; so is one that lands before 0 once the offset is added (before the recording).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, List, Mapping

from ... import jsonl
from .tracks import CHAT_BUCKET_SECONDS, SideItem, SideTrackError

#: A comment longer than this is cut, with `ELLIPSIS` after it.
MAX_CHARS = 100
ELLIPSIS = "…"
#: A YouTube emoji code: a channel's own (`:_kusa:`, `:_にんじん:`) or a standard one by its ASCII name
#: (`:face-with-tears-of-joy:`; the old pipeline's `:UC.../...:` for a channel emoji without a shortcut).
_EMOJI_CODE_RE = re.compile(r":(?:_[^:\s]+|[A-Za-z][\w\-+/]*):")
#: Characters that alone make a comment laughter or flooding (with whitespace, punctuation and symbols).
_FLOOD_CHARS = frozenset("wWｗＷ草8８")
_AUTHOR_RE = re.compile(r"(@[^\s:：]+):\s?(.*)", re.S)


@dataclass(frozen=True)
class Converted:
    """A converted chat track's items and what the conversion dropped, for the command to report."""

    items: tuple[SideItem, ...]
    read: int
    before_start: int
    flooding: int
    merged: int


def _youtube_text(runs: Iterable[Mapping[str, Any]]) -> str:
    parts = []
    for run in runs:
        if "text" in run:
            parts.append(str(run["text"]))
        elif "emoji" in run:
            emoji = run["emoji"]
            shortcuts = emoji.get("shortcuts") or []
            if shortcuts:  # one without (a skin tone, a flag) is dropped: `clean` would drop its code anyway
                parts.append(str(shortcuts[0]))
    return "".join(parts)


def _youtube_item(renderer_name: str, renderer: Mapping[str, Any], offset_ms: Any) -> SideItem | None:
    offset_ms = renderer.get("videoOffsetTimeMsec", offset_ms)
    if offset_ms is None:
        return None
    text = _youtube_text(renderer.get("message", {}).get("runs", []))
    paid = ""
    if renderer_name == "liveChatPaidMessageRenderer":
        paid = str(renderer.get("purchaseAmountText", {}).get("simpleText", "")).strip() or "SC"
    author = str(renderer.get("authorName", {}).get("simpleText", "")).strip()
    return SideItem(int(offset_ms) / 1000.0, None, text, author=author, paid=paid)


def read_youtube(path: Path) -> List[SideItem]:
    """yt-dlp's live chat replay: one JSON action per line, its time `videoOffsetTimeMsec` (0 before the stream
    starts, dropped); text comments and Super Chats from `addChatItemAction`, nothing else (memberships,
    stickers, placeholders of deleted comments, and the ticker's copies of Super Chats)."""
    items: List[SideItem] = []
    for number, line in enumerate(jsonl.lines(path.read_text(encoding="utf-8")), 1):
        if not line.strip():
            continue
        try:
            replay = json.loads(line).get("replayChatItemAction", {})
        except (ValueError, AttributeError) as exc:
            raise SideTrackError(f"{path} line {number}: not a chat action ({exc})") from exc
        for action in replay.get("actions", []):
            item = action.get("addChatItemAction", {}).get("item", {})
            for name in ("liveChatTextMessageRenderer", "liveChatPaidMessageRenderer"):
                if name in item:
                    found = _youtube_item(name, item[name], replay.get("videoOffsetTimeMsec"))
                    if found is not None and found.start > 0.0:
                        items.append(found)
    return items


def read_bilibili(path: Path) -> List[SideItem]:
    """A Bilibili video's danmaku XML: `<d p="seconds,mode,size,color,...">text</d>`, seconds from the video's
    start. A live replay's wall-clock danmaku is not read (no sample yet)."""
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as exc:
        raise SideTrackError(f"{path}: {exc}") from exc
    items = []
    for node in root.iter("d"):
        first = (node.get("p") or "").split(",", 1)[0]
        try:
            start = float(first)
        except ValueError as exc:
            raise SideTrackError(f"{path}: a danmaku's p does not start with its seconds: {node.get('p')!r}") from exc
        items.append(SideItem(start, None, node.text or ""))
    return items


def read_subtitle_chat(path: Path) -> List[SideItem]:
    """A subtitle file of comments, `@author: text` per cue; a cue at 0 s is the pre-stream chat the old pipeline
    pinned there, dropped."""
    from .tracks import read_subtitles

    items = []
    for cue in read_subtitles(path):
        if cue.start == 0.0:
            continue
        match = _AUTHOR_RE.fullmatch(cue.text.strip())
        author, text = (match.group(1), match.group(2)) if match else ("", cue.text)
        items.append(SideItem(cue.start, None, text.strip(), author=author))
    return items


def read_chat(path: str | Path) -> List[SideItem]:
    """The comments of a chat file, by its name: `.json` (yt-dlp's `.live_chat.json`), `.xml` (Bilibili), or a
    subtitle file (`.srt`, `.vtt`, `.ass`)."""
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix == ".json":
        return read_youtube(file)
    if suffix == ".xml":
        return read_bilibili(file)
    if suffix in (".srt", ".vtt", ".ass", ".ssa"):
        return read_subtitle_chat(file)
    raise SideTrackError(f"{path}: unsupported chat format {suffix!r} (.live_chat.json, .xml, srt, vtt, ass)")


def flooding(text: str) -> bool:
    """Whether a comment is only laughter, flooding and punctuation (`w`, `草`, `888`, `！！`), or nothing."""
    return all(char.isspace() or char in _FLOOD_CHARS or unicodedata.category(char)[0] in "PS" for char in text)


def clean(text: str) -> str:
    """A comment without its emoji codes, cut at `MAX_CHARS`."""
    text = " ".join(_EMOJI_CODE_RE.sub("", text).split())
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + ELLIPSIS


def _merge(items: Iterable[SideItem]) -> tuple[List[SideItem], int]:
    """Identical comments in one bucket as one, with the first one's time and author; Super Chats stay apart."""
    merged: List[SideItem] = []
    first: dict[tuple[int, str], int] = {}
    folded = 0
    for item in sorted(items, key=lambda item: item.start):
        if item.paid:
            merged.append(item)
            continue
        key = (math.floor(item.start / CHAT_BUCKET_SECONDS), item.text)
        if key in first:
            index = first[key]
            merged[index] = replace(merged[index], count=merged[index].count + item.count)
            folded += 1
        else:
            first[key] = len(merged)
            merged.append(item)
    return merged, folded


def convert(path: str | Path, *, offset: float = 0.0) -> Converted:
    """A chat file as the items of a chat track on the task's timeline (``offset`` added), filtered."""
    raw = read_chat(path)
    timed = [replace(item, start=item.start + offset) for item in raw]
    started = [item for item in timed if item.start >= 0.0]
    kept: List[SideItem] = []
    flooded = 0
    for item in started:
        text = clean(item.text)
        if not item.paid and (not text or flooding(text)):
            flooded += 1
            continue
        kept.append(replace(item, text=text))
    merged, folded = _merge(kept)
    return Converted(tuple(merged), len(raw), len(timed) - len(started), flooded, folded)
