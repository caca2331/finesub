"""Side tracks (旁轨): read-only material on the task's timeline that a correction window is shown beside its
ASR lines -- the subtitles of the film, anime or programme a streamer watches along with (`kind = media`).

One file per task, `<stem>-side-tracks.json` beside `-stable.json`, picked up by existence (`--side-track` puts
it there; `finesub side-tracks add` -- from a checkout `python -m finesub.llm.side_tracks add` -- turns an SRT /
ASS / VTT into one). Its format is the interface with the tools that produce it (an overlap remover, an OCR), hence
`schema_version`::

    {"schema_version": 2,
     "tracks": [{"id": "film", "kind": "media", "source": "user", "label": "...", "language": "ja",
                 "audio": "present", "reliability": "...",
                 "items": [{"start": 1.0, "end": 2.5, "text": "...", "speaker": ""}]}]}

``audio`` says whether the recording carries the track's sound, required on a media track (owner 2026-11-10):
``present`` (nothing was removed), ``absent`` (removed for certain, or never played -- a streamer who only names
the time), ``partial`` (removed, perhaps not cleanly: an overlap remover's output). A ``partial`` track is judged as
a ``present`` one is (`HEARD_AUDIOS`): its residue the ASR wrote down is the media's own line, told by the same
evidence. Times are seconds on the task's timeline.

``reliability`` is required on a media track too (owner 2026-12-01): free text on where the track came from and how
far it can be trusted -- official subtitles, a fansub, a speech recogniser's or an OCR's output; what errors to expect;
whether its names are authoritative. Whoever makes the track writes it: the user, or the tool that produced it. It
is free text, not a fixed set of kinds (owner: fixed kinds would be rigid and never complete); the rules on using a
track by what its description says are the prompts' (`fragment_side_tracks_trust_v1.md`).

A chat track (`kind = chat`, 弹幕: what viewers typed) has no ``audio`` and no ``reliability`` (what chat is is
fixed by its kind, and so are the rules on it), and its items only a ``start`` (the time a
comment appeared), with an optional ``author``, ``count`` (identical comments merged into one) and ``paid`` (a
Super Chat / 醒目留言: the amount as shown)::

    {"id": "chat", "kind": "chat", "source": "youtube", "label": "...", "language": "ja",
     "items": [{"start": 12.3, "text": "...", "author": "@viewer", "count": 3}]}

Before a task's windows are cut its chat track is condensed (`condense`: each minute keeps the comments most
useful to the correction), and a window is shown what was kept from a minute before its clip to half a minute after
(`CHAT_BEFORE`, `CHAT_AFTER`). `chat` turns a YouTube
live chat, a Bilibili danmaku XML or an `@author: ` subtitle file into one.

A task uses its side tracks only at the quality difficulty and when it translates; whether it does is decided
when it starts and recorded with its mode (`correction_mode.PassChoice.side_tracks`), so a resume at another
difficulty neither drops them nor redoes every delivered window. What a window is shown is the items its clip
range overlaps (`SubtitleWindow.side_tracks`, sliced at render time), rendered by :func:`render_window_tracks`.
The preparation task reads the media tracks too, each chunk its own stretch (`research.research_side_tracks`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, List, Mapping, Sequence

from ..output_tags import neutralize_closing_tags
from ..prompt_tables import prompt_phrases
from ..text_cells import encode_text_cell

SCHEMA_VERSION = 2
FILE_SUFFIX = "-side-tracks.json"
KIND_MEDIA = "media"
KIND_CHAT = "chat"
AUDIO_PRESENT = "present"
AUDIO_ABSENT = "absent"
AUDIO_PARTIAL = "partial"
#: The `audio` kinds whose sound may be in the recording, so a line may be the media itself: a `partial` track's
#: residue is told the way a `present` one's sound is (plan phase 3: the same judge, one more sentence).
HEARD_AUDIOS = frozenset({AUDIO_PRESENT, AUDIO_PARTIAL})
#: The difficulty side tracks are used at (phase 1 of the plan: quality only).
DIFFICULTIES = frozenset({"quality"})
#: A side track's tokens count this much toward the window's subtitle quality cap (owner 2026-11-10): read-only
#: background holds attention, but less than the lines to be worked.
GUARD_SHARE = 3
#: A chat track's window: from this many seconds before the clip (a streamer reads a comment after it appears) to
#: this many after it (viewers answer what was said); a window's chat items may so sit at negative seconds.
CHAT_BEFORE, CHAT_AFTER = 60.0, 30.0
#: A chat track is merged (`chat`) and condensed (`condense`) in buckets of this many seconds on the
#: task's timeline.
CHAT_BUCKET_SECONDS = 60.0


class SideTrackError(ValueError):
    """A side-track file or track that cannot be used."""


@dataclass(frozen=True)
class SideItem:
    start: float
    #: None on a chat item: a comment has only the time it appeared
    end: float | None
    text: str
    speaker: str = ""
    author: str = ""
    count: int = 1
    paid: str = ""


@dataclass(frozen=True)
class SideTrack:
    id: str
    kind: str
    source: str
    label: str
    language: str
    audio: str
    items: tuple[SideItem, ...]
    #: where the track came from and how far it can be trusted, free text (a media track's, required; a chat track's
    #: is empty)
    reliability: str = ""

    def overlapping(self, start: float, end: float) -> tuple[SideItem, ...]:
        """The items a clip range ``(start, end)`` shows: on a media track those that overlap it (one that only
        touches an end is out); on a chat track those that appeared from `CHAT_BEFORE` before its start up to
        `CHAT_AFTER` after its end (that end out)."""
        if self.kind == KIND_CHAT:
            return tuple(item for item in self.items if start - CHAT_BEFORE <= item.start < end + CHAT_AFTER)
        return tuple(item for item in self.items if item.end > start and item.start < end)


@dataclass(frozen=True)
class SideTracks:
    tracks: tuple[SideTrack, ...]

    @property
    def audios(self) -> frozenset[str]:
        """The `audio` kinds of the media tracks."""
        return frozenset(track.audio for track in self.tracks if track.kind == KIND_MEDIA)

    @property
    def kinds(self) -> frozenset[str]:
        return frozenset(track.kind for track in self.tracks)

    def media_only(self) -> "SideTracks | None":
        """The media tracks alone (what the speaker judge reads), or None without any."""
        media = tuple(track for track in self.tracks if track.kind == KIND_MEDIA)
        return replace(self, tracks=media) if media else None

    @property
    def media_heard(self) -> bool:
        """Whether a track's sound is in the recording, so a line may be the media itself (`type = media`)."""
        return bool(HEARD_AUDIOS & self.audios)

    def clipped(self, start: float, end: float) -> "SideTracks":
        """The same tracks holding only the items that overlap ``[start, end]``: all a window renders."""
        return replace(self, tracks=tuple(replace(track, items=track.overlapping(start, end)) for track in self.tracks))


def beside(stable_json: str | Path, suffix: str) -> Path:
    """`<stem><suffix>` beside `<stem>-stable.json`: the side-track file, and the records made from it."""
    stable = Path(stable_json)
    stem = stable.name[: -len("-stable.json")] if stable.name.endswith("-stable.json") else stable.stem
    return stable.with_name(f"{stem}{suffix}")


def path_beside(stable_json: str | Path) -> Path:
    return beside(stable_json, FILE_SUFFIX)


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SideTrackError(f"{what} is not a number: {value!r}")
    return float(value)


def _text(value: Any, what: str, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise SideTrackError(f"{what} must be a non-empty string")
    return value.strip()


def _media_item(raw: Mapping[str, Any], where: str) -> SideItem | None:
    start = _number(raw.get("start"), f"{where} start")
    end = _number(raw.get("end"), f"{where} end")
    if end < start:
        raise SideTrackError(f"{where} ends before it starts")
    text = _text(raw.get("text"), f"{where} text", required=False)
    return SideItem(start, end, text, _text(raw.get("speaker"), "speaker", required=False)) if text else None


def _chat_item(raw: Mapping[str, Any], where: str) -> SideItem | None:
    if "end" in raw:
        raise SideTrackError(f"{where}: a chat item has only a start (the time it appeared), no end")
    count = raw.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise SideTrackError(f"{where}: count must be a whole number of at least 1, got {count!r}")
    text = _text(raw.get("text"), f"{where} text", required=False)
    paid = _text(raw.get("paid"), f"{where} paid", required=False)
    if not text and not paid:
        return None
    return SideItem(_number(raw.get("start"), f"{where} start"), None, text,
                    author=_text(raw.get("author"), f"{where} author", required=False), count=count, paid=paid)


def _track(payload: Any, index: int) -> SideTrack:
    if not isinstance(payload, Mapping):
        raise SideTrackError(f"track {index} is not an object")
    track_id = _text(payload.get("id"), f"track {index} id")
    where = f"track {track_id!r}"
    kind = _text(payload.get("kind"), f"{where} kind")
    if kind not in (KIND_MEDIA, KIND_CHAT):
        raise SideTrackError(f"{where}: kind {kind!r} is not supported ({KIND_MEDIA!r} or {KIND_CHAT!r})")
    audio = payload.get("audio")
    if kind == KIND_CHAT:
        if "audio" in payload:
            raise SideTrackError(f"{where}: a chat track has no audio (viewers' comments are not in the recording)")
        audio = ""
    elif audio not in (AUDIO_PRESENT, AUDIO_ABSENT, AUDIO_PARTIAL):
        raise SideTrackError(f"{where}: audio must be 'present', 'absent' or 'partial' (no default), got {audio!r}")
    if kind == KIND_CHAT:
        if "reliability" in payload:
            raise SideTrackError(f"{where}: a chat track has no reliability (what chat is is fixed by its kind)")
        reliability = ""
    else:
        reliability = _text(payload.get("reliability"), f"{where} reliability (where the track came from and how far "
                                                         "it can be trusted; required, no default)")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise SideTrackError(f"{where}: items must be a list")
    read_item = _chat_item if kind == KIND_CHAT else _media_item
    items: List[SideItem] = []
    for number, raw in enumerate(raw_items, 1):
        if not isinstance(raw, Mapping):
            raise SideTrackError(f"{where} item {number} is not an object")
        item = read_item(raw, f"{where} item {number}")
        if item is not None:
            items.append(item)
    return SideTrack(track_id, kind, _text(payload.get("source"), f"{where} source"),
                     _text(payload.get("label"), f"{where} label"), _text(payload.get("language"), f"{where} language"),
                     audio, tuple(sorted(items, key=lambda item: (item.start, item.end or 0.0))), reliability)


def parse(payload: Any) -> SideTracks:
    if not isinstance(payload, Mapping):
        raise SideTrackError("a side-track file is a JSON object")
    if payload.get("schema_version") == 1:
        raise SideTrackError("schema_version 1 is no longer read: add a 'reliability' to every media track (where the "
                             "track came from and how far it can be trusted) and set schema_version to 2")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise SideTrackError(f"schema_version must be {SCHEMA_VERSION}, got {payload.get('schema_version')!r}")
    raw_tracks = payload.get("tracks")
    if not isinstance(raw_tracks, list) or not raw_tracks:
        raise SideTrackError("tracks must be a non-empty list")
    tracks = tuple(_track(raw, index) for index, raw in enumerate(raw_tracks, 1))
    ids = [track.id for track in tracks]
    if len(set(ids)) != len(ids):
        raise SideTrackError(f"track ids repeat: {ids}")
    return SideTracks(tracks)


def _item_payload(item: SideItem) -> dict[str, Any]:
    if item.end is None:
        return {"start": item.start, "text": item.text, **({"author": item.author} if item.author else {}),
                **({"count": item.count} if item.count != 1 else {}), **({"paid": item.paid} if item.paid else {})}
    return {"start": item.start, "end": item.end, "text": item.text, **({"speaker": item.speaker} if item.speaker else {})}


def to_payload(tracks: SideTracks) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "tracks": [
        {"id": t.id, "kind": t.kind, "source": t.source, "label": t.label, "language": t.language,
         **({"audio": t.audio, "reliability": t.reliability} if t.kind == KIND_MEDIA else {}),
         "items": [_item_payload(i) for i in t.items]}
        for t in tracks.tracks]}


def digest(tracks: SideTracks) -> str:
    """A short fingerprint of ``tracks`` as written: a verdict given on other tracks is told apart by it."""
    text = json.dumps(to_payload(tracks), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load(path: str | Path) -> SideTracks:
    """A side-track file, as written: a chat track's every comment (`condense` picks among them)."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SideTrackError(f"{path}: {exc}") from exc
    try:
        tracks = parse(payload)
    except SideTrackError as exc:
        raise SideTrackError(f"{path}: {exc}") from exc
    return tracks


def install(source: str | Path, stable_json: str | Path) -> Path:
    """Put a side-track file into the task (`--side-track`): checked, then written beside `-stable.json`. The
    same content already there is kept; different content is an error -- delete the task's file to replace it."""
    tracks = load(source)
    target = path_beside(stable_json)
    text = json.dumps(to_payload(tracks), ensure_ascii=False, indent=1) + "\n"
    if target.exists():
        if load(target) != tracks:
            raise SideTrackError(f"{target} already holds other side tracks; delete it to use {source}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def usable(profile: Any) -> bool:
    """Whether a task with this profile uses side tracks when it starts (plan phase 1: quality, translating)."""
    return profile.difficulty in DIFFICULTIES and not profile.correct_only


# --- what a window is shown -------------------------------------------------------------------------------


def _seconds(value: float) -> str:
    cell = f"{round(value, 1):.1f}"
    return "0.0" if cell == "-0.0" else cell


def _language_name(code: str) -> str:
    return str(prompt_phrases("side_tracks")["languages"].get(code.lower(), code))


def _header(words: Mapping[str, Any], number: int, track: SideTrack) -> str:
    if track.kind == KIND_CHAT:
        return words["chat_header"].format(number=number, label=track.label, language=_language_name(track.language))
    return words["track_header"].format(
        number=number, label=track.label, language=_language_name(track.language),
        audio=words["audio_" + track.audio], reliability=track.reliability)


#: The suffix YouTube puts on a handle that is taken (`@name-j5h`).
_HANDLE_SUFFIX = re.compile(r"-[0-9a-z]{3}$")


def shown_author(item: SideItem) -> str:
    """The author a window shows: a Super Chat's, without a YouTube handle's `@` and its taken-handle suffix; no
    other comment's (owner 2026-12-01: about three tenths of the chat block's tokens, for spelling a name the
    streamer says). A name starting with `@` is taken for a YouTube handle whatever the track's source (the
    converter writes no other); the suffix pattern is a guess at its shape, three lowercase letters or digits: it
    also trims a chosen `-kun` and leaves a five-character generated one; a handle that is all suffix keeps it."""
    if not item.paid:
        return ""
    if not item.author.startswith("@"):
        return item.author
    return _HANDLE_SUFFIX.sub("", item.author[1:]) or item.author[1:]


def _row(item: SideItem, origin: float, words: Mapping[str, Any]) -> str:
    """An item's CSV row: a media item's `start|end|speaker|text`, a chat item's `start|author|count|text` (the
    author only for a Super Chat, `shown_author`; a count of 1 left blank, a Super Chat's text after its mark)."""
    if item.end is None:
        text = words["paid_mark"].format(amount=item.paid) + item.text if item.paid else item.text
        return "|".join([_seconds(item.start - origin), encode_text_cell(shown_author(item)),
                         str(item.count) if item.count != 1 else "", encode_text_cell(text)])
    return "|".join([_seconds(item.start - origin), _seconds(item.end - origin), encode_text_cell(item.speaker),
                     encode_text_cell(item.text)])


def render_window_tracks(tracks: SideTracks, clip_start: float, clip_end: float, *, origin: float | None = None) -> str:
    """The body of a window's `<side_tracks>` block: each track's header line and the items its clip range
    shows (`SideTrack.overlapping`), timed from the clip's 0 second like `<asr_result>` (from ``origin`` where
    given: the speaker judge shows its rows on the task's timeline, or the audio file's). A track with no item
    there says so."""
    return render_tracks(tracks.clipped(clip_start, clip_end), clip_start if origin is None else origin)


def render_tracks(tracks: SideTracks, origin: float) -> str:
    """Each track's header line and every item it holds, timed from ``origin``; a track with none says so."""
    words = prompt_phrases("side_tracks")
    parts: List[str] = []
    for number, track in enumerate(tracks.tracks, 1):
        items = track.items
        if items:
            header_row = words["chat_csv_header" if track.kind == KIND_CHAT else "csv_header"]
            body = "\n".join([header_row] + [_row(item, origin, words) for item in items])
        else:
            body = words["no_items"]
        parts.append(neutralize_closing_tags(f"{_header(words, number, track)}\n{body}"))
    return "\n\n".join(parts)


def item_rows(tracks: SideTracks) -> List[tuple[float, str]]:
    """Every item as the row a window renders it (its start, its row), for planning's token mass."""
    words = prompt_phrases("side_tracks")
    return [(item.start, _row(replace(item, end=None if item.end is None else item.end - item.start, start=0.0),
                              0.0, words))
            for track in tracks.tracks for item in track.items]


#: What the correction's note says on a line whose spelling or names follow a side track
#: (`fragment_side_tracks_rules_v1.md` rule 3); the knowledge update reads such a line's change as no mishearing.
NOTE_MARK = "据旁轨"
#: The style's 档案 label that hides the media's own lines from the final subtitles, and its two values.
MEDIA_LINES_LABEL, MEDIA_LINES_SHOWN, MEDIA_LINES_HIDDEN = "背景媒体台词", "显示", "不显示"


def media_lines_hidden(knowledge_root: str | Path | None, names: Sequence[str]) -> bool:
    """Whether the task's styles hide `media` rows from the final subtitles: the first of ``names`` (in the order
    named) whose 档案 section says `[背景媒体台词]`, read at the store's head -- a choice about rendering, not a
    model input, so a style changed after the windows ran applies once the final subtitles are written again.
    A later style saying otherwise, or a value outside the two, is warned about."""
    from finesub.reporting import current_reporter

    from ..knowledge.style import load_style_entries, profile_fields

    if knowledge_root is None or not names:
        return False
    found = ("", "")
    for key, text in load_style_entries(knowledge_root, names):
        value = profile_fields(text).media_lines
        if not value:
            continue
        if value not in (MEDIA_LINES_SHOWN, MEDIA_LINES_HIDDEN):
            current_reporter().warning(
                "style-media-lines-unknown", f"风格 {key} 的 [{MEDIA_LINES_LABEL}] 写的是「{value}」，只认显示 / 不显示",
                impact="这一行不起作用", action="改成「显示」或「不显示」")
            continue
        if not found[0]:
            found = (value, key)
        elif value != found[0]:
            current_reporter().warning(
                "style-media-lines-stacked", f"叠用的风格对背景媒体台词说法不同：{found[1]} 是{found[0]}，{key} 是{value}",
                impact=f"按点名顺序里第一套写了的 {found[1]}（{found[0]}）")
    return found[0] == MEDIA_LINES_HIDDEN


def guard_tokens(subtitle_tokens: int, side_track_tokens: int) -> int:
    """What a window weighs against the subtitle quality cap: its subtitles, plus its side tracks at 1/3
    (rounded up)."""
    return subtitle_tokens + -(-side_track_tokens // GUARD_SHARE)


# --- converting a subtitle file into a track ------------------------------------------------------------------

_ASS_TAG_RE = re.compile(r"\{([^}]*)\}")
#: `\pN` in an override block: N > 0 starts drawing mode (the text after it is vector commands, `m 0 0 l 10 0 ...`),
#: `\p0` ends it. `\pos(`, `\pbo` are other tags.
_ASS_DRAWING_RE = re.compile(r"\\p(\d+)")
_VTT_TIME_RE = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")
_ASS_TIME_RE = re.compile(r"(\d+):(\d{2}):(\d{2})[.](\d{2})")
#: an SRT cue with no text (its timing line followed by a blank line, or by the end), with its index line
_SRT_BLANK_CUE_RE = re.compile(r"^(?:\d+\n)?[^\n]*-->[^\n]*\n(?=\n|\Z)", re.M)


def _vtt_seconds(text: str) -> float:
    match = _VTT_TIME_RE.fullmatch(text.strip())
    if match is None:
        raise SideTrackError(f"bad VTT time {text!r}")
    hours, minutes, seconds, millis = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def _read_vtt(text: str) -> List[SideItem]:
    items: List[SideItem] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = [line for line in block.split("\n") if line.strip()]
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            continue
        start, _, rest = lines[timing].partition("-->")
        body = re.sub(r"<[^>]+>", "", "\n".join(lines[timing + 1:])).strip()
        if body:
            items.append(SideItem(_vtt_seconds(start), _vtt_seconds(rest.split()[0]), body))
    return items


def _ass_seconds(text: str) -> float:
    match = _ASS_TIME_RE.fullmatch(text.strip())
    if match is None:
        raise SideTrackError(f"bad ASS time {text!r}")
    hours, minutes, seconds, centis = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(centis) / 100


def _ass_text(raw: str) -> str:
    """An event's text without its override blocks and without what drawing mode (`{\\p1}...{\\p0}`) draws: a
    fansub's drawn shapes are vector commands, not words."""
    out: List[str] = []
    drawing, at = False, 0
    for block in _ASS_TAG_RE.finditer(raw):
        if not drawing:
            out.append(raw[at:block.start()])
        modes = _ASS_DRAWING_RE.findall(block.group(1))
        if modes:
            drawing = int(modes[-1]) > 0
        at = block.end()
    if not drawing:
        out.append(raw[at:])
    return "".join(out)


def _read_ass(text: str) -> List[SideItem]:
    fields: List[str] | None = None
    items: List[SideItem] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        key, _, value = line.partition(":")
        if key.strip() == "Format" and fields is None and "Text" in value:
            fields = [name.strip() for name in value.split(",")]
            if not {"Start", "End"} <= set(fields):
                raise SideTrackError(f"the ASS events' Format line has no Start or End: {value.strip()}")
        elif key.strip() == "Dialogue" and fields is not None:
            cells = value.strip().split(",", len(fields) - 1)
            row = dict(zip(fields, cells))
            body = _ass_text(row.get("Text", "")).replace(r"\N", "\n").replace(r"\n", "\n").strip()
            if body:
                items.append(SideItem(_ass_seconds(row["Start"]), _ass_seconds(row["End"]), body,
                                      (row.get("Name") or "").strip()))
    return items


def read_subtitles(path: str | Path) -> List[SideItem]:
    """The cues of an SRT, VTT or ASS file as items, by the file's suffix. An SRT cue with no text (a fansub's
    file can carry one holding only a space) carries nothing and is dropped."""
    from finesub.subtitles.model import parse_srt

    text = Path(path).read_text(encoding="utf-8-sig")
    suffix = Path(path).suffix.lower()
    if suffix == ".srt":
        unblanked = re.sub(r"(?m)^[ \t\u3000]+$", "", text.replace("\r\n", "\n").replace("\r", "\n"))
        return [SideItem(cue.start, cue.end, cue.text) for cue in parse_srt(_SRT_BLANK_CUE_RE.sub("", unblanked))]
    if suffix == ".vtt":
        return _read_vtt(text)
    if suffix in (".ass", ".ssa"):
        return _read_ass(text)
    raise SideTrackError(f"{path}: unsupported subtitle format {suffix!r} (srt, vtt, ass)")


def _append(file: str | Path, track: SideTrack) -> SideTracks:
    """``track`` appended to the side-track file ``file`` (created if missing), checked as a whole."""
    existing = load(file).tracks if Path(file).exists() else ()
    payload = to_payload(SideTracks(existing))
    payload["tracks"].append(to_payload(SideTracks((track,)))["tracks"][0])
    tracks = parse(payload)
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    Path(file).write_text(json.dumps(to_payload(tracks), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return tracks


def add_track(file: str | Path, subtitles: str | Path, *, track_id: str, label: str, language: str, audio: str,
              reliability: str, source: str = "user", offset: float = 0.0) -> SideTracks:
    """Append one media track made from a subtitle file to the side-track file ``file`` (created if missing).
    ``offset`` is added to every time: the subtitles' 0 second sits at ``offset`` on the task's timeline."""
    items = tuple(replace(item, start=item.start + offset, end=item.end + offset)
                  for item in read_subtitles(subtitles))
    return _append(file, SideTrack(track_id, KIND_MEDIA, source, label, language, audio, items, reliability))


def add_chat_track(file: str | Path, chat: str | Path, *, track_id: str, label: str, language: str,
                   source: str = "user", offset: float = 0.0) -> tuple[SideTracks, Any]:
    """Append one chat track made from a chat file (`chat.convert`, filtered) to ``file``;
    with what the conversion dropped (`chat.Converted`)."""
    from .chat import convert

    done = convert(chat, offset=offset)
    return _append(file, SideTrack(track_id, KIND_CHAT, source, label, language, "", done.items)), done


#: The installed front end's command (`finesub_bootstrap.shell`); a checkout has no `finesub` on PATH and runs the
#: module.
INSTALLED_COMMAND, CHECKOUT_COMMAND = "finesub side-tracks", "python -m finesub.llm.side_tracks"


def command() -> str:
    """How a user runs this module here."""
    from finesub import paths

    return CHECKOUT_COMMAND if paths.own_checkout_root() is not None else INSTALLED_COMMAND


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=command(),
                                     description="Build a side-track file (旁轨) for --side-track.")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="append one track made from a subtitle file, or a chat track from a chat file")
    add.add_argument("file", help="the side-track JSON to create or append to")
    add.add_argument("subtitles", help="the subtitle file (.srt, .vtt, .ass); with --kind chat, the chat file "
                                       "(yt-dlp's .live_chat.json, a Bilibili danmaku .xml, or an SRT / VTT / ASS "
                                       "whose cues read '@author: text')")
    add.add_argument("--kind", choices=(KIND_MEDIA, KIND_CHAT),
                     help="media: subtitles of what the streamer watches (default); chat: viewers' comments")
    add.add_argument("--id", required=True, help="a stable id for the track")
    add.add_argument("--label", required=True, help="one sentence the model reads: what this track is")
    add.add_argument("--language", required=True, help="the track's language code (ja, zh, en...)")
    add.add_argument("--audio", choices=(AUDIO_PRESENT, AUDIO_ABSENT, AUDIO_PARTIAL),
                     help="a media track only, required there: present: the recording carries this media's sound; "
                          "absent: it does not; partial: it was removed, perhaps not cleanly (an overlap remover)")
    add.add_argument("--reliability",
                     help="a media track only, required there: where the track came from and how far it can be "
                          "trusted, one or two sentences the model reads (official subtitles? a fansub? a speech "
                          "recogniser's output, with homophone errors? are its names official?)")
    add.add_argument("--source", help="where the track came from (default: user)")
    add.add_argument("--offset", type=float,
                     help="seconds added to every time: where the file's 0 second sits on the recording (default 0); "
                          "a chat item that lands before 0 is dropped")
    args = parser.parse_args(argv)
    kind = args.kind or KIND_MEDIA
    if kind == KIND_CHAT and args.audio is not None:
        parser.error("--audio is for a media track; viewers' comments are not in the recording")
    if kind == KIND_MEDIA and args.audio is None:
        parser.error("--audio is required for a media track (present, absent or partial)")
    if kind == KIND_CHAT and args.reliability is not None:
        parser.error("--reliability is for a media track; what viewers' comments are is fixed by their kind")
    if kind == KIND_MEDIA and not (args.reliability or "").strip():
        parser.error("--reliability is required for a media track: where it came from and how far it can be trusted")
    given = {name: value for name, value in (("source", args.source), ("offset", args.offset)) if value is not None}
    common = dict(track_id=args.id, label=args.label, language=args.language, **given)
    report = ""
    try:
        if kind == KIND_CHAT:
            tracks, done = add_chat_track(args.file, args.subtitles, **common)
            report = (f" (of {done.read} comments: {done.before_start} before the recording, {done.flooding} "
                      f"emoji-only or flooding, {done.merged} merged into identical ones)")
        else:
            tracks = add_track(args.file, args.subtitles, audio=args.audio, reliability=args.reliability, **common)
    except (OSError, ValueError) as exc:  # a file that is not there or does not read (`SideTrackError` included)
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.file}: {len(tracks.tracks)} track(s); {args.id}: {len(tracks.tracks[-1].items)} items{report}")
    return 0
