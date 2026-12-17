"""A mechanical check on the lines an answer calls the background media's own (`type = media`).

The harm it guards against: a streamer's words written `media` are hidden when the style hides the media's lines,
and their corrected text is already the programme's, so they cannot be turned back to `sub` mechanically. Seen
once: a window with audio called 26 lines of the streamer's simultaneous interpretation `media`, and the same
window asked again was clean (`docs/plans/side-track-plan.md`「机械检查」; the private report has the readout).

The check does not learn that one failure's look. It recomputes, from the input alone, the premise of the rule
the model was given -- the media's own lines are verbatim side-track lines, not the streamer's -- and counts the
`media` lines that break it:

- **like the track** (`TaskView.like_track`): an overlapping item of a heard (`present` or `partial`) track says the same as the line
  (`similar` ≥ `SAME`) and starts within `SLACK` of it;
- **in the track's language** (`script_test`): only where the two languages are told apart by script; Whisper
  writes the programme's own sound so;
- **the streamer** (`task_streamer`): found once for the task, the voice with the longest speaking time over the
  lines that are neither -- not the prompt's way (most lines, bar those mostly verbatim), so the two do not fail
  together;
- **a violation**: a `media` source line whose own voices hold the streamer and that is neither;
- **triggered** (`WindowCheck.triggered`): at least `TRIGGER_LINES` violations and `TRIGGER_SHARE` of the window's
  `media` source lines.

A triggered window is held for its `media_suspect` sign and asked once more in a fresh session, sharing the one
retry with the other signs (`degeneration.pick_after_retry` keeps one of the two),
until `FUSE_WINDOWS` retries in a task did not lower the count; every window records its `WindowCheck`
(`media_record`). The window is the speaker judge's, which reads the side tracks and marks the media's own lines
(its `次要·媒体` rows); the correction follows the marks and is not checked.
"""

from __future__ import annotations

import bisect
import difflib
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence

from ...text import t2s_converter
from ..degeneration import Draw, Thinking
from .tracks import HEARD_AUDIOS, SideItem, SideTracks

#: text similarity that reads as "says the same" (difflib ratio on `normalized` text)
SAME = 0.6
#: the shorter side's length (normalised characters) from which one text inside the other counts as similar: a
#: word or two of the streamer's sits inside many a long programme line
MIN_CONTAINED = 4
#: seconds: the slack around a line when looking for items, and the most a like line's start may differ by
SLACK = 1.0
#: a window is triggered from this many violations ...
TRIGGER_LINES = 10
#: ... that are at least this share of its `media` source lines
TRIGGER_SHARE = 0.25
#: retries for the check that left the count no lower, after which a task stops asking again for it
FUSE_WINDOWS = 2

_PUNCT = re.compile(r"[\s、。！？!?,.・…ー〜~「」『』（）()]")


def normalized(text: str) -> str:
    """NFKC, traditional to simplified, punctuation and spaces out: an ASR told `--language ja` writes a Chinese
    programme in traditional or Japanese forms, a side track in simplified."""

    text = unicodedata.normalize("NFKC", text)
    converter = t2s_converter()
    if converter is not None:
        text = converter.convert(text)
    return _PUNCT.sub("", text)


def similar(a: str, b: str) -> float:
    """How much two texts say the same, 0..1; one inside the other scores at least 0.75 (`MIN_CONTAINED`)."""

    a, b = normalized(a), normalized(b)
    if not a or not b:
        return 0.0
    short, long_ = sorted((len(a), len(b)))
    if (a in b or b in a) and short >= MIN_CONTAINED:
        return min(1.0, 0.75 + 0.5 * short / long_)
    return difflib.SequenceMatcher(None, a, b).ratio()


# --- scripts --------------------------------------------------------------------------------------------------

_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_HANGUL = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def _only_han(text: str) -> bool:
    return bool(_HAN.search(text)) and not _KANA.search(text) and not _HANGUL.search(text)


#: the script that tells a language's text from the others' (Japanese by kana: a line of kanji alone reads as
#: Chinese, which only spares a line from the check)
_WRITTEN_IN: Dict[str, Callable[[str], bool]] = {
    "ja": lambda text: bool(_KANA.search(text)),
    "ko": lambda text: bool(_HANGUL.search(text)),
    "zh": _only_han,
}


def _base(language: str | None) -> str:
    return re.split(r"[-_]", str(language or "").strip().lower(), maxsplit=1)[0]


def script_test(task_language: str | None, track_languages: Iterable[str]) -> Callable[[str], bool] | None:
    """Whether a line is written in a side track's language and not the task's; None where no track's language is
    told apart from the task's by script. Only Japanese, Korean and Chinese are told apart so far: an English task
    with a Japanese track gets None too, which spares fewer lines (more false alarms, no misses)."""

    task = _base(task_language)
    if task not in _WRITTEN_IN:
        return None
    tests = [_WRITTEN_IN[base] for base in dict.fromkeys(map(_base, track_languages))
             if base != task and base in _WRITTEN_IN]
    if not tests:
        return None
    own = _WRITTEN_IN[task]
    return lambda text: not own(text) and any(test(text) for test in tests)


# --- the task -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    """A line as the check reads it: its own voices (`own_voices`), before any judge."""

    id: str
    start: float
    end: float
    text: str
    voices: tuple[str, ...]


def own_voices(speaker: Any) -> tuple[str, ...]:
    """The tracks the speech side's own speaker analysis gave a row (`speech.diarization.labels`), leader first, as
    `s12`: the row's own label, before any speaker judge's verdict (owner 2026-11-11: a judge that attributes by
    content gives a streamer interpreting the programme to its host). Empty for none."""

    tracks = speaker.extras.get("tracks") or ([] if speaker.track is None else [speaker.track])
    return tuple(f"s{int(track)}" for track in tracks)


@dataclass(frozen=True)
class TaskView:
    """What the check reads of a task, built once (`task_view`)."""

    lines: Mapping[str, Line]
    items: tuple[SideItem, ...]
    in_track_language: Callable[[str], bool] | None
    #: the streamer's voice id, or None with ``unchecked`` saying why
    streamer: str | None
    unchecked: str = ""

    def like_track(self, line: Line) -> bool:
        """An item (``items`` sorted by start) that starts within `SLACK` of the line says the same: such an item
        overlaps the line with its slack too, so only those starts are scanned."""

        first = bisect.bisect_left(self.items, line.start - SLACK, key=lambda item: item.start)
        last = bisect.bisect_right(self.items, line.start + SLACK, key=lambda item: item.start)
        return any(similar(line.text, item.text) >= SAME for item in self.items[first:last])

    def own_words(self, line: Line) -> bool:
        """Neither like the track nor in its language: what can only be someone's own words."""
        return not (self.in_track_language is not None and self.in_track_language(line.text)) \
            and not self.like_track(line)


def task_streamer(lines: Iterable[Line], own_words: Callable[[Line], bool]) -> str | None:
    """The voice with the longest speaking time over the lines that are someone's own words: every voice a line
    holds is counted for it (`voices` ids are the same across the task). None for a task without one."""

    seconds: Dict[str, float] = {}
    for line in lines:
        if line.voices and own_words(line):
            for voice in line.voices:
                seconds[voice] = seconds.get(voice, 0.0) + max(0.0, line.end - line.start)
    return max(seconds, key=lambda voice: (seconds[voice], voice)) if seconds else None


def task_view(task_lines: Sequence[Line], side_tracks: SideTracks | None,
              source_language: str | None) -> TaskView | None:
    """The check's view of a task, or None where no line can be `media` (no heard track) or there are no lines.
    ``task_lines``: the task's rows with their own voices."""

    if side_tracks is None or not side_tracks.media_heard or not task_lines:
        return None
    heard = [track for track in side_tracks.tracks if track.audio in HEARD_AUDIOS]
    lines = {line.id: line for line in task_lines}
    items = tuple(sorted((item for track in heard for item in track.items), key=lambda item: item.start))
    view = TaskView(lines, items, script_test(source_language, (track.language for track in heard)), None)
    streamer = task_streamer(lines.values(), view.own_words)
    return TaskView(view.lines, view.items, view.in_track_language, streamer,
                    "" if streamer else "no_streamer")


# --- a window -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowCheck:
    """One answer's check: the task's streamer, how many of the window's source lines it calls `media`, and the
    violations among them (source line ids)."""

    streamer: str | None
    media_lines: int
    violations: tuple[str, ...]
    unchecked: str = ""

    @property
    def triggered(self) -> bool:
        count = len(self.violations)
        return count >= TRIGGER_LINES and count >= TRIGGER_SHARE * self.media_lines

    def to_metadata(self) -> Dict[str, Any]:
        return {"streamer": self.streamer, "media_lines": self.media_lines, "violations": list(self.violations),
                "triggered": self.triggered, **({"unchecked": self.unchecked} if self.unchecked else {})}


def check_window(view: TaskView, core_ids: Iterable[str], media_ids: Iterable[str]) -> WindowCheck:
    """The check of one answer: ``core_ids`` the window's own source lines (not its overlap, which its neighbour
    answers for), ``media_ids`` the source lines its `media` rows stand for (a merged row: each of them)."""

    core = set(core_ids)
    media = [line_id for line_id in dict.fromkeys(media_ids) if line_id in core]
    if view.streamer is None:
        return WindowCheck(None, len(media), (), view.unchecked)
    bad = []
    for line_id in media:
        line = view.lines.get(line_id)
        if line is not None and view.streamer in line.voices and view.own_words(line):
            bad.append(line_id)
    return WindowCheck(view.streamer, len(media), tuple(bad))


def draw(thinking: Thinking, check: WindowCheck | None, *, patched: bool = False) -> Draw:
    """One passing answer as `degeneration.pick_after_retry` weighs it: how its call thought and its check (its
    `media_suspect` sign is the check's trigger, whether or not the run still asks again for it)."""

    return Draw(thinking, patched=patched, media=check is not None and check.triggered,
                violations=0 if check is None else len(check.violations))


def media_record(kept: WindowCheck | None, *, retried: bool = False, chosen: str = "", error: str = "",
                 original: WindowCheck | None = None,
                 retry: WindowCheck | None = None) -> tuple[WindowCheck, Dict[str, Any]] | None:
    """The kept answer's check and what the window's record keeps of it (`media_check`): the check, and when the
    window was asked again for it, both answers' and which was kept. None in a task without the check."""

    if kept is None:
        return None
    record: Dict[str, Any] = kept.to_metadata()
    if retried:
        record.update({"retried": True, "chosen": chosen,
                       **({"original": original.to_metadata()} if original is not None else {}),
                       **({"retry": retry.to_metadata()} if retry is not None else {}),
                       **({"retry_error": error} if error else {})})
    return kept, record


@dataclass
class Fuse:
    """The retries for the check that left the count no lower, across a run's parallel windows: once
    `FUSE_WINDOWS`, a triggered window is no longer asked again (a false alarm of one kind repeats on every window;
    this caps what it costs). ``failed`` starts from a resumed run's records (`media_retry_failed`)."""

    failed: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def open(self) -> bool:
        with self._lock:
            return self.failed < FUSE_WINDOWS

    def note(self, *, lowered: bool) -> bool:
        """Count one retry; True when this one closed the fuse (say so once)."""
        if lowered:
            return False
        with self._lock:
            self.failed += 1
            return self.failed == FUSE_WINDOWS


def media_retry_failed(record: Mapping[str, Any]) -> bool:
    """Whether a committed window's record holds a retry for the check that left its count no lower: what a resumed
    run counts towards `FUSE_WINDOWS` (`stages/speaker_judge/run._Held.settle` writes it). A retry the run's stop cut
    short (`stopped: …`) does not count, as it did not when it happened."""

    check = record.get("media_check") if isinstance(record, Mapping) else None
    if not isinstance(check, Mapping) or not check.get("retried"):
        return False
    original, retry = check.get("original") or {}, check.get("retry")
    if not isinstance(retry, Mapping):
        return not str(check.get("retry_error") or "").startswith("stopped")
    return len(retry.get("violations") or ()) >= len(original.get("violations") or ())
