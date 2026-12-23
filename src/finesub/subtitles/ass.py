"""An ASS file beside a subtitle SRT: the same cues, each styled by its speaker (owner 2026-12-17).

White text with the outline in the speaker's colour. Which colour, which speakers are grey and which small tracks
share a 「其他」 lane is `speaker_styles`: by person, black first, a colour coming back once its holder is long quiet;
a cue with no speaker is grey beside speakers. A file with no speaker at all has the single `Default` style, black.
Where a cue sits on screen is the player's: two cues at once stack as it stacks them. The size matches a fansub's
1080p Chinese subtitles (about 49 px a character).

The speaker exports (`speech.diarization.export.render_ass`) use the same styles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from .model import SrtSegment, parse_srt
from .replaced import keep_replaced, read_bytes
from .speaker_styles import GREY, PALETTE, look

#: The style of a cue with no speaker.
DEFAULT_STYLE = "Default"
FONT = "Microsoft YaHei"
FONT_SIZE = 66

_HEADER = """[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
"""
_EVENTS = "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
#: What an ASS `Style:` / `Dialogue:` field cannot hold, as full-width look-alikes.
_FIELD_RESERVED = str.maketrans({",": "，"})
#: Text an ASS renderer would read as an override block or an escape.
_TEXT_RESERVED = str.maketrans({"{": "｛", "}": "｝", "\\": "＼"})


def ass_time(seconds: float) -> str:
    """ASS wants `H:MM:SS.cc`, centiseconds and a single-digit hour."""
    centis = max(0, round(seconds * 100))
    hours, rest = divmod(centis, 360000)
    minutes, rest = divmod(rest, 6000)
    secs, centi = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centi:02d}"


def _bgr(rgb: str) -> str:
    return f"&H00{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}"


def style_name(label: str) -> str:
    return label.translate(_FIELD_RESERVED)


def style_line(name: str, outline: str) -> str:
    """One `Style:` row: bold white text, outline 4 px in `outline` (RGB), a soft shadow, bottom centre."""
    return (f"Style: {style_name(name)},{FONT},{FONT_SIZE},&H00FFFFFF,&H000000FF,{_bgr(outline)},&H80000000,"
            "-1,0,0,0,100,100,0,0,1,4,1,2,60,60,50,1")


def dialogue(start: float, end: float, style: str, text: str, name: str = "") -> str:
    """One `Dialogue:` row; `name` goes in the Name (actor) field: a 「其他」 lane's line names its own track there."""
    shown = text.translate(_TEXT_RESERVED).replace("\r\n", "\n").replace("\n", "\\N")
    return f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style_name(style)},{style_name(name)},0,0,0,,{shown}"


def render(styles: Mapping[str, str], events: Sequence[tuple[float, float, str, str, str]]) -> str:
    """The file: `styles` (name -> outline RGB) and `(start, end, style, text, name)` events, in order by start."""
    rows = [_HEADER + "\n".join(style_line(name, colour) for name, colour in styles.items()), _EVENTS]
    rows.extend(dialogue(*event) for event in sorted(events, key=lambda event: (event[0], event[1])))
    return "\n".join(rows) + "\n"


def render_ass(cues: Sequence[SrtSegment], speakers: Sequence[str | None] | None = None, *, lanes: bool) -> str:
    """`cues` as ASS, each styled by its speaker label (`speakers`, one per cue, None for a cue with none) as
    `speaker_styles.look` styles it -- with `lanes`, a small unnamed track's cues on its 「其他」 lane; one `Default`
    style when there are no speakers."""
    if speakers is not None and len(speakers) != len(cues):
        raise ValueError(f"{len(speakers)} speakers for {len(cues)} cues")
    labels = list(speakers or [None] * len(cues))
    shown = look([(label, cue.start, cue.end) for cue, label in zip(cues, labels) if label], with_lanes=lanes)
    styles = dict(shown.colour)
    if None in labels or not styles:
        styles[DEFAULT_STYLE] = GREY if styles else PALETTE[0]
    return render(styles, [(cue.start, cue.end, shown.style_of[label] if label else DEFAULT_STYLE, cue.text,
                            label if label and shown.style_of[label] != label else "")
                           for cue, label in zip(cues, labels)])


def ass_path(srt: Path) -> Path:
    """Where the ASS of a subtitle SRT goes: beside it, `.ass` for `.srt`."""
    return srt.with_suffix(".ass")


def write_ass(srt: Path, speakers: Sequence[str | None] | None, *, lanes: bool) -> Path:
    """Write `srt`'s ASS (`ass_path`); `speakers` and `lanes` as `render_ass`, or None to write it without speakers.
    An ASS it replaces is kept as a dated copy when it differs (`replaced.keep_replaced`): it may hold hand edits."""
    target = ass_path(srt)
    previous = read_bytes(target)
    target.write_text(render_ass(parse_srt(srt.read_text(encoding="utf-8")), speakers, lanes=lanes), encoding="utf-8")
    keep_replaced(target, previous)
    return target
