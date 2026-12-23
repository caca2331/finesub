"""Lossless exports: one SRT per speaker, or one ASS carrying all of them.

The single-track SRT is not touched here -- owner decision, 2026-09-05 (acoustic row splitting, owner
2026-10-14, is the one thing diarization changes in it, upstream of this). These two are *additional* outputs, produced on request, and they exist because one
track has to make a choice about overlapping speech while these do not.

The correctness criterion is the invariant, not the accuracy:

    every source line appears in at least one track

A misassigned line costs one deletion in a subtitle editor; a dropped line has to
be noticed first, then found, then retyped. So a line with two speakers is written
into both tracks, deliberately, and a line with no speaker still goes somewhere --
the `other` track catches everything the acoustic layer declined to place.

With lanes on (`--small-track-lanes`, the default), the small tracks nobody named go whole onto 「其他」 lanes
(`subtitles.speaker_styles.lanes`): one file, or one ASS style, per lane, so a person can pick a cluster up and move
it onto its speaker's track. The lanes are only here and in the subtitles' ASS, never in the `spk` column.
"""

from __future__ import annotations

import re
from typing import Mapping, NamedTuple, Sequence

from ...subtitles import ass, speaker_styles
from ...subtitles.model import SrtSegment, has_text, render_srt
from .labels import SegmentSpeaker, cell_name, filled_track

#: Where lines nobody claimed go. Named, not numbered, so it cannot collide with
#: a track id.
FALLBACK_TRACK = "other"

#: What a file name (Windows) or an ASS `Style:` / `Dialogue:` field cannot hold, as full-width look-alikes.
_FILE_RESERVED = str.maketrans({c: chr(ord(c) + 0xFEE0) for c in '\\/:"<>,'})
#: Room for the name inside one path component, beside `<name>-speakers-` and `.srt`.
_NAME_LIMIT = 64
#: Group names a track or the fallback owns, whether or not this export has that group.
_TRACK_KEY = re.compile(rf"s[0-9]+(?:-.*)?|{FALLBACK_TRACK}|{speaker_styles.LANE}[0-9]+")


def _keys(speaker: SegmentSpeaker) -> list[tuple[str, object]]:
    """The groups one line goes to: the names a person wrote onto its labels, else its tracks."""
    names = list(dict.fromkeys(cell_name(label.name) for label in speaker.labels if label.name))
    if names:
        return [("name", name) for name in names]
    tracks = speaker.extras.get("tracks")
    if not tracks and speaker.track is not None:
        tracks = [speaker.track]
    if not tracks and filled_track(speaker) is not None:
        tracks = [filled_track(speaker)]
    return [("track", int(track)) for track in dict.fromkeys(tracks or ())]


def _shown(keys: Sequence[tuple[str, object]], labels: Mapping[int, str]) -> dict[tuple[str, object], str]:
    """Each group's name in the file names and the ASS styles.

    A track reads as the product shows it (`labels`, `product.Product.track_labels`: `s1`, or `s1-Ema` where the
    judge named it; `s4` for a track `labels` lacks); a person's name reads as in the `spk` cell (`cell_name`).
    Both have what a file name or an ASS field cannot hold turned full-width and are cut to `_NAME_LIMIT`.
    Tracks and `other` keep their names; a person's name that would land on a name already taken -- ignoring
    case, as Windows does -- or that reads like a track's, the fallback's or a lane's (`s7`, `other`, `其他1`) gets
    `-2`, `-3`, so no export overwrites another and no person's file passes for a track's."""
    shown = {key: FALLBACK_TRACK if key[0] == "other"
             else labels.get(int(key[1]), f"s{key[1]}").translate(_FILE_RESERVED)[:_NAME_LIMIT]
             for key in keys if key[0] != "name"}
    taken = {value.casefold() for value in shown.values()}
    for key in keys:
        if key[0] != "name":
            continue
        base = cell_name(str(key[1]).translate(_FILE_RESERVED)[:_NAME_LIMIT])
        candidate, suffix = base, 2
        while candidate.casefold() in taken or _TRACK_KEY.fullmatch(candidate.casefold()):
            candidate, suffix = f"{base}-{suffix}", suffix + 1
        taken.add(candidate.casefold())
        shown[key] = candidate
    return {key: shown[key] for key in keys}


def group_by_speaker(
    subtitles: Sequence[Mapping[str, object]],
    speakers: Sequence[SegmentSpeaker],
    labels: Mapping[int, str] | None = None,
    *,
    lanes: bool,
) -> dict[str, list[Mapping[str, object]]]:
    """Split lines into per-speaker groups, keeping every line somewhere.

    A line assigned to several tracks is repeated in each of them; a line with no
    assignment lands in `other`. Both are deliberate: see the module docstring.
    A line the confidence marks filled (`mark.track`, `marks.py`) goes to that track:
    the per-speaker files may carry some errors but should need almost no hand work
    (owner 2026-10-07). Of filled lines the reference has words on, 54-58% are right
    where `other` always needs a move; about a third of missed lines have no words
    in the reference at all (music, effects) and land in a person's track too.

    A name a person wrote onto a label stands for the line's tracks, as in the `spk` cell; the group
    names are safe as file names and ASS style names (`_shown`). The groups come in reading order: the tracks
    by their place in `labels` (by number without it), then the names, then with `lanes` the 「其他」 lanes the
    small unnamed tracks went onto (`_onto_lanes`), then `other`.
    """
    return _grouped(subtitles, speakers, labels, lanes=lanes).lines


class _Groups(NamedTuple):
    """The groups' lines by name (`group_by_speaker`); each group's talk as the lines it leads (`speaker_styles`:
    a line's first key), and who each group is (`speaker_styles.person` of the name before `_shown` cut it)."""

    lines: dict[str, list[Mapping[str, object]]]
    seconds: dict[str, float]
    people: dict[str, str]


def _grouped(subtitles: Sequence[Mapping[str, object]], speakers: Sequence[SegmentSpeaker],
             labels: Mapping[int, str] | None, *, lanes: bool) -> _Groups:
    if len(subtitles) != len(speakers):
        raise ValueError(f"{len(subtitles)} subtitles but {len(speakers)} speaker records")

    keyed: dict[tuple[str, object], list[Mapping[str, object]]] = {}
    led: dict[tuple[str, object], float] = {}
    for subtitle, speaker in zip(subtitles, speakers):
        keys = _keys(speaker) or [("other", None)]
        for key in keys:
            keyed.setdefault(key, []).append(subtitle)
        if keys[0][0] != "other":
            led[keys[0]] = led.get(keys[0], 0.0) + _seconds(subtitle)
    labels = dict(labels or {})
    if labels:  # a track the labels lack goes on numbering after them, never onto a number they hand out
        for track in sorted({key[1] for key in keyed if key[0] == "track"} - set(labels)):
            labels[track] = f"s{len(labels) + 1}"
    place = {track: position for position, track in enumerate(labels)}
    kinds = {"track": 0, "name": 1, "other": 2}
    keys = sorted(keyed, key=lambda key: (kinds[key[0]], place.get(key[1], len(place) + int(key[1]))
                                          if key[0] == "track" else 0))
    shown = _shown(keys, labels)
    found = _Groups({shown[key]: keyed[key] for key in keys}, {shown[key]: led.get(key, 0.0) for key in keys},
                    {shown[key]: speaker_styles.person(labels.get(int(key[1]), f"s{key[1]}")) if key[0] == "track"
                     else cell_name(str(key[1])) for key in keys if key[0] != "other"})
    return _onto_lanes(found) if lanes else found


def _span(line: Mapping[str, object]) -> tuple[float, float]:
    """A line's start and end for the styles, an end before its start at its start; a broken time is a point at
    0 (it costs the line its weight and its place among the lanes, never the export)."""
    try:
        start, end = float(line["start"]), float(line["end"])  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError):
        return 0.0, 0.0
    return start, max(start, end)


def _seconds(line: Mapping[str, object]) -> float:
    start, end = _span(line)
    return end - start


def _events(groups: Mapping[str, Sequence[Mapping[str, object]]]) -> list[speaker_styles.Event]:
    return [(name, *_span(line)) for name, lines in groups.items() for line in lines]


def _onto_lanes(found: _Groups) -> _Groups:
    """`found` with the small tracks nobody named on their lanes (`speaker_styles.lanes`, by the talk they lead),
    each lane's lines in time order (two tracks sharing a line never share a lane: it is 0 s from itself) and its
    talk theirs together; the lanes go after the other groups, before `other`."""
    groups = found.lines
    placed = speaker_styles.lanes(_events(groups), keep=(FALLBACK_TRACK,), seconds=found.seconds)
    out = {name: lines for name, lines in groups.items() if name not in placed and name != FALLBACK_TRACK}
    seconds = {name: found.seconds[name] for name in out}
    for lane in sorted(set(placed.values()), key=lambda lane: int(lane.removeprefix(speaker_styles.LANE))):
        lines = [line for name, members in groups.items() if placed.get(name) == lane for line in members]
        out[lane] = sorted(lines, key=_span)
        seconds[lane] = sum(found.seconds[name] for name in placed if placed[name] == lane)
    if FALLBACK_TRACK in groups:
        out[FALLBACK_TRACK] = groups[FALLBACK_TRACK]
        seconds[FALLBACK_TRACK] = 0.0
    return _Groups(out, seconds, {name: who for name, who in found.people.items() if name in out})


def render_speaker_srts(
    subtitles: Sequence[Mapping[str, object]],
    speakers: Sequence[SegmentSpeaker],
    labels: Mapping[int, str] | None = None,
    *,
    empty_cues: bool,
    lanes: bool,
) -> dict[str, str]:
    """One SRT per speaker, as `{name: srt text}`. A line with no text is a ``""`` cue with `empty_cues`
    (`--empty-cues`), left out otherwise -- as in the single-track SRT; the invariant counts it either way."""
    rendered = {}
    for name, lines in group_by_speaker(subtitles, speakers, labels, lanes=lanes).items():
        shown = [line for line in lines if empty_cues or has_text(line.get("text"))]
        segments = [
            SrtSegment(
                index=position + 1,
                start=float(line["start"]),
                end=float(line["end"]),
                text=str(line.get("text") or ""),
            )
            for position, line in enumerate(shown)
        ]
        rendered[name] = render_srt(segments)
    return rendered


def check_completeness(
    subtitles: Sequence[Mapping[str, object]],
    groups: Mapping[str, Sequence[Mapping[str, object]]],
) -> list[int]:
    """Indices of source lines that reached no track. Must always be empty.

    This is the export's actual acceptance test -- accuracy is a metric, this is
    a bug. Returned rather than asserted so a caller can report *which* lines.
    """
    seen = {id(line) for lines in groups.values() for line in lines}
    return [position for position, line in enumerate(subtitles) if id(line) not in seen]


def render_ass(
    subtitles: Sequence[Mapping[str, object]],
    speakers: Sequence[SegmentSpeaker],
    labels: Mapping[int, str] | None = None,
    *,
    lanes: bool,
) -> str:
    """One ASS file with every line, styled by speaker (`subtitles.speaker_styles`: colours by person; small tracks,
    `other` and the 「其他」 lanes grey; a lane's line names its own track in the Name field).

    Overlapping speech needs no special handling here: two events may share a
    time range, which is exactly what a single SRT track cannot express.
    """
    found = _grouped(subtitles, speakers, labels, lanes=False)
    shown = speaker_styles.look(_events(found.lines), with_lanes=lanes, grey=(FALLBACK_TRACK,),
                                seconds=found.seconds, people=found.people)
    names = list(_onto_lanes(found).lines if lanes else found.lines)  # the files' reading order, `other` last
    return ass.render({name: shown.colour[name] for name in names},
                      [(float(line["start"]), float(line["end"]), shown.style_of[group],
                        str(line.get("text", "")).replace(chr(10), " "),
                        group if shown.style_of[group] != group else "")
                       for group, lines in found.lines.items() for line in lines])
