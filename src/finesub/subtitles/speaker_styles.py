"""How the speakers look in the subtitle files: which are grey, which colour each person takes, and which small
tracks share a 「其他」 lane (owner 2026-12-18).

The input is the subtitle file's lines as `(label, start, end)`, the label as the `spk` column shows its lead (`s3`,
`s3-Ema`, a name a person wrote) or a speaker export's group name.

- A *small* track talks under `SMALL_SECONDS` and under `SMALL_SHARE` of the whole file's talk. Talk counts only the
  lines a track leads (the `spk` cell's first member), the whole file's being every line with a speaker -- overlaps
  added, lines with none (a speaker export's `other`) left out. A file's lines are their leads; a speaker export, whose
  groups also hold the lines a track is second on, passes its leads' talk (`seconds`). A broken time is no talk.
- Colours go by person (`person`): `s1-Ema` and `s11-Ema` are one colour, and a bare track is a person of its own
  (owner 2026-12-18: coloured beside names too, so a main track nobody named still reads apart from the grey small
  ones). A person whose tracks together are small is grey.
- A person holds a colour from their first line to `RECYCLE_AFTER` past their last; the next person takes the first
  colour of `PALETTE` (then the extras) nobody holds then. Grey holds nothing.
- With lanes on, the small tracks nobody named go whole onto lanes `其他1`, `其他2`, …: each, by its first line,
  onto the first lane where every one of its lines is `LANE_GAP` from every line of the other tracks there. Named
  small tracks keep their own. The lanes exist only in the files: the `spk` column keeps the tracks.
"""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

#: A track is small under this much talk (seconds) ...
SMALL_SECONDS = 20.0
#: ... and under this share of the whole file's talk.
SMALL_SHARE = 0.05
#: On one lane, the least gap (seconds) between lines of two different small tracks.
LANE_GAP = 30.0
#: How long (seconds) past a person's last line their colour stays theirs.
RECYCLE_AFTER = 60.0
#: The lanes' names: `其他1`, `其他2`, ...
LANE = "其他"

#: The people's outline colours (RGB), taken in this order: dark, so the white text stays legible.
PALETTE = ("111111", "1E4E8C", "5B3A99", "8C1E3C", "1E6B3A", "8A5A1E", "1E7A7A", "9A2A7A")
#: Grey: a small person, a lane, a line with no speaker beside speakers.
GREY = "7A7A7A"

#: An unnamed track as the product shows it (`product.Product.track_labels`); a person's name never reads so.
_BARE = re.compile(r"s[0-9]+")
_NAMED_TRACK = re.compile(r"s[0-9]+-(.+)", re.DOTALL)

Event = tuple[str, float, float]


def is_named(label: str) -> bool:
    """Whether a label carries a name (`s3-Ema`, a person's name) rather than a bare track (`s3`)."""
    return not _BARE.fullmatch(label)


def person(label: str) -> str:
    """Who a label is, for colours: the name of `s3-Ema`, a person's name itself, a bare track itself."""
    found = _NAMED_TRACK.fullmatch(label)
    return found.group(1) if found else label


def is_small(seconds: float, total: float) -> bool:
    return seconds < SMALL_SECONDS and seconds < SMALL_SHARE * total


def talk(events: Iterable[Event]) -> dict[str, float]:
    """Each label's talk (seconds), in order of first appearance."""
    out: dict[str, float] = {}
    for label, start, end in events:
        out[label] = out.get(label, 0.0) + max(0.0, end - start)
    return out


def _talk(events: Sequence[Event], seconds: Mapping[str, float] | None, leave_out: set[str]) -> tuple[dict, float]:
    """Each label's talk (`seconds` where given, else the events'), every label of `events` in it, and the file's."""
    given = talk(events) if seconds is None else seconds
    out = {label: float(given.get(label, 0.0)) for label in dict.fromkeys(label for label, _, _ in events)}
    return out, sum(amount for label, amount in out.items() if label not in leave_out)


def _apart(one: Sequence[tuple[float, float]], other: Sequence[tuple[float, float]]) -> bool:
    """Whether every line of `one` is `LANE_GAP` from every line of `other` (an overlap is 0 apart)."""
    return all(max(b_start - a_end, a_start - b_end) >= LANE_GAP
               for a_start, a_end in one for b_start, b_end in other)


def lanes(events: Sequence[Event], *, keep: Iterable[str] = (),
          seconds: Mapping[str, float] | None = None) -> dict[str, str]:
    """The small tracks nobody named, each to its lane (`其他N`, skipping a name a label already has); `keep` (a
    speaker export's catch-all) never goes and is no talk; `seconds` as the module docstring says."""
    keep = set(keep)
    seconds, total = _talk(events, seconds, keep)
    small = [label for label in seconds if label not in keep and not is_named(label)
             and is_small(seconds[label], total)]
    lines: dict[str, list[tuple[float, float]]] = {label: [] for label in small}
    for label, start, end in events:
        if label in lines:
            lines[label].append((start, end))
    names = (name for number in range(1, len(seconds) + len(small) + 2)
             if (name := f"{LANE}{number}") not in seconds)
    out: dict[str, str] = {}
    held: list[tuple[str, list[tuple[float, float]]]] = []
    for label in sorted(small, key=lambda label: min(start for start, _ in lines[label])):
        own = lines[label]
        for name, lane in held:
            if _apart(own, lane):
                lane.extend(own)
                break
        else:
            name = next(names)
            held.append((name, list(own)))
        out[label] = name
    return out


def _extra(index: int) -> str:
    """A colour past the palette: dark hues walked by the golden ratio, so neighbours do not repeat soon."""
    hue = (0.07 + index * 0.381966) % 1.0
    red, green, blue = (round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.7, 0.55 if index % 2 else 0.42))
    return f"{red:02X}{green:02X}{blue:02X}"


def _colour_list() -> Iterable[str]:
    yield from PALETTE
    seen, index = {*PALETTE, GREY}, 0
    while True:
        colour, index = _extra(index), index + 1
        if colour not in seen:
            seen.add(colour)
            yield colour


def colours(events: Sequence[Event], *, grey: Iterable[str] = (), seconds: Mapping[str, float] | None = None,
            people: Mapping[str, str] | None = None) -> dict[str, str]:
    """Each label's outline colour (RGB), in order of first appearance; `grey` labels are grey whatever the rest
    are (a speaker export's catch-all) and are no talk. `seconds` as the module docstring
    says; `people` says who a label is where its name was cut or suffixed for a file (else `person`). People come
    in order of their first line, ties in order of first appearance."""
    grey = set(grey)
    seconds, total = _talk(events, seconds, grey)
    who_is = {label: (people or {}).get(label) or person(label) for label in seconds}
    amount: dict[str, float] = {}
    span: dict[str, list[float]] = {}
    for label, start, end in events:
        if label in grey:
            continue
        who = who_is[label]
        first, last = span.get(who, [start, end])
        span[who] = [min(first, start), max(last, end)]
    for label, value in seconds.items():
        if label not in grey:
            amount[who_is[label]] = amount.get(who_is[label], 0.0) + value
    shaded = {who for who, value in amount.items() if is_small(value, total)}

    def is_grey(label: str) -> bool:
        return label in grey or who_is[label] in shaded

    held: list[tuple[str, float]] = []  # (colour, held until)
    of_person: dict[str, str] = {}
    for who in sorted(dict.fromkeys(who_is[label] for label in seconds if not is_grey(label)),
                      key=lambda who: span[who][0]):
        first, last = span[who]
        busy = {colour for colour, until in held if until > first}
        colour = next(colour for colour in _colour_list() if colour not in busy)
        held.append((colour, last + RECYCLE_AFTER))
        of_person[who] = colour
    return {label: GREY if is_grey(label) else of_person[who_is[label]] for label in seconds}


@dataclass(frozen=True)
class Look:
    """A file's speaker styles: each label's style name (`style_of`; a lane's name for a small track on one) and
    each style's colour (`colour`), styles in order of first appearance."""

    style_of: Mapping[str, str]
    colour: Mapping[str, str]


def look(events: Sequence[Event], *, with_lanes: bool, grey: Iterable[str] = (),
         seconds: Mapping[str, float] | None = None, people: Mapping[str, str] | None = None) -> Look:
    """The styles of a file whose lines are `events`: `colours`, and with `with_lanes` the `lanes`; `grey`,
    `seconds` and `people` as there."""
    grey = tuple(grey)
    own = colours(events, grey=grey, seconds=seconds, people=people)
    placed = lanes(events, keep=grey, seconds=seconds) if with_lanes else {}
    style_of = {label: placed.get(label, label) for label in own}
    colour: dict[str, str] = {}
    for label, style in style_of.items():
        colour.setdefault(style, GREY if style in placed.values() else own[label])
    return Look(style_of, colour)
