"""Voiceprint-confidence marks on `moss-diarization-aligner`'s lines, for the speaker judge (owner 2026-12-15): a line
whose voice sounds like another label of its part is marked low, with that label as its alternative; the stage
carries the mark on the line (`line_groups.SPEAKER_VOICE`) and the joint rows give it to the judge as
`extras["voice"]`, shown as 「声纹置信度低，像 sN」 (`speaker_judge.prompt`).

Each part of the forced decode is scored alone, on the picks it made. A line's voiceprint (`relink.Prints`) is
compared with the centroid of the part's other lines of its own pick and with each other pick's centroid, weighted as
`relink.centroids` weighs a label's (clean seconds capped at `relink.WEIGHT_CAP`; a pick under `relink.MIN_LABEL`
clean seconds, the line's own left out, has none): the value is the first cosine minus the best of the others. A
line of at least MIN_SECONDS, scored in the part the stitched labels keep it from (`stitch`'s hand-over, or the first
part holding a line no part keeps), is marked when the value is below LOW. Its alternative is the final label (after the parts are
linked) most of the other pick's kept lines ended with; a line whose alternative is its own final label, or the
unknown speaker, is not marked.

The cut and the wording were measured on the speaker judge (the voice-marks A/B, in the maintainer's private
reports): below -0.20 about seven in ten lines were on the wrong label, and the alternative was the right person on
about nine in ten of those. A mid tier (-0.20 to -0.06) fixed nothing there and is not shown.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

#: A line below this value is marked low.
LOW = -0.20
#: Shorter lines are not marked: their voiceprints swing too much.
MIN_SECONDS = 1.0


def marks(lines: Sequence[Mapping[str, Any]], parts: Sequence[Mapping[str, Any]], speakers: Sequence[str],
          kept: Mapping[int, int], pcm: np.ndarray, embed) -> dict[int, str]:
    """{line index: its alternative's final label} for the marked lines; `parts` as `forced.Part.as_dict` gives them,
    `speakers` each line's final label, `kept` {line index: the index in `parts` of the part its label was kept
    from}, `pcm` the source's int16 samples at `relink.SR`."""
    from ..relink import Prints

    prints = Prints(pcm, embed)
    vecs: dict[int, np.ndarray] = {}
    clean: dict[int, float] = {}
    for i, line in enumerate(lines):
        got = prints.of(line, lines)
        if got is not None and got[1] > 0:
            vecs[i], clean[i] = got
    return scored(lines, parts, speakers, kept, vecs, clean)


def scored(lines: Sequence[Mapping[str, Any]], parts: Sequence[Mapping[str, Any]], speakers: Sequence[str],
           kept: Mapping[int, int], vecs: Mapping[int, np.ndarray], clean: Mapping[int, float]) -> dict[int, str]:
    """`marks` from the lines' voiceprints and clean seconds (by line index; a line without one is not scored)."""
    from ..model import UNKNOWN_SPEAKER

    out: dict[int, str] = {}
    for p_i, part in enumerate(parts):
        picks = {r["row"]: str(r["pick"]) for r in part["rows"]}
        here = [k for k in picks if kept.get(k) == p_i]
        final = {}
        for pick in set(picks.values()):
            mine = [speakers[k] for k in here if picks[k] == pick] or [speakers[k] for k in picks if picks[k] == pick]
            final[pick] = Counter(mine).most_common(1)[0][0]
        fits = _fits(sorted(picks), picks, vecs, clean)
        for k in here:
            if k not in fits or lines[k]["end"] - lines[k]["start"] < MIN_SECONDS:
                continue
            value, other = fits[k]
            alternative = final[other]
            if value < LOW and alternative not in (speakers[k], UNKNOWN_SPEAKER):
                out[k] = alternative
    return out


def _fits(rows: list[int], picks: Mapping[int, str], vecs: Mapping[int, np.ndarray],
          clean: Mapping[int, float]) -> dict[int, tuple[float, str]]:
    """Per line of the part with a voiceprint: (cosine to its pick's centroid without it minus the best cosine to
    another pick's, that pick)."""
    from ..relink import MIN_LABEL, WEIGHT_CAP

    sums: dict[str, np.ndarray] = {}
    weights: dict[str, float] = defaultdict(float)
    for r in rows:
        if r in vecs:
            w = min(float(clean[r]), WEIGHT_CAP)
            sums[picks[r]] = sums.get(picks[r], 0) + w * vecs[r]
            weights[picks[r]] += w
    out = {}
    for r in rows:
        if r not in vecs:
            continue
        own, w = picks[r], min(float(clean[r]), WEIGHT_CAP)
        if weights[own] - w < MIN_LABEL:
            continue
        others = {p: float(_unit(sums[p]) @ vecs[r]) for p in sums if p != own and weights[p] >= MIN_LABEL}
        if not others:
            continue
        best = max(others, key=others.get)
        out[r] = (float(_unit(sums[own] - w * vecs[r]) @ vecs[r]) - others[best], best)
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)
