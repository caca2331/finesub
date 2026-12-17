"""Tile a long file's feature frames into bounded front-end calls (`nemotron3_model`).

Kept torch-free so the default suite can cover it: this decides which audio each front-end call
sees and which of its frames are kept, and getting it wrong is silent -- the run still produces a
timeline, just one whose frames no longer line up with the whole-file grid.

The streaming Sortformer loop that used to share this module was removed 2026-12-13
(tag `archive/diarizen-sortformer/last`).
"""

from __future__ import annotations

from dataclasses import dataclass


#: The front end's hop at 16 kHz: one feature frame per 10 ms.
FEATURE_HOP_SAMPLES = 160
#: The front end pads its output to a multiple of this; padded frames are zeros.
FEATURE_PAD_TO = 16


def feature_frame_counts(samples: int) -> tuple[int, int]:
    """``(total, valid)`` feature frames the front end returns for `samples` of audio.

    The STFT is centred, so `samples` give ``samples // hop + 1`` frames, padded up to a multiple of
    `FEATURE_PAD_TO`; the front end reports ``samples // hop`` of them as valid. Checked against the
    exported artifact on fourteen lengths from 1 sample to 5,065,295.
    """
    valid = samples // FEATURE_HOP_SAMPLES
    total = -(-(valid + 1) // FEATURE_PAD_TO) * FEATURE_PAD_TO
    return total, valid


@dataclass(frozen=True)
class FeatureSegment:
    """One call to the front end on a long file.

    The audio handed over is ``[sample_start, sample_end)``; of the frames that call returns, keep
    ``[keep_from, keep_from + frame_count)``, which land at whole-file frames
    ``[frame_start, frame_start + frame_count)``.
    """

    sample_start: int
    sample_end: int
    keep_from: int
    frame_start: int
    frame_count: int


def feature_segments(
    samples: int,
    *,
    segment_frames: int = 60_000,
    context_frames: int = 1_000,
) -> list[FeatureSegment]:
    """Tile the valid feature frames of a long file into bounded front-end calls.

    Each call gets `context_frames` of real audio on both sides of what it keeps, so no kept frame is
    within reach of that call's own edge padding (the STFT window is 512 samples, about three frames; the
    default ten seconds of context is deliberately far more). At the very start and end of the file there
    is no audio to borrow -- but the whole-file call pads exactly the same edges, so those frames are
    computed from the same samples either way.

    Frames past `valid` are the front end's zero padding and are not produced here; the caller fills them.
    Every boundary is a multiple of the hop, which is what keeps a segment's frame grid on the whole file's:
    context that is not a multiple of the hop shifts every frame by a fraction and nothing matches at all.
    """
    if segment_frames <= 0 or context_frames < 0:
        raise ValueError("segment_frames must be positive and context_frames non-negative")
    _, valid = feature_frame_counts(samples)
    hop = FEATURE_HOP_SAMPLES
    out = []
    for frame_start in range(0, valid, segment_frames):
        frame_end = min(frame_start + segment_frames, valid)
        first_frame = max(0, frame_start - context_frames)
        sample_start = first_frame * hop
        sample_end = min(samples, (frame_end + context_frames) * hop)
        out.append(
            FeatureSegment(
                sample_start=sample_start,
                sample_end=sample_end,
                keep_from=frame_start - first_frame,
                frame_start=frame_start,
                frame_count=frame_end - frame_start,
            )
        )
    return out
