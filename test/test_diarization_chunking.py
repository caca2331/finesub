"""Long-file featurizing geometry for Nemotron-3's front end (`chunking.py`).

The streaming Sortformer loop's window tests left with it (2026-12-13, tag
`archive/diarizen-sortformer/last`).
"""

from __future__ import annotations

# -- long-file featurizing ----------------------------------------------------------------------
#
# The front end's intermediates cost 2.50 GiB per hour of audio, so an eleven-hour file cannot be
# featurized in one call. These pin the geometry that splits it. The failure they guard is silent:
# a segment whose frame grid sits a fraction of a hop off the whole file's still produces plausible
# features, and every one of them is wrong.

from finesub.speech.diarization.chunking import (
    FEATURE_HOP_SAMPLES,
    FEATURE_PAD_TO,
    feature_frame_counts,
    feature_segments,
)

#: (samples, total, valid) read off the exported front end itself, not derived.
MEASURED_FRAME_COUNTS = [
    (1, 16, 0), (159, 16, 0), (160, 16, 1), (161, 16, 1), (320, 16, 2),
    (16000, 112, 100), (16159, 112, 100), (16160, 112, 101), (16161, 112, 101),
    # 2560 samples are exactly 16 hops: 16 valid frames, but the centred STFT yields a 17th, so the
    # padding goes to 32, not 16. Deriving total from `valid` alone gets this wrong.
    (2560, 32, 16), (2561, 32, 16), (5065295, 31664, 31658), (480000, 3008, 3000), (480001, 3008, 3000),
]


def test_frame_counts_match_the_exported_front_end():
    for samples, total, valid in MEASURED_FRAME_COUNTS:
        assert feature_frame_counts(samples) == (total, valid), samples


def _long(hours=11.0):
    return int(hours * 3600 * 16000)


def test_segments_tile_the_valid_frames_with_no_gap_or_overlap():
    samples = _long()
    _, valid = feature_frame_counts(samples)
    frames = 0
    for segment in feature_segments(samples):
        assert segment.frame_start == frames, "every segment starts where the previous one stopped"
        frames += segment.frame_count
    assert frames == valid


def test_every_kept_frame_is_inside_its_own_calls_valid_frames():
    # A call zero-pads the frames past its own valid length; keeping one of those would write padding
    # into the middle of the file.
    samples = _long()
    for segment in feature_segments(samples):
        _, call_valid = feature_frame_counts(segment.sample_end - segment.sample_start)
        assert segment.keep_from + segment.frame_count <= call_valid, segment


def test_segment_frame_grid_sits_on_the_whole_files_grid():
    # Context that is not a multiple of the hop shifts every frame by a fraction: nothing matches.
    samples = _long() + 12345
    for segment in feature_segments(samples):
        assert segment.sample_start % FEATURE_HOP_SAMPLES == 0, segment
        assert segment.sample_start // FEATURE_HOP_SAMPLES + segment.keep_from == segment.frame_start, segment


def test_context_is_clamped_at_the_ends_of_the_file():
    samples = _long(1.0)
    segments = feature_segments(samples, segment_frames=60_000, context_frames=1_000)
    assert segments[0].sample_start == 0 and segments[0].keep_from == 0, "nothing to borrow before the start"
    assert segments[-1].sample_end == samples, "nothing to borrow after the end"
    assert all(s.keep_from == 1_000 for s in segments[1:]), "interior segments carry full left context"


def test_a_file_shorter_than_one_segment_is_one_call():
    segments = feature_segments(16000 * 60, segment_frames=60_000)
    assert len(segments) == 1 and segments[0].sample_start == 0


def test_segment_geometry_rejects_nonsense():
    import pytest

    with pytest.raises(ValueError):
        feature_segments(160_000, segment_frames=0)
    with pytest.raises(ValueError):
        feature_segments(160_000, context_frames=-1)


def test_padding_constant_is_what_the_front_end_pads_to():
    assert all(total % FEATURE_PAD_TO == 0 for _, total, _ in MEASURED_FRAME_COUNTS)
