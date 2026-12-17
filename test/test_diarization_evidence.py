"""The evidence sidecar: what it holds, where it lives, and how it fails.

⚠ Every consumer of this file is an extra -- a hint, a veto's input, a proofreading mark -- so a
missing or corrupt sidecar must cost that extra and never the run. These pin that.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from finesub.speech.diarization.evidence import (
    SUFFIX,
    ClusterEvidence,
    evidence_path,
    read_if_present,
)


def _sample():
    return ClusterEvidence(
        soft=np.array([[[0.9, 0.1], [0.2, 0.8]]], dtype=np.float32),
        centroids=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        native_activity=np.array([[1, 0], [1, 1], [0, 1]], dtype=np.int8),
        native_step=0.02,
    )


def test_a_round_trip_keeps_every_field(tmp_path):
    original = _sample()
    original.save(tmp_path / "x.npz")
    loaded = ClusterEvidence.load(tmp_path / "x.npz")

    assert np.array_equal(loaded.soft, original.soft)
    assert np.array_equal(loaded.centroids, original.centroids)
    assert np.array_equal(loaded.native_activity, original.native_activity)
    assert loaded.native_step == original.native_step


def test_the_native_activity_is_stored_as_int8(tmp_path):
    """⚠ It is 0/1 over 120k frames for a 40-minute file; float32 would be four times the size."""
    _sample().save(tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz") as data:
        assert data["native_activity"].dtype == np.int8


def test_the_sidecar_sits_beside_the_timeline():
    assert evidence_path("/out/clip/clip-diar.json").name == "clip" + SUFFIX
    assert evidence_path("/out/clip/clip-diar.json").parent.as_posix().endswith("/out/clip")


def test_a_missing_or_unreadable_sidecar_reads_as_absent(tmp_path):
    """Fail-soft: the consumers are extras, and deleting the file is how you recompute it."""
    assert read_if_present(tmp_path / "nothing.npz") is None

    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not an npz at all")
    assert read_if_present(broken) is None


def test_the_evidence_file_is_removable_not_a_record():
    """It is reproducible from the audio, unlike the timeline beside it."""
    from finesub_bootstrap.artifacts import RECORD_SUFFIXES, REMOVABLE_SUFFIXES

    assert SUFFIX in REMOVABLE_SUFFIXES
    assert SUFFIX not in RECORD_SUFFIXES
    assert "-diar.json" in RECORD_SUFFIXES, "while the timeline it belongs to is a record"


def test_the_sidecar_refuses_a_timeline_it_did_not_come_from(tmp_path):
    """The columns are track ids, so beside another partition they are confidently wrong.

    ⚠ Reachable without anyone doing anything odd: the sidecar is registered as removable and
    `-diar.json` is reused on existence, so the two files expire independently.
    """
    from finesub.speech.diarization.evidence import timeline_key
    from finesub.speech.diarization.segments import TrackSegment

    tracks = [TrackSegment(0, 0.0, 1.0), TrackSegment(1, 1.0, 2.0), TrackSegment(0, 3.0, 4.0)]
    replace(_sample(), timeline=timeline_key(tracks)).save(tmp_path / "e.npz")

    assert read_if_present(tmp_path / "e.npz", tracks=tracks) is not None
    assert read_if_present(tmp_path / "e.npz", tracks=tracks[:2]) is None, \
        "a different partition must read as no evidence at all"
    assert read_if_present(tmp_path / "e.npz") is not None, \
        "a caller that does not offer a timeline still gets the file"


def test_a_sidecar_with_no_binding_is_not_trusted(tmp_path):
    """Nobody can check its columns, so it is treated as absent rather than as probably fine."""
    from finesub.speech.diarization.segments import TrackSegment

    _sample().save(tmp_path / "e.npz")  # saved without a timeline

    assert read_if_present(tmp_path / "e.npz") is not None
    assert read_if_present(tmp_path / "e.npz", tracks=[TrackSegment(0, 0.0, 1.0)]) is None


def test_the_sidecar_is_not_a_pickle(tmp_path):
    """These files travel between users inside `out/<stem>/`; reading one must not execute code."""
    import numpy as np

    replace(_sample(), single_speaker_log_bayes=1.0, log_bayes_embeddings=2).save(tmp_path / "e.npz")

    with np.load(tmp_path / "e.npz", allow_pickle=False) as data:
        assert all(data[key].dtype.kind != "O" for key in data.files), "every field a plain array"


def test_the_log_bayes_total_travels_with_its_divisor(tmp_path):
    """It is a sum over the embeddings, so without the count it is unreadable across files."""
    replace(_sample(), single_speaker_log_bayes=240.0, log_bayes_embeddings=120).save(
        tmp_path / "e.npz")
    loaded = ClusterEvidence.load(tmp_path / "e.npz")

    assert loaded.single_speaker_log_bayes == 240.0
    assert loaded.log_bayes_embeddings == 120
