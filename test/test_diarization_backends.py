"""The backend seam: what must hold before a second diarization model can enter.

Everything downstream of the timeline reads only `(frames, speakers)` activity and `TrackSegment`,
so adding a backend should touch `stage.py` and nothing else. These pin the four things that make
that true, and the artifact rule the owner set on 2026-09-19: a cached timeline is NOT invalidated
by asking for a different backend -- backend identity is provenance, it warns.
"""

from __future__ import annotations

import json

import pytest

from finesub.speech.diarization import stage as diarization
from finesub.speech.diarization.segments import TrackSegment


def _result(backend: str) -> diarization.DiarizationResult:
    return diarization.DiarizationResult(
        tracks=(TrackSegment(0, 0.0, 1.0), TrackSegment(1, 1.0, 2.0)),
        frame_seconds=0.08,
        overlap=0.0,
        backend=backend,
    )


# --- the registry ---------------------------------------------------------------------------

def test_the_default_backend_lives_in_the_stage_and_not_in_argparse():
    """`README_DEV.md` 开发原则: one copy of a default, in the backend.

    The front end passes `None`; this is what answers. A second copy in argparse is what
    `test_option_defaults` exists to stop, and it would silently win over config.
    """
    from finesub.pipeline import build_parser

    assert build_parser().parse_args(["clip.wav"]).diarize_backend is None
    assert diarization.resolve_backend(None).name == diarization.DEFAULT_BACKEND


def test_an_unknown_backend_names_the_ones_that_exist():
    with pytest.raises(ValueError) as error:
        diarization.resolve_backend("whisper-x")
    assert "nemotron3" in str(error.value)


def test_every_backend_declares_its_own_frame_rate():
    """Each backend says what grid its activity is on.

    ⚠ Until 2026-09-20 every backend sat at 80 ms and this test pinned the SET to `{0.08}`, which
    read as a property of the format. It was a fact about the models: Nemotron-3 hands over 20 ms,
    so the pin is per backend. The schema
    survives it because `-diar.json` records `frame_seconds` and `from_payload` reads it back --
    which is the reason this field is on `Backend` at all.
    """
    for backend in diarization.BACKENDS.values():
        assert backend.frame_seconds > 0
        assert backend.model, f"{backend.name} must name what produced the timeline"
    assert diarization.BACKENDS["nemotron3"].frame_seconds == 0.02


# --- the artifact carries which backend made it ----------------------------------------------

def test_the_timeline_records_the_backend_and_its_model():
    payload = _result("nemotron3").to_payload(artifacts_revision="r1", parameters={})
    assert payload["metadata"]["backend"] == "nemotron3"
    assert payload["metadata"]["model"] == diarization.BACKENDS["nemotron3"].model
    assert diarization.DiarizationResult.from_payload(payload).backend == "nemotron3"


def test_a_retired_backend_resolves_to_the_model_it_ran():
    """A resumed timeline from a removed backend records its own model, not another's.

    `-diar-rows.json` is a RECORD artifact nobody cleans up; before `RETIRED_MODELS` an unknown
    name fell back to Sortformer's checkpoint and a resumed DiariZen task would have kept that
    wrong provenance for good.
    """
    assert diarization.model_for("diarizen") == "BUT-FIT/diarizen-wavlm-large-s80-md-v2"
    assert diarization.model_for("sortformer") == "nvidia/diar_streaming_sortformer_4spk-v2.1"
    assert diarization.model_for("never-existed") == "unknown"
    for name, backend in diarization.BACKENDS.items():
        assert diarization.model_for(name) == backend.model


def test_a_timeline_written_before_backends_existed_still_reads():
    """Those files have no `backend` key and were all Sortformer's."""
    legacy = {
        "metadata": {"model": diarization.RETIRED_MODELS["sortformer"], "parameters": {}},
        "tracks": [{"track": 0, "start": 0.0, "end": 1.0}],
    }
    assert diarization.DiarizationResult.from_payload(legacy).backend == "sortformer"


# --- the owner's rule: a cached timeline is reused, with a warning --------------------------

def test_a_cached_timeline_from_another_backend_is_reused_and_warned_about(tmp_path, capsys):
    """Owner 2026-09-19: asking for a different backend does not expire the artifact.

    It is neither corrupt nor unreadable, so by the repository's reuse rule it stays -- the way to
    recompute is to delete it, as for every other stage. The warning is the whole point: serving a
    Sortformer timeline to a run whose command line said `nemotron3` is the part nobody would spot.
    """
    from finesub import stages

    path = tmp_path / "clip-diar.json"
    path.write_text(
        json.dumps(_result("sortformer").to_payload(artifacts_revision="", parameters={})),
        encoding="utf-8",
    )

    stages._warn_on_backend_mismatch(path, "nemotron3", diarization)
    warning = capsys.readouterr().err
    assert "sortformer" in warning and "nemotron3" in warning
    assert "Delete it" in warning, "the warning has to say how to get the other backend's answer"

    path.write_text(
        json.dumps(_result("nemotron3").to_payload(artifacts_revision="", parameters={})),
        encoding="utf-8",
    )
    stages._warn_on_backend_mismatch(path, "nemotron3", diarization)
    assert capsys.readouterr().err == "", "no warning when the cache is what was asked for"

    stages._warn_on_backend_mismatch(path, None, diarization)
    assert capsys.readouterr().err == "", "nobody asked for a backend, so nothing to disagree with"


def test_an_unreadable_timeline_does_not_make_the_warning_the_error(tmp_path, capsys):
    """The consumer reports a broken cache properly; this probe must not pre-empt it."""
    from finesub import stages

    path = tmp_path / "broken-diar.json"
    path.write_text("{not json", encoding="utf-8")
    stages._warn_on_backend_mismatch(path, "nemotron3", diarization)
    assert capsys.readouterr().err == ""


def test_a_cache_from_the_other_backend_is_quiet_unless_a_backend_was_named(tmp_path, capsys):
    """⚠ The default is environment-dependent, so an implicit mismatch is not a warning.

    The default has moved more than once. If that printed a warning, every older task's resume
    would say "produced by diarizen, not nemotron3" for a run where nothing on the command line
    named a backend -- which is exactly what the resume rule covers: current parameters do not
    retroactively redefine finished stages. The cached timeline here is from a backend this build
    no longer has, which is the realistic case.

    An earlier version of this test asserted the opposite, on the reasoning that a default is an
    answer too. That was right while the default was a constant and wrong once it became a probe.
    """
    from finesub import stages

    path = tmp_path / "clip-diar.json"
    result = diarization.DiarizationResult(tracks=(), frame_seconds=0.08, overlap=0.0,
                                           backend="diarizen")
    diarization.write_timeline(result, path)

    stages._warn_on_backend_mismatch(path, None, diarization)
    assert capsys.readouterr().err == "", "nobody asked for nemotron3; the default did"

    stages._warn_on_backend_mismatch(path, "nemotron3", diarization)
    captured = capsys.readouterr().err
    assert "diarizen" in captured and "nemotron3" in captured, "a NAMED backend still warns"
    assert "Delete it to recompute" in captured
