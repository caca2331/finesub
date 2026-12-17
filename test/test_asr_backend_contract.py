"""The ASR backend seam: declared options, per-backend acceptance, and the loop's use.

`asr_backend` is the one declaration; these tests are what make it binding.
The second-backend fakes exist because with CTranslate2 as the only real
backend every "all backends agree" check is green by construction -- a guard
has to be shown to go red before its green means anything.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from finesub.speech.recognition import asr_backend

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"


def _load(target: str):
    module_name, _, attribute = target.partition(":")
    return getattr(importlib.import_module(module_name), attribute)


@pytest.mark.parametrize("name", sorted(asr_backend.BACKENDS))
def test_every_registered_backend_holds_the_contract(name: str) -> None:
    if name == "fw-refine":
        pytest.importorskip("faster_whisper")
    else:
        pytest.importorskip("scipy")
    backend = _load(asr_backend.BACKENDS[name])

    assert asr_backend.contract_violations(backend) == []


def test_mlx_rejects_unknown_and_beam_before_runtime_load():
    pytest.importorskip("scipy")
    from finesub.speech.recognition.mlx_refine_backend import MlxRefineModel

    model = MlxRefineModel.__new__(MlxRefineModel)
    for option in ("beam_size", "best_of", "condition_on_previous_text", "typo"):
        with pytest.raises(TypeError, match="does not implement"):
            model.transcribe_wt(None, **{option: 1})
    assert not asr_backend.supports(model, asr_backend.BEAM)
    assert not asr_backend.supports(model, asr_backend.BATCH_DECODE)


def test_mlx_routing_respects_explicit_cpu_and_source_platform(monkeypatch):
    from finesub.speech.runtime import device
    monkeypatch.setattr(device, "is_apple_silicon", lambda: True)
    monkeypatch.setenv("FINESUB_ASR_BACKEND", "auto")
    assert asr_backend.resolve_backend() == "mlx-refine"
    assert asr_backend.resolve_backend("cpu") == "fw-refine"
    assert asr_backend.resolve_backend(gpu_tier="cpu") == "fw-refine"
    assert asr_backend.resolve_backend(" CPU ") == "fw-refine"  # the device resolver accepts this spelling too
    monkeypatch.setenv("FINESUB_ASR_BACKEND", "fw-refine")
    assert asr_backend.resolve_backend() == "fw-refine"
    monkeypatch.setattr(device, "is_apple_silicon", lambda: False)
    monkeypatch.setenv("FINESUB_ASR_BACKEND", "auto")
    assert asr_backend.resolve_backend() == "fw-refine"
    monkeypatch.setenv("FINESUB_ASR_BACKEND", "mlx-refine")
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        asr_backend.resolve_backend()


@pytest.mark.parametrize("tokens,kept,seek_after,whole_window", [
    # No EOT: the decode hit the length limit. The unfinished tail is kept and
    # the whole window consumed, as the CT2 backend does.
    ((200, 1, 205, 205, 2), 5, 6000, True),
    ((200, 1), 2, 6000, True),
    # EOT after a complete segment: upstream's -- the tail is dropped, seek
    # goes back to the last timestamp, and the trace gives it no span.
    ((200, 1, 205, 205, 2, 100), 3, 3010, False),
    # EOT with no timestamp pair: one segment, aligned up to the EOT query;
    # not the whole window, so upstream moves seek back to the last word's end.
    ((200, 1, 100), 2, 6000, False),
])
def test_mlx_seek_matches_ct2_for_length_limit_and_early_eot(tokens, kept, seek_after, whole_window):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from finesub.speech.recognition.mlx_refine_backend import MlxDecodeTrace, MlxRefineModel, _trace_spans

    tokenizer = SimpleNamespace(eot=100, timestamp_begin=200)
    trace = MlxDecodeTrace(tokens, tuple(-0.1 for _ in tokens),
                           np.zeros((len(tokens), 2, 1500)), np.zeros(1700))
    model = MlxRefineModel.__new__(MlxRefineModel)
    model._latest_trace = trace
    spans = _trace_spans(trace, tokenizer)
    decoded = np.array([t for t in tokens if t != tokenizer.eot])
    segments, seek, full_window = model._split_window(
        decoded, tokenizer, lambda **kw: kw, None, 30., 30., 3000, 3000, 2, .02)
    assert (seek, full_window) == (seek_after, whole_window)
    assert len(segments) == len(spans)
    assert sum(len(s["tokens"]) for s in segments) == kept
    for segment, span in zip(segments, spans):
        assert tuple(segment["tokens"]) == tuple(decoded[span.token_start:span.token_end + 1])
    assert spans[-1].unfinished is (tokens[-1] != tokenizer.eot)
    if whole_window:
        assert segments[-1]["end"] == 60.
    if tokens[-1] == tokenizer.eot and kept == len(decoded):
        assert spans[-1].tokens[-1] == tokenizer.eot
        assert trace.token_logprobs[spans[-1].token_end] == -0.1


def test_mlx_seek_skips_only_substride_redecode():
    from finesub.speech.recognition.mlx_seek import adapt_seek_source

    # Exercise the adapted loop before decoding, independently of Metal.
    source = """def run(seek_clip_start, seek, segment_size, input_stride=2):
    mel = range(seek + segment_size)
    if segment_size:
        for seek_clip_start, seek_clip_end in [(seek_clip_start, len(mel))]:
            while seek < seek_clip_end:
                mel_segment = mel[seek : seek + segment_size]
                return len(mel_segment)
                timestamp_tokens = tokens >= tokenizer.timestamp_begin
                if word_timestamps:
                    add_word_timestamps(
                    )
"""
    namespace = {}
    exec(adapt_seek_source(source), namespace)
    run = namespace["run"]
    assert run(0, 120, 1) is None
    assert run(0, 120, 2) == 2
    assert run(120, 120, 1) == 1


def test_mlx_seek_source_rejects_unverified_shape():
    from finesub.speech.recognition.mlx_seek import adapt_seek_source

    with pytest.raises(RuntimeError, match="seek contract changed"):
        adapt_seek_source("def transcribe(): pass")


@pytest.mark.parametrize("early_eot", [False, True])
def test_mlx_adapter_uses_shared_confidence_and_retains_unfinished_word(monkeypatch, early_eot):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from finesub.speech.recognition import mlx_refine_backend as backend

    class Tokenizer:
        eot, timestamp_begin, language = 100, 200, "en"

        def decode_with_timestamps(self, tokens):
            return "".join(f"<|{(t-200)*.02:.2f}|>" if t >= 200 else
                           {1: " Hello", 2: " world"}.get(t, "") for t in tokens)

    model = backend.MlxRefineModel.__new__(backend.MlxRefineModel)
    model.refine_frames = 0
    model._detect_disfluencies = model._collect_attention_signals = False
    model._collect_refine_signals = True
    tokens = (200, 1, 2, 100) if early_eot else (200, 1, 2)
    probs = (-9., -.1, -.3, -.2) if early_eot else (-9., -.1, -.3)
    model._latest_trace = backend.MlxDecodeTrace(tokens, probs,
                                                np.zeros((len(tokens), 2, 20)), np.zeros(240))
    monkeypatch.setattr(model, "_alignment", lambda *_a, **_kw:
                        ([(0, 0), (1, 1), (2, 2), (3 if early_eot else 2, 3)], np.ones((len(tokens), 20))))
    aligned = model._align_trace([{"tokens": [200, 1, 2]}], Tokenizer(), 40)
    assert [w["word"] for w in aligned[0].words] == ["Hello", "world"]
    assert aligned[0].words[-1]["confidence"] == .741
    assert any(event["type"] == "unfinished" for event in aligned[0].events) is not early_eot


def test_hardware_acceptance_counts_internal_teacher_force():
    from tools.hw_acceptance.score import rescue_comparison

    result = rescue_comparison({"refine_teacher_force_windows": 2, "alignment_retries": 99}, {"refine_teacher_force_windows": 3})
    assert result["refine_fallback"] == {"reference": 2, "candidate": 3}
    assert rescue_comparison({"alignment_retries": 7}, {})["refine_fallback"] == {"reference": None, "candidate": None}


@pytest.mark.parametrize("forced", [False, True])
def test_ct2_refine_window_counter_excludes_explicit_forcing(monkeypatch, forced):
    pytest.importorskip("faster_whisper")
    from finesub.speech.recognition import fw_refine_backend as fw

    model = fw.RefinedWhisperModel.__new__(fw.RefinedWhisperModel)
    model._force_teacher_force, model.refine_fallback_count = forced, 0
    model.refine_eligible_count = 0
    model._align_pending_segments = lambda *_: None
    monkeypatch.setattr(fw.WhisperModel, "add_word_timestamps", lambda *_: None)
    model.add_word_timestamps([], None, None, 10, "", "", 0.)
    assert model.refine_fallback_count == int(not forced)
    assert model.refine_eligible_count == int(not forced)


@pytest.mark.parametrize("forced", [False, True])
def test_mlx_refine_window_counter_excludes_explicit_forcing(forced):
    from collections import Counter

    pytest.importorskip("scipy")
    from finesub.speech.recognition import mlx_refine_backend as mlx

    model = mlx.MlxRefineModel.__new__(mlx.MlxRefineModel)
    model._force_teacher_force, model.refine_fallback_count = forced, 0
    model.teacher_force_count, model.fallback_reasons = 0, Counter()
    model._align_trace = lambda *_: None
    model._last_fallback_reason = "test"
    model._add_word_timestamps(lambda **_: None, segments=[], tokenizer=None, num_frames=10)
    assert model.refine_fallback_count == int(not forced)


def test_default_mlx_weights_prepare_uses_resolved_repository(monkeypatch):
    from finesub.speech.recognition import vad_asr_stage
    calls = []
    monkeypatch.setattr(vad_asr_stage.hf_weights, "prepare", lambda name: calls.append(name))
    vad_asr_stage.ensure_asr_weights(asr_backend.resolve_model_name(asr_backend.DEFAULT_MODEL, "mlx-refine"))
    assert calls == ["whisper-mlx"]


def test_model_aliases_and_directories(tmp_path):
    assert asr_backend.resolve_model_name("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "mlx-refine") == asr_backend.MLX_DEFAULT_MODEL
    for alias in ("large-v3", "medium", "small"):
        with pytest.raises(ValueError, match="mlx-community/whisper-large-v3-turbo"):
            asr_backend.resolve_model_name(alias, "mlx-refine")
    assert asr_backend.resolve_model_name(str(tmp_path), "mlx-refine") == str(tmp_path)


def test_backend_resume_is_provenance_not_identity():
    from finesub.speech.recognition.transcribe import _resume_backend_history
    model = SimpleNamespace()
    history = _resume_backend_history(model, {"backend_history": ["fw-refine"]}, "mlx-refine")
    assert history == model.asr_backend_history == ["fw-refine", "mlx-refine"]
    # A partial from before backends were recorded is fw-refine's: resuming on it adds nothing.
    assert _resume_backend_history(model, {"segments": []}, "fw-refine") == ["fw-refine"]
    assert _resume_backend_history(model, {"segments": []}, "mlx-refine") == ["fw-refine", "mlx-refine"]
    assert _resume_backend_history(model, {"backend_history": ["fw-refine", "mlx-refine"]}, "fw-refine") == [
        "fw-refine", "mlx-refine", "fw-refine"]
    assert _resume_backend_history(model, None, "mlx-refine") == ["mlx-refine"]


def test_mlx_unknown_language_stays_null(monkeypatch):
    import sys
    import threading
    pytest.importorskip("scipy")
    from finesub.speech.recognition import mlx_refine_backend as backend, mlx_session

    mx = SimpleNamespace(reset_peak_memory=lambda: None, get_peak_memory=lambda: 0)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    upstream = SimpleNamespace(add_word_timestamps=lambda **kw: None)
    monkeypatch.setattr(backend.importlib, "import_module", lambda _: upstream)
    monkeypatch.setattr(mlx_session, "bind_transcribe", lambda *a:
                        (lambda *a, **kw: {"segments": [], "language": None}, "test-source"))
    model = backend.MlxRefineModel.__new__(backend.MlxRefineModel)
    model._request_lock = threading.RLock()
    model._force_teacher_force = model._detect_disfluencies = False
    model._collect_refine_signals = model._collect_attention_signals = False
    model.request_model, model.model_path = object(), "model"
    model.condition_on_previous_text, model.peak_memory_bytes = True, 0
    model._run_transcribe = lambda *a, **kw: {"segments": [], "language": None}
    assert model.transcribe_wt(None, language=None)["language"] is None


def test_mlx_pool_holds_one_model_one_lease_at_a_time(monkeypatch):
    import threading

    pytest.importorskip("scipy")
    from finesub.speech.recognition import mlx_refine_backend as backend

    built, closed, fail = [], [], [True]

    class Model:
        def __init__(self, name, **kwargs):
            if fail[0]:
                fail[0] = False
                raise RuntimeError("load failed")
            built.append(self)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(backend, "MlxRefineModel", Model)
    with pytest.raises(ValueError, match="size must be 1"):
        backend.MlxRefineModelPool("m", size=2)
    pool = backend.MlxRefineModelPool("m", size=1)
    with pytest.raises(RuntimeError, match="load failed"):
        pool.warm()
    pool.warm()  # a failed load is retried
    entered = threading.Event()

    def second_lease():
        with pool.lease():
            entered.set()

    with pool.lease() as first:
        other = threading.Thread(target=second_lease)
        other.start()
        assert not entered.wait(0.2)  # held until the first lease ends
    other.join(5)
    assert entered.is_set() and built == [first]
    pool.close()
    assert closed == [first]
    with pool.lease() as again:
        assert again is not first and built == [first, again]


class _MissingRequired:
    capabilities = frozenset({asr_backend.BEAM})
    accepted_decode_options = asr_backend.accepted_for(capabilities) - {"force_teacher_force"}


class _ClaimsBeamWithoutCapability:
    capabilities = frozenset()
    accepted_decode_options = asr_backend.accepted_for(frozenset({asr_backend.BEAM}))


class _Undeclared:
    pass


def test_the_contract_check_goes_red_for_a_broken_second_backend() -> None:
    assert asr_backend.contract_violations(_MissingRequired) == [
        "does not accept ['force_teacher_force']"
    ]
    assert asr_backend.contract_violations(_ClaimsBeamWithoutCapability) == [
        "accepts ['beam_size', 'best_of'] without the capability for them"
    ]
    assert asr_backend.contract_violations(_Undeclared) == ["declares no capabilities"]


def test_a_backend_without_beam_accepts_only_required_options() -> None:
    accepted = asr_backend.accepted_for(frozenset())

    assert "beam_size" not in accepted and "best_of" not in accepted
    assert {"language", "temperature", "force_teacher_force"} <= accepted
    with pytest.raises(ValueError, match="unknown ASR backend capabilities"):
        asr_backend.accepted_for(frozenset({"streaming"}))


def test_undeclared_options_cannot_be_built_or_received() -> None:
    with pytest.raises(TypeError, match="DECODE_OPTIONS"):
        asr_backend.decode_options(condition_on_previous_text=False)
    with pytest.raises(TypeError, match="does not implement"):
        asr_backend.reject_unknown(
            {"beam_size": 5}, asr_backend.accepted_for(frozenset()), backend="fake"
        )


def test_an_ordinary_decode_needs_no_capability() -> None:
    """What every window sends must be acceptable to a backend with no capabilities.

    Otherwise a contract-abiding backend without beam search would refuse every
    window (greedy used to be spelled beam_size=None).
    """

    pytest.importorskip("numpy")
    from finesub.speech.recognition import transcribe

    ordinary = {
        **transcribe._build_transcribe_kwargs(language="en"),
        **transcribe._signal_options(),
    }
    retry = {**ordinary, **asr_backend.decode_options(force_teacher_force=True)}

    minimal = asr_backend.accepted_for(frozenset())
    assert set(ordinary) <= minimal
    assert set(retry) <= minimal
    assert set(transcribe._rescue_decode_options()) <= asr_backend.accepted_for(
        frozenset({asr_backend.BEAM})
    )


def test_capability_lookup() -> None:
    assert asr_backend.supports(SimpleNamespace(), asr_backend.BEAM) is True
    assert asr_backend.supports(SimpleNamespace(capabilities=frozenset()), asr_backend.BEAM) is False
    with pytest.raises(ValueError):
        asr_backend.supports(SimpleNamespace(), "streaming")


def test_the_loop_spells_decode_options_only_through_the_declaration() -> None:
    """No dict literal or subscript in the alignment loop names a decode option.

    That is the half a registry alone cannot enforce: an option spelled inline
    reaches the backend without ever being declared.
    """

    # "language" alone is also an ordinary metadata field; it counts only in the
    # company of a decode-only name.
    decode_only = asr_backend.OPTION_NAMES - {"language"}
    path = SOURCE_ROOT / "finesub/speech/recognition/transcribe.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        keys: list[ast.expr] = []
        if isinstance(node, ast.Dict):
            keys = [key for key in node.keys if key is not None]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            keys = [node.slice]
        names = {
            key.value for key in keys if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        if names & decode_only:
            offenders.extend(
                f"transcribe.py:{node.lineno} {name!r}"
                for name in sorted(names & asr_backend.OPTION_NAMES)
            )

    assert offenders == []


def test_fw_refine_refuses_an_option_it_does_not_implement() -> None:
    pytest.importorskip("faster_whisper")
    from finesub.speech.recognition import fw_refine_backend

    model = fw_refine_backend.RefinedWhisperModel.__new__(
        fw_refine_backend.RefinedWhisperModel
    )
    with pytest.raises(TypeError, match="condition_on_previous_text"):
        model.transcribe_wt(None, condition_on_previous_text=False)
    with pytest.raises(TypeError, match="force_teacher_force"):
        fw_refine_backend.transcribe_batch(model, [], force_teacher_force=True)


def test_a_backend_without_beam_skips_the_beam_rung(monkeypatch) -> None:
    pytest.importorskip("numpy")
    from finesub.speech.recognition import transcribe

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the beam rung must not run without the capability")

    monkeypatch.setattr(transcribe, "_beam_rescue", forbidden)
    monkeypatch.setattr(transcribe, "_coverage_shortfall", lambda *_a: (2.0, 0.5, 1.5))
    segments = [{"start": 0.0, "end": 0.5, "text": "x", "words": []}]
    model = SimpleNamespace(capabilities=frozenset())

    kept = transcribe._rescue_low_coverage(
        model,
        [{"start": 0.0, "end": 2.0}],
        segments,
        None,
        16000,
        0.3,
        language="en",
    )

    assert kept is segments


def test_a_new_contract_option_turns_an_unchanged_backend_red(monkeypatch) -> None:
    """The check has to notice an option nobody implemented yet.

    The mutation is the real scenario: someone adds a required option to
    `DECODE_OPTIONS` and stops there. While `accepted_decode_options` was
    computed from that same tuple, every backend silently grew the claim and
    this test family reported nothing -- which is exactly the "declared but
    ignored" failure the contract exists to prevent.
    """

    import importlib.util
    import sys

    pytest.importorskip("faster_whisper")  # the backend module imports it at load
    from finesub.speech.recognition import fw_refine_backend

    grown = asr_backend.DECODE_OPTIONS + (asr_backend.DecodeOption("nucleus_p"),)
    monkeypatch.setattr(asr_backend, "DECODE_OPTIONS", grown)
    # Import the backend afresh under the grown contract, because that is the
    # shape of the real mistake: the class body runs at import, so a derived set
    # is recomputed too and agrees with the contract again. Checking the class
    # already imported left the old value in place and passed either way -- a
    # test of nothing. A private copy under its own name, not a reload: a reload
    # replaces the module's classes for every later test in the worker.
    spec = importlib.util.spec_from_file_location(
        f"{fw_refine_backend.__package__}._contract_probe", fw_refine_backend.__file__
    )
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)  # dataclasses look their module up while the body runs
    spec.loader.exec_module(fresh)
    problems = asr_backend.contract_violations(fresh.RefinedWhisperModel)

    assert problems and "nucleus_p" in problems[0]
