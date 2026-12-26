from __future__ import annotations

import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from finesub.speech.preprocessing.separator import accel


@pytest.fixture(autouse=True)
def _nvidia_runtime(monkeypatch) -> None:
    """CUDA cases must not inherit a developer machine's ROCm runtime.

    The ROCm-specific case below explicitly selects that backend instead.
    """

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.version, "cuda", "13.0", raising=False)


def _paths(tmp_path: Path) -> accel.AccelPaths:
    return accel.AccelPaths(root=tmp_path / "key")


@pytest.fixture(autouse=True)
def _nvidia_box(monkeypatch) -> None:
    """The default family for this file is NVIDIA.

    ``select_backend`` refuses AOTI on ROCm and Intel, and it reads the family
    from the real machine; left real, every tier assertion here would answer
    "eager" on an Intel box and pass for the wrong reason on CI. Cases that are
    about another family patch this again on top.
    """

    from finesub.speech.runtime import device as device_module

    monkeypatch.setattr(device_module, "is_rocm", lambda: False)
    monkeypatch.setattr(device_module, "is_xpu", lambda: False)


def _install_package(paths: accel.AccelPaths) -> None:
    paths.aoti.mkdir(parents=True, exist_ok=True)
    (paths.aoti / "manifest.json").write_text("{}", encoding="utf-8")
    (paths.aoti / "time.pt2").write_bytes(b"")


def test_cache_root_prefers_the_explicit_model_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("FINESUB_MODEL_DIR", str(tmp_path / "models"))

    assert accel._cache_root() == (
        (tmp_path / "models").resolve() / "audio-separator" / "accel"
    )


@pytest.mark.requires_main_checkout
def test_cache_root_uses_the_checkout_without_a_model_dir(monkeypatch) -> None:
    monkeypatch.delenv("FINESUB_MODEL_DIR", raising=False)
    checkout = Path(__file__).resolve().parents[1]

    assert accel._cache_root() == checkout / "cache" / "separator-accel"


def _fake_card(
    monkeypatch,
    device: str = "NVIDIA GeForce RTX 5070 Ti",
    *,
    runtime: str = "cuda13.0",
    arch: str = "sm120",
) -> None:
    """Pin what the cache key reads: torch's version and `device`'s answers."""

    from finesub.speech.runtime import device as device_module

    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        type("T", (), {"__version__": "2.11.0+cu130"})(),
    )
    monkeypatch.setattr(device_module, "cuda_usable", lambda: True)
    # `cache_key` asks `gpu_device()`, which falls back to Intel when CUDA is
    # absent -- pinned off so a real Arc in the machine cannot answer for it.
    monkeypatch.setattr(device_module, "xpu_usable", lambda: False)
    monkeypatch.setattr(device_module, "gpu_runtime_tag", lambda: runtime)
    monkeypatch.setattr(device_module, "gpu_arch_tag", lambda: arch)
    monkeypatch.setattr(device_module, "gpu_name", lambda index=None: device)


def test_cache_key_binds_every_version_the_artefact_depends_on(monkeypatch) -> None:
    _fake_card(monkeypatch)

    key = accel.cache_key("model.ckpt")

    assert key is not None
    # A mismatch on any of these makes the package unloadable, so each has to
    # land in a different directory rather than be silently reused.
    assert "2.11.0+cu130" in key
    assert "cu130" in key
    assert "sm120" in key
    assert key.startswith(f"v{accel.BUILD_FORMAT}-")
    assert accel.cache_key("other.ckpt") != key


def test_cache_key_separates_cards_that_share_an_architecture(monkeypatch) -> None:
    """sm_120 spans the 5060 Ti through the 5090, and they tune differently.

    `max_autotune` benchmarks candidate kernels on whatever card is present and
    bakes the winners in, so a key that stopped at the compute capability would
    hand one card's tiles to another. The symptom is only "the acceleration is
    not as good as it measured", which is why it needs a test rather than a
    reader noticing.
    """

    _fake_card(monkeypatch)
    on_5070 = accel.cache_key("model.ckpt")
    _fake_card(monkeypatch, "NVIDIA GeForce RTX 5060 Ti")
    on_5060 = accel.cache_key("model.ckpt")

    assert on_5070 != on_5060
    assert "sm120" in on_5070 and "sm120" in on_5060

    # A mobile part is a different die with half the SMs, so the slug must not
    # fold it onto the desktop card of the same name.
    assert accel._device_slug("NVIDIA GeForce RTX 4090 Laptop GPU") != accel._device_slug(
        "NVIDIA GeForce RTX 4090"
    )
    # Path-safe and non-empty even when the driver reports something odd.
    assert accel._device_slug("weird//name:1") == "weirdname1"
    assert accel._device_slug("") == "gpu"


def test_cache_key_is_none_without_an_accelerator(monkeypatch) -> None:
    from finesub.speech.runtime import device as device_module

    _fake_card(monkeypatch)
    monkeypatch.setattr(device_module, "cuda_usable", lambda: False)

    assert accel.cache_key("model.ckpt") is None


def _fake_intel_card(monkeypatch, device: str = "Intel(R) Arc(TM) 130T GPU (16GB)") -> None:
    """The other accelerated family, as `device` reports it on this machine."""

    from finesub.speech.runtime import device as device_module

    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        type("T", (), {"__version__": "2.9.1+xpu"})(),
    )
    monkeypatch.setattr(device_module, "cuda_usable", lambda: False)
    monkeypatch.setattr(device_module, "xpu_usable", lambda: True)
    monkeypatch.setattr(device_module, "gpu_runtime_tag", lambda: "xpu2.9.1")
    monkeypatch.setattr(device_module, "gpu_arch_tag", lambda: "xpu7d51")
    monkeypatch.setattr(device_module, "gpu_name", lambda index=None: device)


def test_an_intel_card_keeps_its_own_acceleration_cache(monkeypatch) -> None:
    """The JIT artefact is bound to the XPU stack, not to "some GPU".

    ``cache_key`` used to answer only for CUDA, so an Intel machine would have
    looked like a CPU-only one; the key now spells the accelerator it belongs to
    so the Arc's cache cannot be shared with (or hidden from) an NVIDIA one.
    """

    _fake_intel_card(monkeypatch)

    key = accel.cache_key("model.ckpt")

    assert key is not None
    assert "2.9.1+xpu" in key
    assert "xpu2.9.1" in key
    assert "xpu7d51" in key
    assert "arc" in key


def test_an_amd_card_never_shares_a_key_with_an_nvidia_one(monkeypatch) -> None:
    _fake_card(monkeypatch)
    nvidia = accel.cache_key("model.ckpt")
    _fake_card(monkeypatch, "AMD Radeon RX 7900 XTX", runtime="hip6.4.0", arch="gfx1100")
    amd = accel.cache_key("model.ckpt")

    assert nvidia != amd
    assert "hip6.4.0-gfx1100-rx7900xtx" in amd


def test_rocm_never_selects_aoti(tmp_path, monkeypatch) -> None:
    # AOTI links cudart and has only run on NVIDIA; ROCm takes JIT or eager.
    from finesub.speech.runtime import device as device_module

    paths = _paths(tmp_path)
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    monkeypatch.setattr(device_module, "is_rocm", lambda: True)
    long_input = accel.JIT_MIN_DURATION_SEC + 1
    expected_long = "eager" if __import__("os").name == "nt" else "jit"

    assert accel.select_backend(paths, long_input, buildable=True) == expected_long
    assert accel.select_backend(paths, 1.0, buildable=True) == "eager"


@pytest.mark.parametrize("os_name", ["nt", "posix"])
def test_an_intel_card_runs_the_separator_eager(tmp_path, monkeypatch, os_name) -> None:
    """No compiled tier on XPU, on either platform, whatever Triton says.

    The XPU wheel brings triton-xpu on Windows and Linux alike, so Triton's
    presence is no gate here: no compiled tier has been run on an Intel card,
    and AOTI packages link cudart. A ready package and a long input -- the two
    things that pick a compiled tier on NVIDIA -- must not pick one here.
    """

    from finesub.speech.runtime import device as device_module

    paths = _paths(tmp_path)
    _install_package(paths)
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    monkeypatch.setattr(device_module, "is_xpu", lambda: True)
    monkeypatch.setattr(accel.os, "name", os_name)

    assert accel.select_backend(paths, accel.JIT_MIN_DURATION_SEC + 1, buildable=True) == "eager"
    assert accel.select_backend(paths, 1.0, buildable=True) == "eager"


def test_probe_roundtrip_and_unreadable_probe_reads_as_absent(tmp_path) -> None:
    paths = _paths(tmp_path)
    assert accel.read_probe(paths) == {}

    accel.write_probe(paths, "aoti", "unavailable", "no compiler")
    recorded = accel.read_probe(paths)
    assert recorded["aoti"] == "unavailable"
    assert recorded["aoti_reason"] == "no compiler"

    accel.write_probe(paths, "jit", "unavailable", "triton")
    recorded = accel.read_probe(paths)
    assert recorded["aoti_reason"] == "no compiler"
    assert recorded["jit_reason"] == "triton"

    paths.probe.write_text("{ truncated", encoding="utf-8")
    assert accel.read_probe(paths) == {}


def test_existing_package_is_used_at_any_duration(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    paths = _paths(tmp_path)
    _install_package(paths)

    # AOTI's per-process cost is small enough to win on short inputs too.
    assert accel.select_backend(paths, duration_sec=1.0) == "aoti"


def test_recorded_build_failure_falls_back_and_respects_the_jit_threshold(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    paths = _paths(tmp_path)
    accel.write_probe(paths, "aoti", "unavailable", "cl.exe not found")

    below = accel.JIT_MIN_DURATION_SEC - 1
    assert accel.select_backend(paths, duration_sec=below) == "eager"
    assert accel.select_backend(paths, duration_sec=accel.JIT_MIN_DURATION_SEC) == "jit"


def test_first_run_tries_to_build_before_settling_for_jit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    paths = _paths(tmp_path)

    monkeypatch.setattr(accel, "aoti_buildable", lambda: True)
    assert accel.select_backend(paths, duration_sec=10_000) == "aoti"
    assert accel.select_backend(paths, duration_sec=10_000, buildable=False) == "jit"


def test_a_machine_without_a_compiler_goes_straight_to_jit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    monkeypatch.setattr(accel, "aoti_buildable", lambda: False)
    paths = _paths(tmp_path)

    # Not "attempt the build, fail, degrade to eager": the tier that this
    # machine can actually run has to be picked on the first run too.
    assert accel.select_backend(paths, duration_sec=10_000) == "jit"
    assert accel.select_backend(paths, duration_sec=1.0) == "eager"


def test_no_triton_means_no_compiled_tier(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: False)
    paths = _paths(tmp_path)
    _install_package(paths)

    assert accel.select_backend(paths, duration_sec=10_000) == "eager"


def test_missing_cache_location_means_eager(monkeypatch) -> None:
    assert accel.select_backend(None, duration_sec=10_000) == "eager"


def test_opt_out_disables_acceleration(monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_SEPARATOR_ACCEL", "off")
    assert accel.acceleration_disabled() is True
    assert accel.resolve_accel_paths("model.ckpt") is None

    monkeypatch.setenv("FINESUB_SEPARATOR_ACCEL", "on")
    assert accel.acceleration_disabled() is False


def test_half_written_package_is_not_treated_as_ready(tmp_path) -> None:
    paths = _paths(tmp_path)
    paths.aoti.mkdir(parents=True)
    (paths.aoti / "time.pt2").write_bytes(b"")

    # A build that died before writing its manifest must not be loaded.
    assert accel.aoti_package_ready(paths) is False


def _fake_builder(monkeypatch, *, build=None, load=None):
    """Stand in for the module apply_acceleration imports on use."""

    from finesub.speech.preprocessing import separator

    fake = type(
        "FakeAoti",
        (),
        {
            "build_packages": staticmethod(
                build or (lambda output_dir, **kwargs: {})
            ),
            "load_packages": staticmethod(load or (lambda instance, path: 1)),
        },
    )
    monkeypatch.setattr(separator, "separator_aoti", fake, raising=False)
    return fake


def test_leftovers_from_an_interrupted_build_do_not_block_the_next_one(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    paths.aoti.mkdir(parents=True)
    (paths.aoti / "time.pt2").write_bytes(b"half written")

    seen: dict[str, object] = {}

    def build(output_dir, **kwargs):
        # build_packages refuses a non-empty directory, so a crash that left
        # debris behind used to be recorded as "this machine cannot build".
        seen["empty"] = not any(output_dir.iterdir()) if output_dir.exists() else True
        _install_package(paths)
        return {}

    _fake_builder(monkeypatch, build=build)

    assert accel.apply_acceleration(object(), "aoti", paths).effective == "aoti"
    assert seen["empty"] is True
    assert accel.read_probe(paths)["aoti"] == "ok"


def test_a_package_that_builds_but_never_loads_is_not_rebuilt_forever(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    _install_package(paths)

    def load(instance, path):
        raise RuntimeError("sm mismatch")

    _fake_builder(monkeypatch, load=load)

    applied = accel.apply_acceleration(object(), "aoti", paths)
    assert (applied.requested, applied.effective) == ("aoti", "eager")
    assert applied.fallback_reason.startswith("RuntimeError: sm mismatch")
    # Without the probe the next run finds no package, rebuilds, and fails the
    # same way -- paying the full build on every run forever.
    assert accel.read_probe(paths)["aoti"] == "unavailable"
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    assert accel.select_backend(paths, duration_sec=10_000) == "jit"


def test_probe_records_are_json_and_capped(tmp_path) -> None:
    paths = _paths(tmp_path)
    accel.write_probe(paths, "aoti", "unavailable", "x" * 5000)

    data = json.loads(paths.probe.read_text(encoding="utf-8"))
    assert len(data["aoti_reason"]) == 500
    assert isinstance(data["aoti_checked_at"], float)


# --- JIT: transactional install and first-forward revert -------------------


class Attend(torch.nn.Module):
    """Named like the Roformer's attention module, which is what accel patches."""

    def flash_attn(self, q, k, v):
        return "original"


class _Run(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.ModuleList([torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)])]
        )
        self.band_split = torch.nn.Linear(1, 1)
        self.mask_estimators = torch.nn.ModuleList([torch.nn.Linear(1, 1)])
        self.attend = Attend()


class _Compiled(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = inner


def _jit_fixture(monkeypatch, tmp_path, *, fail_on_call: int | None = None):
    run = _Run()
    originals = {
        "t0": run.layers[0][0],
        "t1": run.layers[0][1],
        "band": run.band_split,
        "mask": run.mask_estimators[0],
    }
    calls = {"n": 0}

    def fake_compile(module):
        calls["n"] += 1
        if fail_on_call is not None and calls["n"] == fail_on_call:
            raise RuntimeError("compile exploded")
        return _Compiled(module)

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "operator"))
    monkeypatch.setattr(accel, "_OPERATOR_INDUCTOR_CACHE_DIR", None)
    warnings: list[tuple] = []
    monkeypatch.setattr(
        accel,
        "current_reporter",
        lambda: SimpleNamespace(
            warning=lambda code, message, **kw: warnings.append((code, message, kw)),
            progress=lambda *a, **kw: None,
        ),
    )
    instance = SimpleNamespace(model_run=run)
    return instance, originals, warnings


def _is_original(run: _Run, originals: dict) -> bool:
    return (
        run.layers[0][0] is originals["t0"]
        and run.layers[0][1] is originals["t1"]
        and run.band_split is originals["band"]
        and run.mask_estimators[0] is originals["mask"]
        # Eager runs it too, so a revert keeps it.
        and _routes_axis_attention(run.attend)
    )


def _routes_axis_attention(attend) -> bool:
    return getattr(attend.flash_attn, "__func__", None) is accel._axis_aware_attention


def test_jit_install_failure_midway_leaves_no_compiled_module_behind(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    instance, originals, warnings = _jit_fixture(monkeypatch, tmp_path, fail_on_call=3)

    applied = accel.apply_acceleration(instance, "jit", paths)

    # Two modules were compiled before the third call failed; eager must mean
    # eager, not "two compiled, two not".
    assert (applied.requested, applied.effective) == ("jit", "eager")
    assert applied.fallback_reason == "RuntimeError: compile exploded"
    assert applied.rollback is None
    assert _is_original(instance.model_run, originals)
    assert [code for code, *_ in warnings] == ["separator-jit-unavailable"]


def test_jit_first_forward_failure_reverts_in_place_and_records_the_verdict(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    accel.write_probe(paths, "aoti", "unavailable", "cl.exe not found")
    instance, originals, warnings = _jit_fixture(monkeypatch, tmp_path)

    applied = accel.apply_acceleration(instance, "jit", paths)
    assert applied.effective == "jit"
    assert isinstance(instance.model_run.band_split, _Compiled)
    assert _routes_axis_attention(instance.model_run.attend)
    assert paths.inductor.is_dir()
    (paths.inductor / "triton").mkdir()

    reverted = accel.revert_jit(
        applied, FileNotFoundError("triton_per_fused_0.json"), paths
    )

    assert (reverted.requested, reverted.effective) == ("jit", "eager")
    assert reverted.fallback_reason.startswith("FileNotFoundError")
    assert _is_original(instance.model_run, originals)
    # The managed cache is where the half-written kernel lives.
    assert not paths.inductor.exists()
    probe = accel.read_probe(paths)
    assert probe["jit"] == "unavailable"
    assert probe["jit_reason"].startswith("FileNotFoundError")
    # Recording the JIT verdict must not erase the AOTI one.
    assert probe["aoti"] == "unavailable"
    assert probe["aoti_reason"] == "cl.exe not found"
    assert warnings[-1][0] == "separator-jit-failed"
    assert str(paths.root) in warnings[-1][2]["action"]
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    assert accel.select_backend(paths, duration_sec=10_000, buildable=False) == "eager"


def test_out_of_memory_at_first_forward_degrades_this_run_only(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    instance, originals, warnings = _jit_fixture(monkeypatch, tmp_path)
    applied = accel.apply_acceleration(instance, "jit", paths)

    # The portable base class: `torch.cuda.OutOfMemoryError` is an NVIDIA name,
    # and the JIT tier can be attempted on families that do not have one.
    reverted = accel.revert_jit(applied, torch.OutOfMemoryError("busy"), paths)

    assert reverted.effective == "eager"
    assert _is_original(instance.model_run, originals)
    assert "jit" not in accel.read_probe(paths)
    assert warnings[-1][2]["action"] == ""


def test_an_operator_managed_inductor_cache_is_never_cleared(
    tmp_path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    instance, originals, warnings = _jit_fixture(monkeypatch, tmp_path)
    operator_dir = tmp_path / "operator"
    operator_dir.mkdir()
    monkeypatch.setattr(accel, "_OPERATOR_INDUCTOR_CACHE_DIR", str(operator_dir))
    paths.inductor.mkdir(parents=True)

    applied = accel.apply_acceleration(instance, "jit", paths)
    accel.revert_jit(applied, RuntimeError("triton"), paths)

    assert operator_dir.is_dir()
    assert paths.inductor.is_dir()


# --- AOTI: a runner that fails partway leaves no installed forward behind ---


def test_aoti_install_failure_midway_restores_every_forward(tmp_path, monkeypatch) -> None:
    from finesub.speech.preprocessing.separator import separator_aoti

    run = _Run()
    originals = {id(m): m.forward for m in (run.layers[0][0], run.layers[0][1], run.band_split)}
    package_dir = tmp_path / "aoti"
    package_dir.mkdir()
    manifest = {
        "weights_serialized": False,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sm": "sm00",
        "packages": {
            "time": {"kind": "transformer", "axis": "time", "file": "time.pt2", "input_shape": [1, 8]},
            "frequency": {"kind": "transformer", "axis": "frequency", "file": "frequency.pt2", "input_shape": [1, 8]},
            "band_split": {"kind": "single", "module_path": "band_split", "file": "band_split.pt2"},
        },
    }
    (package_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name in ("time", "frequency", "band_split"):
        with zipfile.ZipFile(package_dir / f"{name}.pt2", "w") as archive:
            archive.writestr(f"{name}/data/aotinductor/model/w.wrapper.pyd", name)

    monkeypatch.setattr(separator_aoti, "_device_arch", lambda: "sm00")
    monkeypatch.setattr(separator_aoti, "_sweep_stale_extractions", lambda: None)
    monkeypatch.setattr(separator_aoti, "_populate_rotary_cache", lambda module, length: None)
    monkeypatch.setattr(separator_aoti, "_constant_map", lambda compiled, target: {})
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loads = {"n": 0}
    folders: list[Path] = []

    class Runner:
        def load_constants(self, *args, **kwargs):
            return None

        def __call__(self, *args, **kwargs):
            return None

    def fake_load(path):
        loads["n"] += 1
        # A directory of our own: given a .pt2, torch 2.14 leaves its copy behind on Windows.
        assert Path(path).is_dir() and list(Path(path).rglob("*.pyd"))
        folders.append(Path(path))
        if loads["n"] == 3:
            raise RuntimeError("runner 3 would not load")
        return Runner()

    monkeypatch.setattr(torch._inductor, "aoti_load_package", fake_load)

    instance = SimpleNamespace(model_run=run)
    with pytest.raises(RuntimeError, match="runner 3"):
        separator_aoti.load_packages(instance, package_dir)

    # Two runners were installed before the third failed; both are gone.
    for module in (run.layers[0][0], run.layers[0][1], run.band_split):
        assert "forward" not in module.__dict__
        assert module.forward == originals[id(module)]
    assert not hasattr(run, "_separator_aoti_scratch")
    assert not any(folder.exists() for folder in folders)

    # And when all load: one folder per runner, kept for as long as the shared model is.
    folders.clear()
    loads["n"] = 10
    assert separator_aoti.load_packages(instance, package_dir) == 3
    assert len(set(folders)) == 3 and all(folder.is_dir() for folder in folders)
    assert folders[0].parent.name.startswith(f"finesub_aoti_{os.getpid()}_")
    run._separator_aoti_scratch.cleanup()


def test_weights_inside_a_package_are_noticed(tmp_path) -> None:
    from finesub.speech.preprocessing.separator import separator_aoti

    for member, expected in (("time/data/weights/weight_0", True), ("time/data/aotinductor/model/w.pyd", False)):
        with zipfile.ZipFile(tmp_path / "time.pt2", "w") as archive:
            archive.writestr(member, "x")
        assert separator_aoti._archive_contains_weights(tmp_path / "time.pt2") is expected


def test_cl_exe_without_reachable_headers_is_not_a_toolchain(
    monkeypatch,
    tmp_path,
) -> None:
    """A compiler with no `INCLUDE` fails the build, so it must fail the probe.

    This function is asked *before* a tier is chosen. Answering yes on a
    half-configured shell is the one wrong answer it can give: the run is told
    a 90-second build is starting and lands on eager anyway.
    """

    from finesub.speech.preprocessing.separator import separator_aoti

    monkeypatch.setattr(separator_aoti, "_find_vcvars", lambda: None)
    monkeypatch.setattr(
        separator_aoti.shutil, "which", lambda name: "C:/msvc/cl.exe"
    )

    monkeypatch.setenv("INCLUDE", "")
    assert separator_aoti.cxx_toolchain_available() is False

    headers = tmp_path / "include"
    headers.mkdir()
    (headers / "array").write_text("", encoding="utf-8")
    monkeypatch.setenv("INCLUDE", str(headers))
    assert separator_aoti.cxx_toolchain_available() is True

    # vcvars alone still counts: activating it is what sets INCLUDE up.
    monkeypatch.setenv("INCLUDE", "")
    monkeypatch.setattr(separator_aoti.shutil, "which", lambda name: None)
    monkeypatch.setattr(separator_aoti, "_find_vcvars", lambda: Path("vcvars64.bat"))
    assert separator_aoti.cxx_toolchain_available() is True


def test_the_build_forces_the_attribute_header_and_puts_the_environment_back(monkeypatch) -> None:
    """torch 2.12+ writes a GCC attribute into every AOTI wrapper; cl.exe needs it defined away."""

    from finesub.speech.preprocessing.separator import separator_aoti

    monkeypatch.setenv("CL", "/W0")
    monkeypatch.delenv("INCLUDE", raising=False)
    with pytest.raises(RuntimeError, match="build died"):
        with separator_aoti._gcc_attributes_ignored():
            options, forced = os.environ["CL"].split(" /FI")
            assert options == "/W0"
            header = Path(os.environ["INCLUDE"]) / forced
            assert "#define __attribute__(x)" in header.read_text(encoding="ascii")
            raise RuntimeError("build died")
    assert os.environ["CL"] == "/W0"
    assert "INCLUDE" not in os.environ
    assert not header.exists()


@pytest.mark.skipif(os.name != "nt", reason="MSVC only")
def test_msvc_compiles_what_inductor_writes(tmp_path) -> None:
    from finesub.speech.preprocessing.separator import separator_aoti

    if not separator_aoti.cxx_toolchain_available():
        pytest.skip("no MSVC here")
    source = tmp_path / "wrapper.cpp"
    source.write_text(
        "#include <array>\nstatic __attribute__((noinline)) void launch(int x){ (void)x; }\n"
        "int main(){ launch(1); }\n",
        encoding="ascii",
    )
    saved = dict(os.environ)
    try:
        compiler = separator_aoti._activate_msvc()
        with separator_aoti._gcc_attributes_ignored():
            done = subprocess.run(
                [compiler, "/nologo", "/c", "/EHsc", str(source)], cwd=tmp_path, capture_output=True
            )
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert done.returncode == 0, done.stdout


def _sdpa_flags() -> tuple[bool, ...]:
    cuda = torch.backends.cuda
    return (cuda.math_sdp_enabled(), cuda.flash_sdp_enabled(),
            cuda.mem_efficient_sdp_enabled(), cuda.cudnn_sdp_enabled())


@pytest.mark.parametrize(("axis_len", "op_name"), [
    (801, "_scaled_dot_product_cudnn_attention"),
    (62, "_scaled_dot_product_efficient_attention"),
])
def test_axis_attention_pins_its_backend_without_the_process_flags(monkeypatch, axis_len, op_name) -> None:
    """The flags `sdpa_kernel` sets are process-wide: separator instances run in
    threads, and their interleaved exits left later SDPA calls -- the Qwen
    referee's -- with one backend and `No available kernel` (issue #19)."""

    called: list[str] = []
    for name in ("_scaled_dot_product_cudnn_attention", "_scaled_dot_product_efficient_attention"):
        def op(q, k, v, *args, name=name):
            called.append(name)
            assert _sdpa_flags() == before
            return ("out",)
        monkeypatch.setattr(torch.ops.aten, name, op)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", lambda *a, **k: pytest.fail("fell back")
    )
    q = SimpleNamespace(is_cuda=True, dtype=torch.float16, shape=(8, 8, axis_len, 64))
    attend = SimpleNamespace(dropout=0.0, training=False)
    before = _sdpa_flags()

    assert accel._axis_aware_attention(attend, q, q, q) == "out"
    assert called == [op_name]
    assert _sdpa_flags() == before


@pytest.mark.parametrize(("is_cuda", "dtype"), [
    (True, torch.bfloat16), (True, torch.float32), (False, torch.float16),
], ids=["backend-refuses", "full-precision", "not-cuda"])
def test_axis_attention_falls_back_without_the_process_flags(monkeypatch, is_cuda, dtype) -> None:
    """Upstream's `flash_attn` would set the flags again; the fallback lets
    the dispatcher choose instead."""

    def refuse(*args):
        raise RuntimeError("cuDNN attention not supported for these inputs")

    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", refuse)
    before = _sdpa_flags()
    seen: list[float] = []

    def dispatcher(q, k, v, *, dropout_p):
        assert _sdpa_flags() == before
        seen.append(dropout_p)
        return "dispatched"

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", dispatcher)
    q = SimpleNamespace(is_cuda=is_cuda, dtype=dtype, shape=(8, 8, 801, 64))
    attend = SimpleNamespace(dropout=0.1, training=False)

    assert accel._axis_aware_attention(attend, q, q, q) == "dispatched"
    assert seen == [0.0]
    assert _sdpa_flags() == before


def test_every_built_separator_routes_its_attention_before_any_tier(monkeypatch) -> None:
    """Eager runs separator instances in threads too, so the replacement goes
    on at build, not with the JIT tier (issue #19)."""

    import sys

    from finesub.speech.preprocessing.separator import separation

    run = _Run()

    class FakeSeparator:
        def __init__(self, **kwargs):
            self.torch_device_cpu = "cpu"

        def load_model(self, model_filename):
            self.model_instance = SimpleNamespace(model_run=run)

    monkeypatch.setattr(separation, "place_separator_files", lambda: None)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", SimpleNamespace(Separator=FakeSeparator))

    separation._build_separator("out", "ogg", 1, device="cpu")

    assert _routes_axis_attention(run.attend)


@pytest.mark.parametrize("backend", [None, "EFFICIENT_ATTENTION"], ids=["auto", "pinned"])
def test_an_aoti_build_attends_as_asked_and_puts_the_safe_method_back(monkeypatch, backend) -> None:
    """`auto` must export the dispatcher's choice, not the installed axis ops."""

    from finesub.speech.preprocessing.separator import separator_aoti

    run = _Run()
    accel.install_axis_attention(run)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", lambda q, k, v: "composite"
    )

    with separator_aoti._pinned_attention_backend(run, backend):
        assert not _routes_axis_attention(run.attend)
        assert run.attend.flash_attn(1, 2, 3) == "composite"
    assert _routes_axis_attention(run.attend)

    with pytest.raises(RuntimeError, match="export failed"):
        with separator_aoti._pinned_attention_backend(run, backend):
            raise RuntimeError("export failed")
    assert _routes_axis_attention(run.attend)


def test_unavailable_verdict_expires_so_a_one_off_failure_is_retried(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(accel, "triton_available", lambda: True)
    paths = _paths(tmp_path)
    accel.write_probe(paths, "aoti", "unavailable", "load: error code: 32")
    assert accel.select_backend(paths, duration_sec=10.0, buildable=True) == "eager"

    probe = accel.read_probe(paths)
    probe["aoti_checked_at"] = probe["aoti_checked_at"] - accel.PROBE_RETRY_SEC - 1
    paths.probe.write_text(json.dumps(probe), encoding="utf-8")
    assert accel.select_backend(paths, duration_sec=10.0, buildable=True) == "aoti"

    # A verdict with no readable time is retried rather than trusted for good.
    assert not accel.ruled_out({"jit": "unavailable"}, "jit")
    assert accel.ruled_out(
        {"jit": "unavailable", "jit_checked_at": 100.0}, "jit", now=101.0
    )
    # Nor one stamped in the future by a clock that has since been set back.
    assert not accel.ruled_out(
        {"jit": "unavailable", "jit_checked_at": 200.0}, "jit", now=101.0
    )


def test_unusable_package_warning_names_the_way_back(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path)
    _install_package(paths)

    def load(instance, path):
        raise RuntimeError("error code: 32")

    _fake_builder(monkeypatch, load=load)
    warnings: list = []
    monkeypatch.setattr(
        accel,
        "current_reporter",
        lambda: SimpleNamespace(
            warning=lambda code, message, **kw: warnings.append((code, kw)),
            progress=lambda *a, **kw: None,
        ),
    )

    accel.apply_acceleration(object(), "aoti", paths)
    assert warnings[-1][0] == "separator-package-unusable"
    assert str(paths.root) in warnings[-1][1]["action"]


def test_a_long_compiler_error_goes_to_a_file_not_to_the_user(tmp_path, monkeypatch) -> None:
    paths = _paths(tmp_path)

    def build(output_dir, **kwargs):
        raise RuntimeError("C++ compile error\n\nCommand:\ncl wrapper.cpp\n" + "error C2065\n" * 200)

    _fake_builder(monkeypatch, build=build)
    messages: list[str] = []
    monkeypatch.setattr(
        accel,
        "current_reporter",
        lambda: SimpleNamespace(
            warning=lambda code, message, **kw: messages.append(message),
            progress=lambda *a, **kw: None,
        ),
    )

    accel.apply_acceleration(object(), "aoti", paths)
    log = paths.root / "aoti-error.log"
    assert "C++ compile error" in messages[-1] and str(log) in messages[-1]
    assert "C2065" not in messages[-1]
    assert log.read_text(encoding="utf-8").count("error C2065") == 200


def test_extractions_of_exited_processes_are_swept(
    tmp_path, monkeypatch
) -> None:

    from finesub.speech.preprocessing.separator import separator_aoti

    own = tmp_path / f"finesub_aoti_{os.getpid()}_ab12"
    live = tmp_path / "finesub_aoti_111_ab12_time_b0"
    dead = tmp_path / "finesub_aoti_222_ab12_time_b0"
    unrelated = tmp_path / "time_b0"
    for directory in (own, live, dead, unrelated):
        (directory / "data").mkdir(parents=True)

    separator_aoti._sweep_stale_extractions(tmp_path, alive=lambda pid: pid == 111)
    assert own.exists() and live.exists() and unrelated.exists()
    assert not dead.exists()


def test_process_alive_on_windows() -> None:
    import sys

    if os.name != "nt":
        pytest.skip("Windows-only sweep")
    from finesub.speech.preprocessing.separator import separator_aoti

    assert separator_aoti._process_alive(os.getpid())
    child = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                           capture_output=True, text=True, check=True)
    assert not separator_aoti._process_alive(int(child.stdout))


@pytest.mark.parametrize("found_by_name", [True, False])
def test_the_cuda_runtime_a_package_links_is_loaded_from_its_toolkit(tmp_path, monkeypatch, found_by_name):
    """A toolkit of another major than torch's: the Store's Python does not find its DLL through PATH."""

    from finesub.speech.preprocessing.separator import separator_aoti

    library = tmp_path / "time" / "data" / "model.wrapper.pyd"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"\x00torch_cuda.dll\x00cudart64_12.dll\x00")
    old, linked = tmp_path / "v11.8", tmp_path / "v12.8"
    from_toolkit = str(linked / "bin" / "cudart64_12.dll")
    tried = []

    def load(name):
        tried.append(name)
        if name != from_toolkit and not found_by_name:
            raise OSError("WinError 126")

    monkeypatch.setattr(separator_aoti, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(separator_aoti, "ctypes", SimpleNamespace(WinDLL=load))
    monkeypatch.setattr(separator_aoti, "_cuda_toolkits", lambda: [old, linked, tmp_path / "unused"])
    separator_aoti._preload_cuda_runtime(tmp_path)

    expected = ["cudart64_12.dll", str(old / "bin" / "cudart64_12.dll"), from_toolkit]
    assert tried == (expected[:1] if found_by_name else expected)


def test_the_toolkit_a_build_links_is_asked_before_the_recorded_ones(monkeypatch):
    from finesub.speech.preprocessing.separator import separator_aoti

    monkeypatch.setattr("torch.utils.cpp_extension.CUDA_HOME", "home")
    for name in [name for name in os.environ if name.upper().startswith("CUDA_PATH")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("CUDA_PATH_V12_8", "v12.8")
    assert separator_aoti._cuda_toolkits() == [Path("home"), Path("v12.8")]
