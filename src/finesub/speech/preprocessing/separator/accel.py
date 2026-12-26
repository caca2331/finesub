"""Pick and locate the separator's compiled backend.

Three tiers, in order: an AOTInductor package built once on this machine, a
TorchInductor JIT cache, or plain eager. Everything here is best-effort -- a
missing toolchain, a stale cache or an unreadable probe all fall through to
eager, because losing an accelerator must never cost a separation run.

Layout, under the checkout so it is visible and deletable:

    cache/separator-accel/<key>/
        aoti/       weightless .pt2 packages plus their manifest
        inductor/   TORCHINDUCTOR_CACHE_DIR
        probe.json  per-backend verdicts: whether an AOTI build or a JIT
                    compile has been tried here, and what happened; an
                    ``unavailable`` verdict is retried after
                    ``PROBE_RETRY_SEC``

``<key>`` carries every version this artefact is bound to, so invalidation is
the key changing: a new torch, a new CUDA, a different GPU or a different
checkpoint lands in a fresh directory and the old one is simply never read
again. Deleting ``cache/separator-accel/`` resets all of it at once.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ....reporting import current_reporter

# Bumped when the build configuration changes in a way that invalidates
# artefacts the key alone would not distinguish -- a different target set, a
# different inductor flag. Part of the key, so old directories go unread.
BUILD_FORMAT = "2"

# JIT pays ~35s of graph reconstruction per process against ~2s for AOTI, so it
# only earns its keep on long inputs. Measured break-even is ~800s; 600s is used
# instead to match the block_seconds constant rather than introduce a second
# number, which costs a few seconds on inputs right at the threshold.
JIT_MIN_DURATION_SEC = 600.0

# How long an ``unavailable`` verdict holds before the backend is tried again.
# The verdict exists so a machine that cannot build does not pay the build on
# every run, but the same record also catches one-off failures (a busy GPU, a
# full disk, a file another process held), and a verdict that never expired
# kept one such failure silently in force for three months. Two weeks bounds
# that, at the price of one failed attempt per fortnight where the failure is
# real.
PROBE_RETRY_SEC = 14 * 24 * 3600.0

_ENV_DISABLE = "FINESUB_SEPARATOR_ACCEL"

# Snapshotted at import, before anything has touched Inductor: it is the only
# moment where an existing value is unambiguously the operator's, since
# Inductor writes its own default into the same variable the first time it is
# asked. A value set here is left alone.
_OPERATOR_INDUCTOR_CACHE_DIR = os.environ.get("TORCHINDUCTOR_CACHE_DIR")


@dataclass(frozen=True)
class AccelPaths:
    """Where this machine's artefacts for one exact stack version live."""

    root: Path

    @property
    def aoti(self) -> Path:
        return self.root / "aoti"

    @property
    def inductor(self) -> Path:
        return self.root / "inductor"

    @property
    def probe(self) -> Path:
        return self.root / "probe.json"


def acceleration_disabled() -> bool:
    """Honour an explicit opt-out, for bisecting a suspected accel problem."""

    return os.environ.get(_ENV_DISABLE, "").strip().lower() in {"0", "off", "no"}


def triton_available() -> bool:
    """Both compiled tiers need Triton; on Windows it comes from triton-windows."""

    try:
        return importlib.util.find_spec("triton") is not None
    except Exception:
        return False


def aoti_buildable() -> bool:
    """Whether a build could be attempted here at all, checked before choosing."""

    try:
        from . import separator_aoti

        return separator_aoti.cxx_toolchain_available()
    except Exception:
        return False


def _device_slug(name: str) -> str:
    """Compact, path-safe form of a device name, for the cache key.

    Only the vendor and brand words come off. "Laptop GPU" stays: a mobile 4090
    is a different die with half the SMs of the desktop one, so folding them
    onto one slug would reintroduce exactly the collision this exists to stop.
    """

    trimmed = name.lower()
    for noise in ("nvidia ", "geforce ", "amd ", "radeon ", "intel "):
        trimmed = trimmed.replace(noise, "")
    return re.sub(r"[^a-z0-9]+", "", trimmed)[:32] or "gpu"


def cache_key(model_name: str) -> Optional[str]:
    """Identify the stack this artefact would be bound to, or None with no
    usable accelerator.

    The torch comparison an AOTI package makes at load time is an exact string
    match, so the patch version belongs in the key; so does the architecture,
    because Triton emits SASS for the current one and no PTX to fall back on.

    **The card model is in the key too, not just its architecture.** With
    ``max_autotune`` on, the build benchmarks candidate kernels on whatever GPU
    is present and bakes the winners in, and the tile shapes that win depend on
    SM count and cache sizes -- which differ across cards sharing a compute
    capability (sm_120 spans the 5060 Ti through the 5090). Keying on the
    architecture alone would hand a package tuned on one card to another, and
    the symptom would be nothing worse than "the acceleration is not as good as
    it measured", which is exactly the kind of thing nobody notices.

    Deliberately *not* also enforced in ``load_packages``: a different card
    already means a different directory and a fresh build, so a check there
    could only fire for a package somebody copied in by hand -- and unlike the
    torch/cuda/sm mismatches it guards, a foreign-but-same-architecture package
    loads and computes correctly. Failing on it would turn "possibly suboptimal
    tiles" into a recorded ``aoti=unavailable`` and a sticky eager downgrade,
    which is worse than the problem. If prebuilt packages are ever distributed
    (see the notes on architecture locking), that is when a *warning* there
    earns its place.
    """

    import torch

    from ...runtime import device as device_module

    if not device_module.gpu_device():
        return None
    try:
        arch = device_module.gpu_arch_tag()
        device = device_module.gpu_name()
    except Exception:
        return None
    digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:8]
    # torch's local label usually already names the CUDA build, but not always
    # (a CPU wheel carries none), so the runtime version is kept separately --
    # spelled differently so the pair does not read as a duplicate. On AMD the
    # runtime reads hip<ver> and the architecture its gfx target; on Intel both
    # come from the XPU runtime. The key exists for the JIT tier too: it is
    # spelled from `gpu_device()` rather than `cuda_usable()` so an Intel card is
    # not read as "no GPU" and does not lose the cache its JIT probes live in.
    return (
        f"v{BUILD_FORMAT}-{torch.__version__}-{device_module.gpu_runtime_tag()}-{arch}"
        f"-{_device_slug(device)}-{digest}"
    )


def _cache_root() -> Optional[Path]:
    from ....paths import managed_separator_model_dir, own_checkout_root

    # An explicit model dir outranks the checkout: a managed install's app
    # source looks like a checkout but is a versioned directory that updates
    # orphan, and these artefacts are expensive enough to keep across updates.
    # Deliberately the *managed* directory, not wherever the weights were
    # found: a compiled package is specific to this install's torch and GPU.
    managed = managed_separator_model_dir()
    if managed is not None:
        return managed / "accel"
    try:
        root = own_checkout_root()
    except Exception:
        root = None
    if root is not None:
        return root / "cache" / "separator-accel"
    # Installed as a package rather than run from a checkout.
    return Path.home() / ".cache" / "audio-separator" / "accel"


def resolve_accel_paths(model_name: str) -> Optional[AccelPaths]:
    """Locate this machine's artefact directory, or None when there can be none."""

    if acceleration_disabled():
        return None
    key = cache_key(model_name)
    if key is None:
        return None
    root = _cache_root()
    if root is None:
        return None
    return AccelPaths(root=root / key)


def read_probe(paths: AccelPaths) -> dict:
    """Return the recorded verdicts; an unreadable probe reads as absent."""

    try:
        data = json.loads(paths.probe.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def ruled_out(probe: dict, backend: str, *, now: Optional[float] = None) -> bool:
    """Whether a recorded ``unavailable`` verdict still keeps `backend` off.

    A verdict without a readable time reads as expired: retrying costs one
    attempt, trusting it could cost the tier for good. So does one from the
    future (a clock set back since), which would otherwise hold until the
    clock caught up.
    """

    if probe.get(backend) != "unavailable":
        return False
    checked_at = probe.get(f"{backend}_checked_at")
    if not isinstance(checked_at, (int, float)):
        return False
    return 0.0 <= (time.time() if now is None else now) - checked_at < PROBE_RETRY_SEC


def write_probe(paths: AccelPaths, backend: str, verdict: str, reason: str = "") -> None:
    """Record one backend's verdict so a failed build or compile is not retried
    for `PROBE_RETRY_SEC`.

    Read-modify-write: ``aoti`` and ``jit`` each own ``<backend>``,
    ``<backend>_reason`` and ``<backend>_checked_at``, so recording one never
    erases the other. Best-effort: a probe that cannot be written costs a
    rebuild attempt next run, which is not worth failing a separation over.
    """

    payload = read_probe(paths)
    payload[backend] = verdict
    payload[f"{backend}_checked_at"] = time.time()
    payload.pop(f"{backend}_reason", None)
    if reason:
        payload[f"{backend}_reason"] = reason[:500]
    try:
        paths.root.mkdir(parents=True, exist_ok=True)
        paths.probe.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def _headline(exc: BaseException, paths: AccelPaths) -> str:
    """The first line for the user; a compiler error goes on for pages, which are kept beside the probe."""

    first, _, rest = _describe(exc).partition("\n")
    if not rest:
        return first
    log = paths.root / "aoti-error.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8", errors="backslashreplace")
    except OSError:
        return first
    return f"{first}; full output in {log}"


@dataclass
class AccelerationResult:
    """What `apply_acceleration` was asked for, what stuck, and why not.

    ``rollback`` is the JIT undo log; it stays attached so a compile that only
    fails at the first real forward can still be undone by `revert_jit`.
    ``fallback_reason`` is set on both degradation paths -- install failure and
    first-forward failure -- so run metadata can answer "why eager".
    """

    requested: str
    effective: str
    rollback: "Optional[_JitInstall]" = None
    fallback_reason: str = ""


class _JitInstall:
    """Undo log for `_apply_jit`: every replacement is recorded before it is made.

    Needed twice. Once inside `_apply_jit` itself, so a `torch.compile` call
    that fails on the fifth module does not leave four compiled ones behind
    (the model would then be half compiled while reported as eager); and once
    from `revert_jit`, when compilation is installed but the lazy compile at
    the first forward fails.
    """

    def __init__(self) -> None:
        self._modules: list[tuple[object, object, object]] = []

    def replace(self, container: object, key: object, factory) -> None:
        original = container[key] if isinstance(key, int) else getattr(container, key)
        self._modules.append((container, key, original))
        replacement = factory(original)
        if isinstance(key, int):
            container[key] = replacement
        else:
            setattr(container, key, replacement)

    def revert(self) -> None:
        import torch

        for container, key, original in reversed(self._modules):
            if isinstance(key, int):
                container[key] = original
            else:
                setattr(container, key, original)
        self._modules.clear()
        torch._dynamo.reset()


def aoti_package_ready(paths: AccelPaths) -> bool:
    """A usable package directory is one with a manifest beside its .pt2 files."""

    try:
        return (paths.aoti / "manifest.json").is_file() and any(
            paths.aoti.glob("*.pt2")
        )
    except OSError:
        return False


def _axis_aware_attention(self, q, k, v):
    """Pin the SDPA backend measured per axis in E3.

    On 2.11 this is not only 6.4% faster than letting the dispatcher choose --
    `auto` also produced an extra VAD segment, so it is a correctness knob too.

    Nothing here touches the process-wide SDPA flags -- neither the pinned op
    nor the fallback. Upstream's `Attend.flash_attn` enters `sdp_kernel` on
    every call, and separator instances run in threads, so interleaved exits
    left every later SDPA call in the process (the Qwen referee's included)
    with a single backend enabled. That is why this replaces it on every tier,
    eager too, and why the fallback lets the dispatcher choose.
    """

    import torch

    if q.is_cuda and q.dtype in {torch.float16, torch.bfloat16}:
        aten = torch.ops.aten
        op = (
            aten._scaled_dot_product_cudnn_attention
            if q.shape[-2] >= 256
            else aten._scaled_dot_product_efficient_attention
        )
        try:
            return op(q, k, v, None, False, 0.0, False)[0]
        except RuntimeError:
            pass
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, dropout_p=self.dropout if self.training else 0.0
    )


def install_axis_attention(model_run) -> None:
    """Route every `Attend` in ``model_run`` through `_axis_aware_attention`.

    Done when the model is built, before its first forward, and never undone:
    eager, JIT and a JIT reverted to eager all need it. Idempotent.
    """

    import types

    for module in model_run.modules():
        if module.__class__.__name__ != "Attend":
            continue
        if getattr(module.flash_attn, "__func__", None) is _axis_aware_attention:
            continue
        module.flash_attn = types.MethodType(_axis_aware_attention, module)


def _apply_jit(model_instance, paths: AccelPaths) -> "_JitInstall":
    """Compile the same modules the AOTI build targets, in-process.

    Two process-wide settings are changed here and deliberately not restored.
    Both have to outlive this call because ``torch.compile`` is lazy -- nothing
    is compiled until the first forward -- so a scope that put them back would
    put them back before they were ever read.

    Transactional: a failure partway undoes every replacement already made and
    re-raises, so the caller's degradation to eager is true of the model too.
    """

    import torch

    if _OPERATOR_INDUCTOR_CACHE_DIR is None:
        paths.inductor.mkdir(parents=True, exist_ok=True)
        # Inductor's default cache lives in the system temp directory, so a
        # cleanup silently costs the 4-minute cold compile again. Keep it
        # beside the rest.
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(paths.inductor)
    # Without MSVC, Dynamo would try to build a C++ guard with cl.exe. Global,
    # and the only torch.compile user in the process is this one.
    torch._dynamo.config.enable_cpp_symbolic_shape_guards = False

    model_run = model_instance.model_run
    install = _JitInstall()
    try:
        # Already there for a model built by `_build_separator`; a model
        # handed in some other way must not be traced with upstream's.
        install_axis_attention(model_run)
        for block in model_run.layers:
            for index in range(len(block)):
                install.replace(block, index, torch.compile)
        install.replace(model_run, "band_split", torch.compile)
        install.replace(model_run.mask_estimators, 0, torch.compile)
    except BaseException:
        install.revert()
        raise
    return install


def revert_jit(
    result: AccelerationResult,
    exc: BaseException,
    paths: Optional[AccelPaths],
) -> AccelerationResult:
    """Undo an installed JIT whose lazy compile failed at the first forward.

    The model goes back to eager in place -- no second copy of the weights,
    which the smaller GPU budgets could not hold. The managed Inductor cache is
    dropped, since this is exactly where a half-written kernel would live, and
    the verdict is recorded so the next run does not pay the cold compile to
    fail the same way. One exception: out of memory says nothing about the
    compiler, so it degrades this run only.
    """

    import torch

    reason = _describe(exc)
    if result.rollback is not None:
        result.rollback.revert()
    if paths is not None and _OPERATOR_INDUCTOR_CACHE_DIR is None:
        # Our own compile cache -- the same `shutil.rmtree` the AOTI paths use.
        shutil.rmtree(paths.inductor, ignore_errors=True)
    persistent = not isinstance(exc, torch.OutOfMemoryError)
    if paths is not None and persistent:
        write_probe(paths, "jit", "unavailable", reason)
    current_reporter().warning(
        "separator-jit-failed",
        f"separator JIT failed on first use ({reason}); reverted to eager.",
        impact="分离会慢一些",
        action=(
            f"想再试一次就删掉 {paths.root}"
            if paths is not None and persistent
            else ""
        ),
    )
    return AccelerationResult(
        requested=result.requested,
        effective="eager",
        rollback=None,
        fallback_reason=reason,
    )


def apply_acceleration(
    model_instance,
    backend: str,
    paths: Optional[AccelPaths],
) -> AccelerationResult:
    """Install `backend` on a freshly warmed master model; report what stuck.

    Never raises. Anything that goes wrong here costs speed, not the run, so
    every failure degrades and says so on stderr rather than propagating.
    """

    if backend == "eager" or paths is None:
        return AccelerationResult(requested=backend, effective="eager")

    def degraded(exc: BaseException) -> AccelerationResult:
        return AccelerationResult(
            requested=backend, effective="eager", fallback_reason=_describe(exc)
        )

    from . import separator_aoti

    if backend == "aoti":
        if not aoti_package_ready(paths):
            # A build that died partway leaves files behind, and build_packages
            # refuses a non-empty directory. Clearing first keeps that crash
            # from being recorded as "this machine cannot build", which would
            # turn one interrupted run into a permanent downgrade.
            # `shutil.rmtree` rather than `fsops.remove_tree`: this is our own
            # compile cache, holds nothing a user put there, and must not raise.
            shutil.rmtree(paths.aoti, ignore_errors=True)
            # Reported as progress, not as entering the stage: the stage is
            # already running, and announcing it again would draw a second
            # stage line and send an event renderer a second "entered vocal".
            # Not a warning either -- nothing is wrong. But a silent
            # 90-second pause before the first block reads as a hang.
            current_reporter().progress(
                "vocal",
                completed=0,
                detail="正在为本机编译分离器（约 90 秒，仅一次）",
            )
            try:
                # Against the live model: the master is already resident and
                # warmed, and a second copy of the weights would not fit inside
                # the smaller GPU budgets.
                separator_aoti.build_packages(
                    paths.aoti,
                    model_instance=model_instance,
                )
            except Exception as exc:
                write_probe(paths, "aoti", "unavailable", _describe(exc))
                # Our own compile cache again -- see above for why it stays
                # `shutil.rmtree`.
                shutil.rmtree(paths.aoti, ignore_errors=True)
                # The verdict is cached so the next run does not pay the build
                # again, which also means a one-off failure (a busy GPU, a full
                # disk) holds until `PROBE_RETRY_SEC` runs out. Name the
                # directory that clears it sooner.
                current_reporter().warning(
                    "separator-compile-unavailable",
                    f"separator compilation unavailable ({_headline(exc, paths)}); continuing "
                    "without it.",
                    impact="分离会慢一些",
                    action=f"想再试一次就删掉 {paths.root}",
                )
                return degraded(exc)
        try:
            separator_aoti.load_packages(model_instance, paths.aoti)
        except Exception as exc:
            # A package that will not load is stale, not merely slow: drop it.
            # Record the failure too -- without it a package that builds fine
            # and then never loads costs the full build again on every run.
            # Our own compile cache again -- see above for why it stays
            # `shutil.rmtree`.
            shutil.rmtree(paths.aoti, ignore_errors=True)
            write_probe(paths, "aoti", "unavailable", "load: " + _describe(exc))
            current_reporter().warning(
                "separator-package-unusable",
                f"separator package unusable ({_headline(exc, paths)}); discarded, continuing "
                "without it.",
                impact="分离会慢一些",
                action=f"想再试一次就删掉 {paths.root}",
            )
            return degraded(exc)
        write_probe(paths, "aoti", "ok")
        return AccelerationResult(requested=backend, effective="aoti")

    if backend == "jit":
        try:
            rollback = _apply_jit(model_instance, paths)
        except Exception as exc:
            current_reporter().warning(
                "separator-jit-unavailable",
                f"separator JIT unavailable ({exc}); continuing without it.",
                impact="分离会慢一些",
            )
            return degraded(exc)
        return AccelerationResult(requested=backend, effective="jit", rollback=rollback)

    return AccelerationResult(requested=backend, effective="eager")


def select_backend(
    paths: Optional[AccelPaths],
    duration_sec: float,
    *,
    buildable: Optional[bool] = None,
) -> str:
    """Choose between ``aoti``, ``jit`` and ``eager`` for this run.

    ``buildable`` overrides the toolchain probe; a recorded failure in the probe
    outranks both, since a compiler that is present can still fail to produce a
    usable package.
    """

    if paths is None or not triton_available():
        return "eager"
    from ...runtime.device import is_rocm, is_xpu

    if is_xpu():
        # Not because Triton is missing -- the XPU wheel brings triton-xpu on
        # both platforms -- but because no compiled tier has ever been run on an
        # Intel card: AOTI packages link cudart, and the JIT tier's numbers and
        # guards were all taken on NVIDIA. Eager until one is measured there.
        return "eager"
    if is_rocm():
        # No AOTI tier: its packages link cudart and have only ever run on
        # NVIDIA. At most the JIT tier, whose Triton comes with the ROCm wheel
        # on Linux; on Windows the Triton that exists is triton-windows, an
        # NVIDIA-only build, so eager is the whole tier list there.
        if os.name == "nt":
            return "eager"
        if duration_sec >= JIT_MIN_DURATION_SEC and not ruled_out(read_probe(paths), "jit"):
            return "jit"
        return "eager"
    if aoti_package_ready(paths):
        return "aoti"
    if buildable is None:
        buildable = aoti_buildable()
    probe = read_probe(paths)
    if buildable and not ruled_out(probe, "aoti"):
        # No package yet and nothing says building one will fail: worth the
        # one-off build, which pays off at every input length.
        return "aoti"
    if duration_sec >= JIT_MIN_DURATION_SEC and not ruled_out(probe, "jit"):
        return "jit"
    return "eager"
