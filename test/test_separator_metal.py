"""The separator's network for a Mac's GPU (`separator.metal`) against the torch one it is read from, tiny and random.
Needs MLX and audio-separator, not a GPU (it runs on MLX's CPU device); the real weights are checked in `explore/`."""

from __future__ import annotations

import threading

import pytest
import torch

mx = pytest.importorskip("mlx.core")
roformer = pytest.importorskip("audio_separator.separator.uvr_lib_v5.roformer.bs_roformer")

from finesub.speech.preprocessing.separator import metal  # noqa: E402


@pytest.fixture(autouse=True)
def on_the_cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return roformer.BSRoformer(dim=16, depth=2, stereo=True, num_stems=1, time_transformer_depth=1,
                               freq_transformer_depth=1, linear_transformer_depth=0, dim_head=64, heads=8,
                               flash_attn=True, dim_freqs_in=1025, stft_n_fft=2048, stft_hop_length=441,
                               stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2).eval()


@pytest.fixture(scope="module")
def audio():
    return 0.1 * torch.randn(1, 2, 441 * 40, generator=torch.Generator().manual_seed(1))


def test_it_answers_as_the_torch_network_does(model, audio):
    with torch.no_grad():
        want, got = model(audio), metal.Network(model, mx.float32)(audio)
    assert got.shape == want.shape and got.dtype == torch.float32
    assert (got - want).abs().max() < 1e-4 * want.abs().max()
    assert next(metal.Network(model).parameters()).device.type == "cpu"  # where `demix` then puts a chunk


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_next_to_silence_is_heard_as_torch_hears_it(model, audio, dtype):
    """A quiet stretch, or an upsampled source's bands above its own rate: torch's norm brings them to full size
    however small they are, so the mask is the loud signal's."""
    quiet = 1e-7 * audio
    with torch.no_grad():
        want, network = model(quiet), metal.Network(model, dtype)
        assert (network(quiet) - want).abs().max() < 1e-2 * want.abs().max()
        assert network(torch.zeros_like(audio)).isfinite().all()


def test_a_batchs_threads_share_it_and_release_gives_everything_back(model, audio):
    """The weights must not live on in the compile cache of a thread that called it."""
    before = mx.get_active_memory()
    network = metal.Network(model, mx.float32)
    weights = mx.get_active_memory() - before
    with torch.no_grad():
        want = network(audio)
        got: list[torch.Tensor] = []
        threads = [threading.Thread(target=lambda: got.append(network(audio))) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(got) == 3 and all(torch.equal(g, want) for g in got)
    network.release()
    assert weights > 1 << 20 and mx.get_active_memory() - before < weights / 100  # the compiled graph's scalars stay
