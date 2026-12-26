"""The Roformer on a Mac's GPU: the network between STFT and iSTFT written out in MLX, over the torch model's weights.

`Network` stands where audio-separator keeps the torch model (`model_run`): `demix.separate_waveform` calls it with a
torch chunk and gets one back. The two transforms stay torch's, on the CPU, so only the network's arithmetic differs
from the other platforms': fp16 after the bands' norm, as CUDA's autocast. MLX rather than torch's MPS backend because
the latter takes 32 minutes per hour of audio in fp32 and 22 under autocast, against 4 here on an M5 Pro.

Only what BS-Roformer ep_317 uses is written (one stem, no linear transformers, one time and one frequency layer a
block); a checkpoint of another shape raises on a missing name. Checked against torch's CPU output and the CUDA stems
(the scripts are in `explore/`): do that again when the checkpoint, `mlx` or this arithmetic changes.
"""

from __future__ import annotations

import threading

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

HEADS, HEAD_DIM = 8, 64


def _linear(w: dict, x: mx.array, name: str) -> mx.array:
    y = x @ w[name + ".weight"].T
    return y + w[name + ".bias"] if name + ".bias" in w else y


def _norm(w: dict, x: mx.array, name: str) -> mx.array:
    return mx.fast.rms_norm(x, w[name + ".gamma"], 1e-12)


def _band(w: dict, x: mx.array, at: str) -> mx.array:
    """One band of the spectrum to the network's width. In fp32 and with next to no epsilon up to the norm: torch's
    divides by the length however small it is, and a band of a quiet or upsampled source is as small as 1e-7, where
    fp16 has no digits left and `_norm`'s epsilon (added to the mean square, not a floor) would swallow it."""
    gamma = w[at + "0.gamma"]
    x = mx.fast.rms_norm(x, gamma.astype(mx.float32), 1e-30).astype(gamma.dtype)
    return _linear(w, x, at + "1")


def _layer(w: dict, x: mx.array, at: str) -> mx.array:
    """One transformer layer over `(batch, positions, width)`: gated rotary attention, then the feed-forward."""
    y = _norm(w, x, at + "0.norm")
    b, n, _ = y.shape
    q, k, v = _linear(w, y, at + "0.to_qkv").reshape(b, n, 3, HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)
    q, k = (mx.fast.rope(t, HEAD_DIM, traditional=True, base=10000.0, scale=1.0, offset=0) for t in (q, k))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM ** -0.5)
    out = out * mx.sigmoid(_linear(w, y, at + "0.to_gates")).transpose(0, 2, 1)[..., None]
    x = x + _linear(w, out.transpose(0, 2, 1, 3).reshape(b, n, -1), at + "0.to_out.0")
    y = _linear(w, _norm(w, x, at + "1.net.0"), at + "1.net.1")
    return x + _linear(w, nn.gelu(y), at + "1.net.4")


class Network(torch.nn.Module):
    """The torch model's `forward`, `(1, channels, samples)` to the same shape. One caller at a time (`_lock`): the
    items of a batch share it from their own threads, and MLX's evaluation is not theirs to interleave."""

    def __init__(self, model: torch.nn.Module, dtype: mx.Dtype = mx.float16):
        super().__init__()
        # `demix.separate_waveform` asks the parameters where to put a chunk
        self.on = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self._lock = threading.Lock()
        self._w = {k: mx.array(v.float().cpu().numpy()).astype(dtype) for k, v in model.state_dict().items()}
        mx.eval(self._w)
        self._bands, self._depth = tuple(model.band_split.dim_inputs), len(model.layers)
        # The weights go in as an argument: captured, they would live on in each calling thread's compile cache.
        self._run = mx.compile(self._masks)
        self._stft = dict(model.stft_kwargs)
        self._window = torch.hann_window(self._stft["win_length"])

    def _masks(self, w: dict, x: mx.array) -> mx.array:
        parts = mx.split(x, np.cumsum(self._bands)[:-1].tolist(), axis=-1)
        x = mx.stack([_band(w, part, f"band_split.to_features.{i}.") for i, part in enumerate(parts)],
                     axis=1)  # time, band, width
        for i in range(self._depth):
            x = _layer(w, x.transpose(1, 0, 2), f"layers.{i}.0.layers.0.").transpose(1, 0, 2)
            x = _layer(w, x, f"layers.{i}.1.layers.0.")
        x = _norm(w, x, "final_norm")
        out = []
        for i in range(len(self._bands)):
            at = f"mask_estimators.0.to_freqs.{i}.0."
            a, b = mx.split(_linear(w, mx.tanh(_linear(w, x[:, i], at + "0")), at + "2"), 2, axis=-1)
            out.append(a * mx.sigmoid(b))
        return mx.concatenate(out, axis=-1).astype(mx.float32)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(audio[0].float(), **self._stft, window=self._window, return_complex=True)
        channels, bins, frames = spec.shape
        x = torch.view_as_real(spec).permute(2, 1, 0, 3).reshape(frames, bins * channels * 2)
        with self._lock:
            mask = torch.from_numpy(np.array(self._run(self._w, mx.array(x.numpy()))))
        mask = torch.view_as_complex(mask.reshape(frames, bins, channels, 2).permute(2, 1, 0, 3).contiguous())
        return torch.istft(spec * mask, **self._stft, window=self._window)[None]

    def release(self) -> None:
        """Give the weights and MLX's freed blocks back (whoever still holds this module holds an empty one)."""
        with self._lock:
            self._w = {}
            mx.clear_cache()
