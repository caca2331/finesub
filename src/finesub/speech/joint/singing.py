"""Where a source is sung: the singing output of FireRedVAD's audio event detector (AED), for the repairs' gates.

The repairs ask whether a gap holds a voice before they spend a request on it (`repair.gaps`, MOSS Pro's gap
re-request, Gemini's dense-text check, local MOSS's rescues); Silero on the mix hears little of a song under its music,
so a song a model left out stayed out. The detector reads the mix itself: one pass over the whole source on the CPU
(`--song-rescue`, `docs/joint-asr.md`「退化的修补」).

Why this detector and these numbers (the song-repair-recall plan, 2026-12): at THRESHOLD it found all 130 held-out
song segments, opened 9 of 192 instrumental stretches and 2.7 talk stretches an hour; the gaps it opens are the
ones a gap check asks about only from LEAST s on, shorter ones being mostly ad-libs the reader would delete anyway.

The model (DFSMN, 2.4 MB, Apache-2.0) is the manifest's `fireredvad-aed` entry, fetched and verified on the
project's download route (`docs/download-routes.md`) on first use, its network in `dfsmn.py`. Its features are
torchaudio's Kaldi fbank with the checkpoint's CMVN, the same numbers as the package's own front end (2026-12-10: the
singing probability within 3e-5, no 10 ms frame on the other side of THRESHOLD over two minutes of song). A load
that fails is not tried again in the process; each source then warns, its gates read Silero on the mix alone and
`metadata.joint_asr.song_rescue` says `unavailable`.
"""

from __future__ import annotations

import argparse
import struct
import threading
from pathlib import Path
from typing import Any, Callable

from ...reporting import current_reporter

MANIFEST_ID = "fireredvad-aed"
#: The smoothed singing probability a 10 ms frame is sung at (the package's default is 0.5: it opened instrumental
#: stretches and talk over music the gates then asked about).
THRESHOLD = 0.8
#: Frames in the trailing mean the probability is smoothed by (the package's own `smooth_window_size`).
SMOOTH = 5
HOP = 0.01
#: Frames per forward, as the package runs a long input (its `chunk_max_frame`, 5 minutes).
CHUNK = 30000
#: The singing output among speech, singing and music.
SINGING = 1
#: Seconds a gap is at least for the detector to be asked about it.
LEAST = 10.0
#: Seconds of singing that open a gap Silero on the mix does not.
GATE = 1.0
#: A gap the mix opened is a song when at least this share of it is sung (a song's mix often has a second or two
#: Silero takes for speech).
SONG_SHARE = 0.5

#: `--song-rescue` (`[asr] song_rescue`): auto is on; off leaves the gates to Silero on the mix.
MODES = ("auto", "on", "off")

_SR, _WINDOW, _SHIFT = 16000, 400, 160


def enabled(value: str) -> bool:
    value = value.strip().lower()
    if value not in MODES:
        raise ValueError(f"--song-rescue must be one of {', '.join(MODES)} (got {value!r})")
    return value != "off"


class SingingUnavailable(RuntimeError):
    pass


class Detector:
    def __init__(self) -> None:
        import torch

        from ..runtime import hf_weights
        from .dfsmn import DetectModel

        directory = hf_weights.prepare_directory(MANIFEST_ID)
        if directory is None:
            raise SingingUnavailable("could not fetch the FireRedVAD model")
        # The checkpoint keeps its hyper-parameters as an argparse.Namespace beside the weights: allowed by name,
        # nothing else is unpickled.
        with torch.serialization.safe_globals([argparse.Namespace]):
            package = torch.load(directory / "AED" / "model.pth.tar", map_location="cpu", weights_only=True)
        self._model = DetectModel(package["args"])
        self._model.load_state_dict(package["model_state_dict"], strict=True)
        self._model.eval()
        self._mean, self._scale = _cmvn(directory / "AED" / "cmvn.ark")

    def probabilities(self, pcm):
        """The singing probability per 10 ms frame (Kaldi's framing: 25 ms windows, none past the end) of 16 kHz
        int16 samples, unsmoothed."""
        import numpy as np
        import torch
        from torchaudio.compliance import kaldi

        frames = 0 if len(pcm) < _WINDOW else 1 + (len(pcm) - _WINDOW) // _SHIFT
        out = np.zeros(frames, np.float32)
        for k in range(0, frames, CHUNK):
            n = min(CHUNK, frames - k)
            wave = torch.from_numpy(pcm[k * _SHIFT:(k + n - 1) * _SHIFT + _WINDOW].astype(np.float32))[None]
            feat = kaldi.fbank(wave, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, energy_floor=0.0,
                               sample_frequency=_SR)
            feat = (feat - self._mean) * self._scale
            with torch.inference_mode():
                out[k:k + n] = self._model(feat[None])[0, :, SINGING].numpy()
        return out


def _cmvn(path: Path):
    """(mean, 1 / std) per fbank bin from a Kaldi binary stats matrix (`\\0B`, `DM ` for doubles, rows and columns as
    int32 each after a size byte): sums over the count in the last column, then sums of squares, the variance
    floored as Kaldi's own reader floors it."""
    import numpy as np
    import torch

    raw = path.read_bytes()
    if raw[:6] != b"\0BDM \4" or raw[10] != 4:
        raise SingingUnavailable(f"{path.name} is not a Kaldi double matrix")
    rows, cols = struct.unpack("<i", raw[6:10])[0], struct.unpack("<i", raw[11:15])[0]
    stats = np.frombuffer(raw[15:15 + 8 * rows * cols], "<f8").reshape(rows, cols)
    count = stats[0, -1]
    mean = stats[0, :-1] / count
    variance = np.maximum(stats[1, :-1] / count - mean ** 2, 1e-20)
    return torch.from_numpy(mean).float(), torch.from_numpy(1.0 / np.sqrt(variance)).float()


def spans_of(probabilities) -> list[tuple[float, float]]:
    """The sung spans in seconds: each frame's probability averaged with up to SMOOTH - 1 frames before it, at
    THRESHOLD or more."""
    import numpy as np

    if not len(probabilities):
        return []
    sums = np.cumsum(np.concatenate([[0.0], probabilities]))
    k = np.arange(len(probabilities))
    lo = np.maximum(0, k - SMOOTH + 1)
    sung = np.concatenate([[False], (sums[k + 1] - sums[lo]) / (k + 1 - lo) >= THRESHOLD, [False]])
    edges = np.flatnonzero(sung[1:] != sung[:-1])
    return [(float(a) * HOP, float(b) * HOP) for a, b in zip(edges[::2], edges[1::2])]


_DETECTOR: Detector | None = None
#: Why the process's one load failed: not tried again (a missing download would cost every source its timeout).
_FAILED: str | None = None
#: Batch items on the network lane may reach the first load together; the model itself holds no state.
_LOAD = threading.Lock()


def detector() -> Detector | None:
    """The process's detector, loaded on first use; None when it could not load (`unavailable` says why)."""
    global _DETECTOR, _FAILED
    with _LOAD:
        if _DETECTOR is None and _FAILED is None:
            try:
                _DETECTOR = Detector()
            except Exception as error:  # noqa: BLE001 -- a fetch, a pinned digest, a load: the gates go on without it
                _FAILED = str(error)[:300] or type(error).__name__
    return _DETECTOR


def unavailable() -> str | None:
    """Why the process's detector could not load, or None (loaded, or not tried yet)."""
    return _FAILED


def sung_spans(pcm: Callable[[], Any]) -> list[tuple[float, float]]:
    """Where the source is sung (`spans_of`); `pcm()` its 16 kHz int16 samples, asked only when the detector loaded.
    When it could not, none, warned for each source (a batch's later items would otherwise lose it silently)."""
    found = detector()
    if found is None:
        current_reporter().warning(
            "joint-singing", f"唱歌检测模型加载失败（{_FAILED}），这份素材的修补只听混音上的 Silero（本进程不再重试）",
            impact="伴奏下的歌声漏转了不会补", action="检查网络或下载路线后重跑这一步")
        return []
    return spans_of(found.probabilities(pcm()))
