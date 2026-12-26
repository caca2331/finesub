"""Open MOSS-Transcribe-Diarize on an Apple GPU (MLX): the same face as `cuda.py`, picked by `decoder.engine`.

The whole model is written out here over the released bf16 safetensors (nothing converted, nothing quantised: the
forced decode's thresholds were set on bf16): Whisper encoder, time merge, adaptor, Qwen3. MLX builds a step's 28
layers lazily and submits them at once, so a plain Python loop is enough where CUDA needs graph replay, and one
forward (`Decoder.feed`) serves the prefill, the single step and the forced decode's blocks.

K/V live in fixed bf16 buffers as on CUDA: `pos` is where the next token goes, so a rewind is setting it back, and what
lies past it is overwritten before anything reads it. The rescue's rules and sampling are torch code, so logits leave
here as a fresh float32 torch tensor on the CPU (0.6 MB a step), never a buffer a later step writes into.

The encoder, the adaptor and the convolution weights' transposition follow vanch007/mlx-MOSS-Transcribe-Diarize
(Apache-2.0, commit d2546316f). Checked layer by layer against the CUDA decoder (the scripts are in `explore/`); do
that again when the model, `mlx` or this file's arithmetic changes.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from ...runtime import hf_weights
from ...runtime.support_levels import note_accelerated_stage
from .decoder import BUCKET, MANIFEST_ID, MARGIN_GIB, MODEL, chat_text

#: What the support notice and the records call this engine's device.
DEVICE = "mlx"
#: The prompt is prefilled this many tokens at a time: the peak is then one block's, whatever the prompt's length.
PREFILL_BLOCK = 2048
#: 30 s chunks the Whisper encoder takes at once.
ENCODER_BATCH = 4
#: Peak above weights + K/V buffers while a pass is prepared: 0.44-0.50 GiB at 1.6 k-7.9 k prompt tokens on an M5 Pro
#: (the encoder's batch; it does not grow with the prompt), + per prompt token its embeddings.
PREFILL_FIXED_GIB = 0.6
PREFILL_PER_TOKEN = 4_096
#: Freed blocks MLX may keep for reuse.
CACHE_GIB = 0.5


class Model:
    """The weights by their released names (`w`), and the two configs the pass logic and this module read."""

    def __init__(self, directory: Path):
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.text = SimpleNamespace(**config["text_config"])
        self.audio = SimpleNamespace(**config["audio_config"])
        self.audio_token_id, self.merge = config["audio_token_id"], config["audio_merge_size"]
        self.generation_config = SimpleNamespace(
            **json.loads((directory / "generation_config.json").read_text(encoding="utf-8")))
        self.w: dict[str, mx.array] = {}
        for file in sorted(directory.glob("*.safetensors")):
            self.w.update(mx.load(str(file)))
        for name in ("conv1", "conv2"):  # PyTorch [out, in, width] -> MLX [out, width, in]
            key = f"model.whisper_encoder.{name}.weight"
            self.w[key] = self.w[key].transpose(0, 2, 1)
        mx.eval(self.w)


def load(plan: hf_weights.HfLoad):
    """Model (on the GPU, bf16) and processor (transformers', on the CPU), at the manifest's revision."""
    from transformers import AutoProcessor

    note_accelerated_stage("local MOSS", DEVICE, way_out="换 --asr local（Whisper）或云端转写")

    def fetch(p: hf_weights.HfLoad):
        return AutoProcessor.from_pretrained(MODEL, revision=p.revision, local_files_only=p.local_files_only,
                                             trust_remote_code=True)

    processor = hf_weights.offline_first(fetch, plan, what="moss-local")
    directory = hf_weights.prepare_directory(MANIFEST_ID)
    if directory is None:
        raise RuntimeError("could not fetch local MOSS's weights")
    return Model(directory), processor


def encode_inputs(processor, audio: np.ndarray, prompt: str):
    """Prompt tensors for one 16 kHz float array, on the CPU."""
    return processor(text=chat_text(processor, prompt), audio=[audio], max_length=131072, return_tensors="pt")


def row_bytes(model: Model) -> int:
    """Bytes one K/V position takes over all layers."""
    c = model.text
    return c.num_hidden_layers * 2 * c.num_key_value_heads * c.head_dim * 2


def fits(model: Model, prompt_tokens: int, budget_gib: float) -> dict[str, int]:
    """K/V positions that fit beside what is allocated now (the weights) and the prefill's peak, per format (bf16
    only here)."""
    free = ((budget_gib - MARGIN_GIB - PREFILL_FIXED_GIB) * 2**30 - mx.get_active_memory()
            - prompt_tokens * PREFILL_PER_TOKEN)
    return {"bf16": max(0, min(model.text.max_position_embeddings, int(free // row_bytes(model)) // BUCKET * BUCKET))}


def check(backend: str) -> None:
    """MLX is there when this module imports: nothing else to ask."""


def compact_kv() -> str:
    """The K/V format that holds the most positions here."""
    return "bf16"


def release_memory() -> None:
    mx.clear_cache()


@contextlib.contextmanager
def runtime(budget_gib: float) -> Iterator[None]:
    """MLX's allocator held to the budget while local MOSS runs (the limits are process-wide; MLX Whisper has its
    own use of them), and its reuse cache kept small: memory is shared with everything else on the machine."""
    limit = mx.set_memory_limit(int(budget_gib * 2**30))
    cache = mx.set_cache_limit(int(CACHE_GIB * 2**30))
    try:
        yield
    finally:
        mx.set_memory_limit(limit)
        mx.set_cache_limit(cache)
        mx.clear_cache()


def _whisper(model: Model, features: mx.array) -> mx.array:
    """Whisper's encoder over `[chunks, 80, 3000]` -> `[chunks, 1500, width]`."""
    w, c, root = model.w, model.audio, "model.whisper_encoder."

    def linear(x, name, bias=True):
        y = x @ w[f"{root}{name}.weight"].T
        return y + w[f"{root}{name}.bias"] if bias else y

    def norm(x, name):
        return mx.fast.layer_norm(x, w[f"{root}{name}.weight"], w[f"{root}{name}.bias"], 1e-5)

    x = features.transpose(0, 2, 1)
    for name, stride in (("conv1", 1), ("conv2", 2)):
        x = nn.gelu(mx.conv1d(x, w[f"{root}{name}.weight"], stride=stride, padding=1) + w[f"{root}{name}.bias"])
    b, n, width = x.shape
    x = x + w[root + "embed_positions.weight"][:n]
    heads, size = c.encoder_attention_heads, width // c.encoder_attention_heads
    for i in range(c.encoder_layers):
        at = f"layers.{i}."
        y = norm(x, at + "self_attn_layer_norm")
        q, k, v = (linear(y, f"{at}self_attn.{p}_proj", bias=p != "k").reshape(b, n, heads, size).transpose(0, 2, 1, 3)
                   for p in "qkv")
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=size ** -0.5)
        x = x + linear(o.transpose(0, 2, 1, 3).reshape(b, n, width), at + "self_attn.out_proj")
        x = x + linear(nn.gelu(linear(norm(x, at + "final_layer_norm"), at + "fc1")), at + "fc2")
    return norm(x, "layer_norm")


def prompt_embeds(model: Model, inputs) -> mx.array:
    """The language model's input embeddings `[1, n - 1, hidden]` for all prompt tokens but the last, the audio's
    in place of its placeholders."""
    if int(inputs["audio_chunk_mapping"].max()) != 0:
        raise ValueError("one audio per prompt")
    w = model.w
    features, lengths = inputs["input_features"], inputs["audio_feature_lengths"].tolist()
    parts = []
    for b in range(0, features.shape[0], ENCODER_BATCH):
        out = _whisper(model, mx.array(features[b:b + ENCODER_BATCH].float().numpy()).astype(mx.bfloat16))
        got = [out[j, :lengths[b + j] * model.merge] for j in range(out.shape[0])]
        mx.eval(got)
        parts += got
    x = mx.concatenate(parts)
    n = x.shape[0] // model.merge
    x = x[:n * model.merge].reshape(n, -1)
    at = "model.vq_adaptor.layers."
    x = nn.silu(x @ w[at + "0.weight"].T + w[at + "0.bias"])
    x = x @ w[at + "2.weight"].T + w[at + "2.bias"]
    audio = mx.fast.layer_norm(x, w[at + "3.weight"], w[at + "3.bias"], model.text.rms_norm_eps)
    ids = inputs["input_ids"][0, :-1].numpy()
    where = np.flatnonzero(ids == model.audio_token_id)
    if len(where) != n:
        raise ValueError(f"the prompt has {len(where)} audio tokens, the audio {n}")
    emb = w["model.language_model.embed_tokens.weight"][mx.array(ids)]
    emb[mx.array(where)] = audio.astype(emb.dtype)
    mx.eval(emb)
    return emb[None]


class Decoder:
    """Greedy-capable single-sequence decoder over one prompt. `logits(token)` appends `token` at `self.pos` and
    returns the next-token logits; `feed(ids)` appends several in one forward and returns those after the last;
    `self.pos = k` rewinds."""

    def __init__(self, model: Model, inputs, budget: int, budget_gib: float, kv: str | None = None):
        if kv not in (None, "bf16"):
            raise ValueError(f"K/V are bf16 on an Apple GPU, not {kv}")
        c = model.text
        n = inputs["input_ids"].shape[1]
        room = fits(model, n, budget_gib)["bf16"]
        self.max = min(room, -(-(n + budget) // BUCKET) * BUCKET)
        if self.max - n < 256:
            raise RuntimeError(f"prompt {n} tokens leaves no room in the memory budget ({room} K/V positions)")
        self.model = model
        at = "model.language_model."
        self._embed, self._norm = model.w[at + "embed_tokens.weight"], model.w[at + "norm.weight"]
        self._layers = [{name: model.w[f"{at}layers.{i}.{name}.weight"] for name in (
            "input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj")} for i in range(c.num_hidden_layers)]
        emb = prompt_embeds(model, inputs)
        shape = (1, c.num_key_value_heads, self.max, c.head_dim)
        self._k = [mx.zeros(shape, mx.bfloat16) for _ in self._layers]
        self._v = [mx.zeros(shape, mx.bfloat16) for _ in self._layers]
        self.cache = SimpleNamespace(kv="bf16", quant=False)
        self.prompt = inputs["input_ids"][0].tolist()
        # All prompt tokens but the last; the last goes through `logits` like every later token.
        for a in range(0, n - 1, PREFILL_BLOCK):
            self._forward(emb[:, a:a + PREFILL_BLOCK], a)
            mx.eval(self._k, self._v)
        del emb
        mx.clear_cache()
        self.pos = n - 1  # position of the next token to feed

    def _forward(self, x: mx.array, pos: int) -> mx.array:
        """The decoder's layers over `[1, n, hidden]` at positions pos .. pos+n-1, their K/V written there."""
        c, n = self.model.text, x.shape[1]
        eps, end = c.rms_norm_eps, pos + n

        def heads(y, count):
            return y.reshape(1, n, count, c.head_dim)

        def rope(y):
            return mx.fast.rope(y.transpose(0, 2, 1, 3), c.head_dim, traditional=False, base=c.rope_theta, scale=1.0,
                                offset=pos)

        for i, w in enumerate(self._layers):
            y = mx.fast.rms_norm(x, w["input_layernorm"], eps)
            q = rope(mx.fast.rms_norm(heads(y @ w["self_attn.q_proj"].T, c.num_attention_heads), w["self_attn.q_norm"],
                                      eps))
            k = rope(mx.fast.rms_norm(heads(y @ w["self_attn.k_proj"].T, c.num_key_value_heads), w["self_attn.k_norm"],
                                      eps))
            v = heads(y @ w["self_attn.v_proj"].T, c.num_key_value_heads).transpose(0, 2, 1, 3)
            self._k[i][:, :, pos:end] = k
            self._v[i][:, :, pos:end] = v
            o = mx.fast.scaled_dot_product_attention(q, self._k[i][:, :, :end], self._v[i][:, :, :end],
                                                     scale=c.head_dim ** -0.5, mask="causal" if n > 1 else None)
            x = x + o.transpose(0, 2, 1, 3).reshape(1, n, -1) @ w["self_attn.o_proj"].T
            y = mx.fast.rms_norm(x, w["post_attention_layernorm"], eps)
            x = x + (nn.silu(y @ w["mlp.gate_proj"].T) * (y @ w["mlp.up_proj"].T)) @ w["mlp.down_proj"].T
        return x

    def feed(self, ids: list[int]) -> torch.Tensor:
        if self.pos + len(ids) > self.max:
            raise RuntimeError(f"KV buffer full at {self.pos}")
        x = self._forward(self._embed[mx.array(ids)][None], self.pos)
        out = mx.fast.rms_norm(x[0, -1], self._norm, self.model.text.rms_norm_eps) @ self._embed.T  # tied head
        self.pos += len(ids)
        return torch.from_numpy(np.array(out.astype(mx.float32)))

    def logits(self, token: int) -> torch.Tensor:
        return self.feed([token])


class Blocks:
    """`feed(ids)`: the ids appended at the decoder's position, BLOCK at a time; -> the logits after the last."""

    BLOCK = 128

    def __init__(self, dec: Decoder):
        self.dec = dec

    def feed(self, ids: list[int]) -> torch.Tensor:
        out = None
        for at in range(0, len(ids), self.BLOCK):
            out = self.dec.feed(ids[at:at + self.BLOCK])
        return out
