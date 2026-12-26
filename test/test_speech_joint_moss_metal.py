"""Local MOSS's Apple engine (`moss_local.metal`) on a tiny random model: what the rescue and the forced decode rely on.
Needs MLX, not a GPU (it runs on MLX's CPU device); the real weights are checked against the CUDA decoder by a script in `explore/`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from finesub.speech.joint.moss_local import metal as M  # noqa: E402

LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD, VOCAB = 2, 32, 4, 2, 8, 64


@pytest.fixture(autouse=True)
def on_the_cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    at = "model.language_model."

    def weight(*shape):
        return mx.array(rng.standard_normal(shape).astype(np.float32) / np.sqrt(shape[-1]))

    w = {at + "embed_tokens.weight": weight(VOCAB, HIDDEN), at + "norm.weight": mx.ones(HIDDEN)}
    for i in range(LAYERS):
        layer = f"{at}layers.{i}."
        w |= {layer + "input_layernorm.weight": mx.ones(HIDDEN),
              layer + "post_attention_layernorm.weight": mx.ones(HIDDEN),
              layer + "self_attn.q_norm.weight": mx.ones(HEAD), layer + "self_attn.k_norm.weight": mx.ones(HEAD),
              layer + "self_attn.q_proj.weight": weight(HEADS * HEAD, HIDDEN),
              layer + "self_attn.k_proj.weight": weight(KV_HEADS * HEAD, HIDDEN),
              layer + "self_attn.v_proj.weight": weight(KV_HEADS * HEAD, HIDDEN),
              layer + "self_attn.o_proj.weight": weight(HIDDEN, HEADS * HEAD),
              layer + "mlp.gate_proj.weight": weight(48, HIDDEN), layer + "mlp.up_proj.weight": weight(48, HIDDEN),
              layer + "mlp.down_proj.weight": weight(HIDDEN, 48)}
    got = M.Model.__new__(M.Model)
    got.w = w
    got.text = SimpleNamespace(num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                               head_dim=HEAD, rms_norm_eps=1e-6, rope_theta=1e6, max_position_embeddings=1 << 20)
    return got


@pytest.fixture
def decoder(model, monkeypatch):
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    monkeypatch.setattr(M, "prompt_embeds", lambda m, inputs: m.w["model.language_model.embed_tokens.weight"][
        mx.array(prompt[:-1])][None])
    return M.Decoder(model, {"input_ids": torch.tensor([prompt])}, 512, 8.0)


IDS = [int(x) for x in np.random.default_rng(1).integers(0, VOCAB, 300)]


def close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool((a - b).abs().max() < 0.05)  # K/V are bf16


def test_the_logits_are_a_float32_tensor_the_next_step_does_not_write_into(decoder):
    first = decoder.logits(IDS[0])
    kept = first.clone()
    for tok in IDS[1:20]:
        decoder.logits(tok)
    assert first.dtype == torch.float32 and first.device.type == "cpu" and first.equal(kept)


def test_a_rewind_goes_on_from_the_prefix_and_what_was_written_past_it_is_not_read(decoder):
    start = decoder.pos
    want = [decoder.logits(t) for t in IDS[:40]]
    decoder.pos = start + 10
    for tok in reversed(IDS[:40]):  # another continuation, further than the one checked
        decoder.logits(tok)
    decoder.pos = start + 10
    assert all(close(decoder.logits(t), w) for t, w in zip(IDS[10:40], want[10:]))


@pytest.mark.parametrize("size", [1, 2, 128, 129, 300])
def test_a_block_gives_what_single_steps_give(decoder, size):
    start = decoder.pos
    want = [decoder.logits(t) for t in IDS[:size]][-1]
    after = decoder.logits(7)
    decoder.pos = start
    got = M.Blocks(decoder).feed(IDS[:size])
    assert decoder.pos == start + size and close(got, want) and close(decoder.logits(7), after)


def test_a_full_buffer_is_an_error_and_not_a_write_past_it(decoder):
    decoder.pos = decoder.max - 1
    decoder.logits(1)
    with pytest.raises(RuntimeError, match="KV buffer full"):
        decoder.logits(1)


def test_a_pass_that_does_not_fit_the_budget_is_refused(model, monkeypatch):
    monkeypatch.setattr(M, "fits", lambda *a: {"bf16": 0})
    with pytest.raises(RuntimeError, match="leaves no room"):
        M.Decoder(model, {"input_ids": torch.tensor([[1, 2, 3]])}, 16, 1.0)


def test_the_limits_are_put_back(monkeypatch):
    limit = mx.set_memory_limit(1 << 33)
    try:
        with pytest.raises(ValueError):
            with M.runtime(1.0):
                assert mx.set_memory_limit(1 << 30) == 1 << 30
                raise ValueError("decode failed")
        assert mx.set_memory_limit(1 << 33) == 1 << 33
    finally:
        mx.set_memory_limit(limit)
