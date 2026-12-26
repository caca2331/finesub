"""Open MOSS-Transcribe-Diarize decoded in-process with token-level control (rewind, forced tokens, logits rules):
the face the rescue (`rescue.py`) and the forced decode (`forced.py`) work against, and what every engine shares
(model, prompts, the length of a pass).

The engine is this machine's (`engine`): `cuda.py` with `blocks.py` on an NVIDIA card, `metal.py` on Apple Silicon.
Each has the same names -- `load`, `encode_inputs`, `fits`, `compact_kv`, `Decoder`, `Blocks`, `runtime`,
`release_memory`, `check` -- and the functions below pass on to it. What they rely on:

- `Decoder(model, inputs, budget, budget_gib, kv)`: the prompt prefilled; `.logits(token)` appends `token` at `.pos`
  and returns the next token's logits as a float32 torch tensor, `.pos = k` rewinds for free (the K/V of the prefix
  are in the buffers), `.max` positions, `.prompt` ids, `.cache.kv` the K/V format;
- `Blocks(decoder).feed(ids)`: known tokens in one forward, the logits after the last;
- `model.generation_config.eos_token_id`;
- everything within `budget_gib`, what the engine's allocator may hold; `runtime` puts the cap on the process.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np

MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
#: Its entry in `finesub_bootstrap/model-manifest.json` (revision pinned, every file's digest).
MANIFEST_ID = "moss-transcribe-diarize"
SR = 16000
#: K/V positions come in multiples of this (CUDA: one graph per bucket).
BUCKET = 2048
#: GPU memory the process uses outside the engine's allocator (CUDA context, cuBLAS workspace, Triton modules): 0.27-0.29 GiB
#: after a decode on the RTX 5070 Ti under Windows. A tier's figure is what the whole process may use
#: (`resources.usable_gib`), so the allocator gets the rest.
CONTEXT_GIB = 0.3
#: Left free of the budget: on Windows PyTorch reserves 0.25-0.5 GiB above allocated (no expandable segments); a second
#: pass in the same process went out of memory at 0.3.
MARGIN_GIB = 0.5
#: Prompt tokens per second of audio (50 048 for an hour), and the prompt's text around them (the upstream prompt is
#: 64 tokens, a later part's with the Japanese example 130, plus the chat template).
AUDIO_TOKENS_PER_SECOND = 13.9
PROMPT_TEXT_TOKENS = 200
#: Upstream's prompt and its English recipe (`moss_transcribe_diarize.inference_utils.DEFAULT_PROMPT` and
#: `examples/prompts.md`, github.com/OpenMOSS/MOSS-Transcribe-Diarize, Apache-2.0). Other languages get the default:
#: MOSS has no language parameter, and under the Chinese prompt an English talk came out in German.
DEFAULT_PROMPT = ("请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
                  "并在段末标注结束时间戳，以清晰标明该段语音范围。")
PROMPTS = {
    "en": "Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), "
          "then the spoken text, and end with the segment timestamp.",
}
#: Appended to the prompt of a later part's main pass (a part that starts mid-recording), per language. Without it
#: about one later part in four wrote no commas or no sentence ends for the whole part; with it none of 77 Japanese
#: later parts did (docs/joint-asr.md, design table, 本地 MOSS 的后段). One concrete sentence and a checked example in
#: plain text (no timestamps or labels: given in the model's own format, it skipped the part's opening or wrote
#: next to nothing); the example is everyday talk with no names, so there is nothing in it to read out. Gap windows
#: keep the plain prompt; comma re-decodes (`rescue.punctuate`) take the Japanese one in every part.
MIDSTART = {
    "ja": "正文照常加上标点符号（如「、」「。」「？」），例如：\n" + "\n".join((
        "そう考えると、結構前からやってたんですね。",
        "そうだね、もう3年ぐらいかな。",
        "え、そんなに？",
        "うん、最初の頃はまだ全然慣れてなくて、毎回緊張してました。")),
}


def prompt_for(language: str | None, later: bool = False) -> str:
    """The prompt for `language`; `later`: with the language's `MIDSTART` where it has one (a later part's main pass,
    and every comma re-decode)."""
    language = (language or "").lower()
    prompt = PROMPTS.get(language, DEFAULT_PROMPT)
    return prompt + MIDSTART.get(language.split("-")[0], "") if later else prompt


def chat_text(processor, prompt: str) -> str:
    """The prompt as the model's chat text. The message is upstream's (`build_transcription_messages`); the audio path
    in it is not read, the array given to the processor is."""
    messages = [{"role": "user", "content": [{"type": "audio", "audio": "x.wav"},
                                             {"type": "text", "text": prompt.strip() or DEFAULT_PROMPT}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def engine() -> ModuleType:
    """This machine's engine module."""
    from ...runtime.device import is_apple_silicon

    if is_apple_silicon():
        from . import metal

        return metal
    from . import cuda

    return cuda


def load(plan):
    """(model, processor) at the manifest's revision, the model on the GPU in bf16."""
    return engine().load(plan)


def encode_inputs(processor, audio: np.ndarray, prompt: str):
    """Prompt tensors for one 16 kHz float array."""
    return engine().encode_inputs(processor, audio, prompt)


def fits(model, prompt_tokens: int, budget_gib: float) -> dict[str, int]:
    """K/V positions each format the engine has fits beside what is allocated now and the prefill's peak."""
    return engine().fits(model, prompt_tokens, budget_gib)


def Decoder(model, inputs, budget: int, budget_gib: float, kv: str | None = None):
    return engine().Decoder(model, inputs, budget, budget_gib, kv)


def Blocks(decoder):
    return engine().Blocks(decoder)


def runtime(budget_gib: float):
    """Context: the process set up for a local MOSS step (the allocator capped at the budget), undone on exit."""
    return engine().runtime(budget_gib)


def release_memory() -> None:
    """Hand the allocator's freed blocks back."""
    engine().release_memory()


def longest_pass(model, out_per_second: float, budget_gib: float, text_tokens: int = PROMPT_TEXT_TOKENS,
                 kv: str | None = None) -> float:
    """Seconds of audio one pass holds within the budget, in whole minutes: its prompt and `out_per_second` output
    tokens (+ 512) in the most compact K/V format the card runs (`kv` given: in that one). A longer source is cut
    into parts."""
    kv = kv or engine().compact_kv()
    for minutes in range(90, 0, -1):  # upstream: up to 90 minutes in one pass
        prompt = int(AUDIO_TOKENS_PER_SECOND * 60 * minutes) + text_tokens
        if fits(model, prompt, budget_gib)[kv] >= prompt + out_per_second * 60 * minutes + 512:
            return 60.0 * minutes
    raise RuntimeError(f"the GPU memory budget ({budget_gib:.2f} GiB) holds no minute of audio")


def check_transformers(backend: str = "moss-local") -> None:
    """Fail with a sentence, not a traceback, when transformers is missing or this machine's engine cannot work with
    what is installed (its `check`). `backend`: the `--asr` value the sentence names."""
    try:
        import transformers  # noqa: F401
    except ImportError as e:
        raise RuntimeError(f'--asr {backend} needs the [asr] extra: pip install -e ".[asr]"') from e
    engine().check(backend)
