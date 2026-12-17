"""Request-local bindings for the pinned mlx-whisper 0.4.3 seek loop.

No upstream globals or model methods are mutated. The released function is
compiled in a private namespace with one bounded timestamp-split adaptation
(mlx_seek); all other code is the MIT-licensed mlx_whisper/transcribe.py
(Copyright 2023 Apple Inc.). Its unmodified source digest is provenance.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
from types import SimpleNamespace


class RequestModel:
    """A model view whose decode is local to one owner; everything else is the loaded model's."""
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.owner.model, name)

    def decode(self, mel, options):
        return self.owner._decode(self, mel, options)

    def detect_language(self, mel, tokenizer=None):
        decoding = importlib.import_module("mlx_whisper.decoding")
        return decoding.detect_language(self, mel, tokenizer)


def bind_transcribe(model, timing, split):
    from .mlx_seek import adapt_seek_source

    module = importlib.import_module("mlx_whisper.transcribe")
    upstream = module.transcribe
    source = inspect.getsource(upstream)
    namespace = dict(upstream.__globals__)
    namespace.update(
        ModelHolder=SimpleNamespace(get_model=lambda *_args, **_kwargs: model),
        add_word_timestamps=timing,
        _finesub_split_window=split,
    )
    exec(compile(adapt_seek_source(source), "<finesub-mlx-whisper-0.4.3>", "exec"), namespace)
    digest = hashlib.sha256(source.encode()).hexdigest()
    return namespace[upstream.__name__], digest
