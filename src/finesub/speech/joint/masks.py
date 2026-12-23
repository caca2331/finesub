"""Masked words: a service that filters profanity writes stars where the word was (Azure: ピエロ -> ピ**, by the
character where it times characters; an English word whole, its mark with it: `****.`).

A star is punctuation to Unicode, so the code that folds marks into the word before them took the masked word's
time away and wrote a wholly masked utterance onto the end of the line before. These are speech: what decides
whether a mark is folded asks here first. Nothing here knows which service it was; a transcript without stars reads
exactly as before.

* Timed words (`lines.dp_words`): a masked unit with time of its own (`is_spoken`) is a word, spaced as a Latin one
  where it is a whole word (`as_latin`).
* Text with no word times (`lines.units_of`, `lines._words`): a run of stars is a unit, timed like a word.
* A cut next to a star scores as one next to a letter (`text.punct_class`).
* The sentence-boundary model drops punctuation from its input: it reads STAND_IN for a star (`readable`).
"""

from __future__ import annotations

import unicodedata
from typing import Mapping

from ...text import MASK_CHARS

#: What Japanese and Chinese writing itself puts for a withheld character (〇〇); a number to Unicode, so it stays.
STAND_IN = "〇"

_READABLE = str.maketrans({ch: STAND_IN for ch in MASK_CHARS})
_LATIN = str.maketrans({ch: "x" for ch in MASK_CHARS})


def is_mask(text: str) -> bool:
    """Stars, with nothing but other punctuation around them."""
    return any(ch in MASK_CHARS for ch in text) and all(unicodedata.category(ch)[0] == "P" for ch in text)


def is_spoken(unit: Mapping) -> bool:
    """A masked unit (`start`, `end`, `text`) that takes time: a word. One without is a mark like any other."""
    return is_mask((unit.get("text") or "").strip()) and unit["end"] > unit["start"]


def as_latin(text: str) -> str:
    """A masked word of two stars or more as letters, for the space beside it ("the" + "****"); other text as it is.
    A lone star is one character of a script timed by the character, which takes no space."""
    return text.translate(_LATIN) if is_mask(text) and sum(ch in MASK_CHARS for ch in text) > 1 else text


def readable(text: str) -> str:
    """`text` with STAND_IN for each star, the same length."""
    return text.translate(_READABLE)
