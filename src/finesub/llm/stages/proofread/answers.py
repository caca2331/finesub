"""Reading pass 3's reply: the `<proofread>` block, one changed line per row.

A reply that is not one is refused with a reason the retry hands back to the model; the agent path's validator
(`agent_validators`, `proofread-window`) refuses with the same reasons, so the two never disagree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ...output_protocol import strip_leaked_thought
from ...text_cells import decode_text_cell
from ...validation_codes import coded
from .marks import MergeRules

#: The categories the system prompt numbers under「改什么」.
CATEGORIES = range(1, 7)
#: The one more it numbers in a window with marked rows: the break before a row (`marks`).
BREAK_CATEGORY = 7
#: A text cell the reply left as the input line's own (the prompt lets an unchanged cell say so), filled back in
#: where the change is written into the rows (`restored`).
SAME = "="


class AnswerError(ValueError):
    """The reply did not answer in the agreed form."""


@dataclass(frozen=True)
class Change:
    """One line the model changed: its number in the window (1-based), the category, the line's corrected text
    and translation as they should read -- either may be `SAME`, the input line's own -- and why. `through`: the
    last of the lines it makes one, when it joins some (`marks`); its corrected text may still be `SAME`, theirs joined."""

    position: int
    category: int
    corrected: str
    translation: str
    why: str
    through: int | None = None


def answer_of(text: str) -> str:
    """The reply, or the answer at its end when it is leaked reasoning (`strip_leaked_thought`)."""
    return strip_leaked_thought(text, ("proofread",)) or text


def parse_changes(text: str, count: int, rules: MergeRules | None = None) -> list[Change]:
    """The changed lines of a window of `count` lines. Each line of the block has exactly five fields: a `|` in
    any of them, the reason included, shifts the texts into the wrong columns with nothing to tell, so a line with
    more refuses the reply (the prompt forbids `|` in the reason; the input writes it full-width). The texts are
    read as the prompt wrote them (`\n` a line break). A number
    outside the window or given twice, a category outside 1-6, an empty corrected text or translation, both texts
    `SAME` (a line that changed nothing, which the prompt says to leave out), or a line
    that names the block's own opening tag refuses the reply: the block cannot tell where a reply that opened it
    again meant its answer to start, and a draft above that line would be read as answer. `rules`: the window has
    marked rows, so a number may name several (`12,13`) to join them, within the rules."""
    last = BREAK_CATEGORY if rules is not None else CATEGORIES[-1]
    match = re.search(r"<proofread>(.*?)</proofread>", text or "", re.S)
    if match is None:
        raise AnswerError(coded("missing_block", "没有闭合的 <proofread> 块"))
    out: list[Change] = []
    seen: set[int] = set()
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        if "<proofread>" in line.lower():
            raise AnswerError(coded("reopened_block", f"这一行里又写了 <proofread>，分不清答案从哪开始：{line.strip()!r}"))
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) != 5:
            raise AnswerError(coded("cell_count", f"这一行不是五个字段（哪一列里都不要用半角 |）：{line.strip()!r}"))
        number, category, corrected, translation, why = cells
        corrected, translation = decode_text_cell(corrected), decode_text_cell(translation)
        numbers = [cell.strip() for cell in number.replace("，", ",").split(",")] if rules is not None else [number]
        if not all(n.isascii() and n.isdigit() and 1 <= int(n) <= count for n in numbers):
            raise AnswerError(coded("unknown_id", f"序号不在 1–{count} 里：{line.strip()!r}"))
        named = [int(n) for n in numbers]
        if repeated := [n for n in named if n in seen]:
            raise AnswerError(coded("repeat_id", f"序号 {repeated[0]} 写了两次"))
        if named != list(range(named[0], named[-1] + 1)):
            raise AnswerError(coded("proofread_merge", f"并成一条的几行序号要连着、从小到大：{line.strip()!r}"))
        if not category.isascii() or not category.isdigit() or not 1 <= int(category) <= last:
            raise AnswerError(coded("proofread_category", f"类别不是 1–{last}：{line.strip()!r}"))
        if not corrected.strip() or not translation.strip():
            raise AnswerError(coded("empty_text", f"纠错文或译文是空的：{line.strip()!r}"))
        if len(named) > 1:
            if translation == SAME:
                raise AnswerError(coded("proofread_merge", f"并成一条的，译文要写出并好的整句：{line.strip()!r}"))
            if why_not := rules.refusal(named[0], named[-1], translation):
                raise AnswerError(coded("proofread_merge", f"{why_not}：{line.strip()!r}"))
        elif corrected == SAME and translation == SAME:
            raise AnswerError(coded("proofread_no_change",
                                    f"纠错文和译文都写了 =，这一行什么也没改：没改的行不写，改了的那格写出改后的全文：{line.strip()!r}"))
        seen.update(named)
        out.append(Change(named[0], int(category), corrected, translation, why,
                          named[-1] if len(named) > 1 else None))
    return out


def restored(cell: str, original: str) -> str:
    """A changed line's text cell as it should read: the input line's own where the reply wrote `SAME`."""
    return original if cell == SAME else cell
