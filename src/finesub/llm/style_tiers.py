"""A style's tiers: the 档案 lines with a fixed set of bodies that set a task's knob, and the one hold on them.

Two tiers today, each owned by its module: `[字幕长度]` (`length_tier`, the merge thresholds' ratio) and
`[语气词]` (`filler_tier`, which whole-line fillers and backchannels the correction drops). Both resolve the same
way from the task-level style selection (`first_style_tier`), and a knowledge update changes either only on the
user's own words (`tier_line_gate`, owner 2026-11-05).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from finesub.reporting import current_reporter

from .knowledge.base import _match_normalize
from .knowledge.node.proposals import LineChange, LineGate
from .knowledge.style import STYLE_CATEGORY, load_style_entries, profile_fields

#: The section a tier line counts in.
PROFILE_SECTION = "档案"


@dataclass(frozen=True)
class TierLine:
    """One tier's 档案 line: its ``label``, the `ProfileFields` attribute that reads it, the bodies it may take
    (``names``), the warning codes' prefix (``code``), and what a skipped line means for the task (``impact``).
    ``profile_only``: the label names nothing outside 档案; False where a 约定 line may carry it too, as free text
    on the same subject (`[语气词]`: how fillers inside a line are handled), which is no tier line."""

    label: str
    field: str
    names: tuple[str, ...]
    code: str
    impact: str
    profile_only: bool = True


LENGTH = TierLine("字幕长度", "length", ("偏短", "标准", "偏长"), "style-length-tier",
                  "合并门槛按命令行、config.toml 或 1.0 定")
FILLER = TierLine("语气词", "filler", ("保留", "标准", "精简"), "style-filler-tier",
                  "语气词档位按命令行、config.toml 或「标准」定", profile_only=False)
TIER_LINES = (LENGTH, FILLER)


def _entry_tier(line: TierLine, key: str, text: str) -> str:
    """The tier an injected style entry states, "" when it states none or one ``line`` does not know."""

    written = getattr(profile_fields(text), line.field)
    if not written or written in line.names:
        return written
    current_reporter().warning(
        f"{line.code}-unknown",
        f"风格 {key} 的 [{line.label}] 写的是「{written}」，只认 {' / '.join(line.names)}",
        impact=f"这套风格的档位不参与，{line.impact}",
        action=f"把那一行改成 {' / '.join(line.names)} 之一",
    )
    return ""


def first_style_tier(line: TierLine, knowledge_root: str | Path, names: Sequence[str], *,
                     rev: int | None) -> tuple[str, str]:
    """``(tier, style)``: the first style of ``names`` (in the order named) whose injected text at ``rev``
    states a known ``line`` tier, ``("", "")`` when none does. A later style stating another tier is warned about."""

    found = ("", "")
    for key, text in load_style_entries(knowledge_root, names, rev=rev):
        tier = _entry_tier(line, key, text)
        if not tier:
            continue
        if not found[0]:
            found = (tier, key)
        elif tier != found[0]:
            current_reporter().warning(
                f"{line.code}-stacked",
                f"叠用的风格 [{line.label}] 不同：{found[1]} 是{found[0]}，{key} 是{tier}",
                impact=f"按点名顺序里第一套写了档位的 {found[1]}（{found[0]}）定",
            )
    return found


_LABELS = "、".join(f"`[{line.label}]`" for line in TIER_LINES)
#: Why a knowledge update skips a tier line change: the user gave no `--task-summary` to ask for one (not fed
#: back to the model: it may not change a tier at all), or the change moves the line or puts it outside 档案
#: (fed back, like any other rejection).
TIER_HELD = f"用户没有写本任务的说明（`<task_summary>`），本任务不加、不改、不删 {_LABELS}"
TIER_PROFILE_ONLY = f"{_LABELS} 的档位行只在「档案」节里加、改、删，不挪动、不写进别的节"


def tier_line_gate(user_summary: bool) -> LineGate:
    """A knowledge update's hold on a style's tier lines (owner 2026-11-05): without the user's own task summary
    (``user_summary`` False) every change that adds, rewrites, removes or moves such a line is skipped; with it,
    the model decides whether the summary asks for a tier, and only a move or a line landing outside the 档案
    section is skipped (a move's `LineChange.section` is where the line is, not where it goes). A label that
    also names free-text lines (`TierLine.profile_only` False) is held only in 档案, and on a move, which may
    take it there. The flows that maintain a style on the user's words (`ingest`, `repair`, a human edit) apply
    without this gate."""

    labels = {_match_normalize(line.label): line for line in TIER_LINES}

    def tier_change(change: LineChange) -> bool:
        for payload in (change.before, change.after):
            line = labels.get(_match_normalize(str((payload or {}).get("label") or ""))) if payload else None
            if line is not None and (line.profile_only or change.section == PROFILE_SECTION
                                     or change.op == "move_line"):
                return True
        return False

    def gate(change: LineChange) -> str:
        if change.category != STYLE_CATEGORY or not tier_change(change):
            return ""
        if not user_summary:
            return TIER_HELD
        if change.op == "move_line" or (change.after is not None and change.section != PROFILE_SECTION):
            return TIER_PROFILE_ONLY
        return ""

    return gate
