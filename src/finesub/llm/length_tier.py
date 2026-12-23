"""The task's length ratio: which one a correction task runs at, and where it came from.

The merge thresholds follow one ratio per task (`prompt_constants.Thresholds`). It resolves once, after the
task's style is settled and before pass 1's lines are grouped, from: an explicit `--split-length-scale`, the
style's length tier (`[字幕长度]` in its 档案 section), `config.toml`'s `[segmentation] length_scale`, 1.0 --
the same setting (`settings.SPLIT_LENGTH_SCALE`) the ASR splitter reads, with the style's tier between the
flag and the file. It is recorded with the task's choice of passes (`correction_mode.PassChoice`), and a resumed
task keeps the recorded one (`docs/llm_harness_behavior/window-io-and-thresholds.md`「合并门槛与任务长度比例」).

Which style's tier counts: the task-level selection only, read from the revision actually injected. Stacked
styles (`--style A,B`) take the first in the named order that has a tier, a later different one warned about. A
fast window that picks its style itself does not move the ratio (its prompt already states the numbers): a pick
whose tier differs from the task's ratio is warned about (`warn_window_pick`). A tier this module does not know
is warned about and not used.

A style's tier changes only on the user's words (owner 2026-11-05): the flows that maintain a style on them
(`ingest`, `repair`, a human edit) write the 档案 line; a knowledge update after a task writes or changes it only
when the user's own `--task-summary` asks, and holds the line back otherwise (`style_tiers.tier_line_gate`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence

from finesub import settings
from finesub.reporting import current_reporter

from .style_tiers import LENGTH, first_style_tier

#: The three tiers and their ratios (owner 2026-11-04); the names are the style preset's `[字幕长度]` values,
#: which the proposal check holds a written tier to (a test pins the two the same).
TIER_RATIOS: Mapping[str, float] = MappingProxyType(dict(zip(LENGTH.names, (0.8, 1.0, 1.25))))

#: Where a task's ratio came from.
EXPLICIT, STYLE, CONFIG, DEFAULT, RECORD = "explicit", "style", "config", "default", "record"
#: Said beside a dry run's ratio when a model still has to pick the style.
STYLE_UNDECIDED = "风格未定，档位未计入"


@dataclass(frozen=True)
class TaskLengthScale:
    """A task's length ratio, its source (`EXPLICIT` / `STYLE` / `CONFIG` / `DEFAULT` / `RECORD`), and for a
    style's tier the tier and the style it came from. ``note``: what the ratio does not account for yet."""

    value: float
    source: str
    tier: str = ""
    style: str = ""
    note: str = ""

    def to_metadata(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"value": self.value, "source": self.source}
        out.update({key: value for key, value in (("tier", self.tier), ("style", self.style), ("note", self.note))
                    if value})
        return out


def resolve_task_length_scale(explicit: float | None, *, tier: str = "", style: str = "", note: str = "",
                              config_path: str | Path | None = None) -> TaskLengthScale:
    """The ratio a task runs at, when it has none recorded: ``explicit`` (`--split-length-scale`), else the
    style's ``tier`` (named by ``style``), else `config.toml`, else the default 1.0 -- checked against the
    setting's range whichever wins (`settings.SPLIT_LENGTH_SCALE.resolve`)."""

    if explicit is not None:
        return TaskLengthScale(settings.SPLIT_LENGTH_SCALE.resolve(explicit), EXPLICIT, note=note)
    if tier:
        return TaskLengthScale(settings.SPLIT_LENGTH_SCALE.resolve(TIER_RATIOS[tier]), STYLE, tier=tier,
                               style=style, note=note)
    loaded = settings.read(config_path)
    source = CONFIG if settings.SPLIT_LENGTH_SCALE.configured(config=loaded) is not None else DEFAULT
    return TaskLengthScale(settings.SPLIT_LENGTH_SCALE.resolve(config=loaded), source, note=note)


def styles_tier(knowledge_root: str | Path, names: Sequence[str], *, rev: int | None) -> tuple[str, str]:
    """``(tier, style)``: the first style of ``names`` whose injected text states a known `[字幕长度]`
    (`style_tiers.first_style_tier`)."""

    return first_style_tier(LENGTH, knowledge_root, names, rev=rev)


def task_length_scale(explicit: float | None, recorded: float | None, *, knowledge_root: str | Path | None,
                      names: Sequence[str] | None, rev: int | None) -> TaskLengthScale:
    """The ratio a task runs at. ``recorded``: the ratio the task recorded with its choice of passes, which a
    resumed task keeps over everything else -- an explicit one that differs is warned about. ``names``: the
    task-level style selection as injected (at ``rev``); ``None`` while a model still has to pick it (a dry run
    under `auto`, a fast window that picks itself), when the tier is not counted."""

    if recorded is not None:
        if explicit is not None and settings.SPLIT_LENGTH_SCALE.resolve(explicit) != recorded:
            current_reporter().warning(
                "length-scale-recorded",
                f"--split-length-scale {explicit:g} 与这个任务记下的比例 {recorded:g} 不同，续跑沿用记下的",
                impact="合并门槛照任务开始时的比例；ASR 分句若重跑，按这次的值",
                action="要换比例就删掉这个任务的 LLM 产物重跑",
            )
        return TaskLengthScale(recorded, RECORD)
    if explicit is not None:
        # The flag wins over any tier: reading the styles would only warn about tiers that do not decide.
        return resolve_task_length_scale(explicit)
    if names is None:
        return resolve_task_length_scale(None, note=STYLE_UNDECIDED)
    tier, style = styles_tier(knowledge_root, names, rev=rev) if names and knowledge_root is not None else ("", "")
    return resolve_task_length_scale(None, tier=tier, style=style)


def warn_window_pick(knowledge_root: str | Path | None, names: Sequence[str], *, rev: int | None,
                     task_scale: float | None) -> None:
    """A fast window picked its style itself: the tier does not take part (the window's prompt already states
    the task's numbers), so a picked tier whose ratio differs from the task's is said once."""

    if not names or knowledge_root is None or task_scale is None:
        return
    tier, style = styles_tier(knowledge_root, names, rev=rev)
    if tier and TIER_RATIOS[tier] != task_scale:
        current_reporter().warning(
            "style-length-tier-window-pick",
            f"窗口选中的风格 {style} 是{tier}（比例 {TIER_RATIOS[tier]:g}），这个任务按 {task_scale:g} 跑",
            impact="窗口自选风格时档位不参与：合并门槛照任务的比例",
            action="要按这一档并，用 --style 点名这套风格或给 --split-length-scale 重跑",
        )
