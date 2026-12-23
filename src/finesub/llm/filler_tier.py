"""The task's filler tier: which whole-line fillers and backchannels a correction task drops, and where it came from.

Three tiers (owner 2026-12-18): `保留` keeps every backchannel and drops only lines of pure filler (the behaviour
before tiers), `标准` (the default) drops the backchannels that carry nothing, `精简` drops whole-line
backchannels and interjections outright. The rules each tier renders are in
`prompt_templates/filler_tiers_v1.toml`; the drop criteria pass 1 and the single pass read, and pass 2's
discard rule, take them (`filler_texts`). Fillers inside a line are handled the same at every tier.

The tier resolves once, alongside the length ratio (`length_tier`), after the task's style is settled and before
pass 1 runs, from: an explicit `--filler-tier`, the style's `[语气词]` in its 档案 section, `config.toml`'s
`[llm] filler_tier`, `标准`. It is recorded with the task's choice of passes (`correction_mode.PassChoice`), and
a resumed task keeps the recorded one. Which style's tier counts is the length tier's rule
(`style_tiers.first_style_tier`); a fast window that picks its style itself does not move it.

Not every prompt set follows it: efficiency's `basicA` renders `保留` (`CorrectionVariant.follows_filler_tier`),
and a correct-only task (a Chinese source) keeps its own fixed rules (`mode_texts_v1.toml` `[correct_only]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Dict, Mapping, Sequence

from finesub import settings
from finesub.reporting import current_reporter

from .prompt_tables import FILLER_TIERS_FILE, filler_tier_table, task_mode_texts
from .style_tiers import FILLER, first_style_tier

#: The tiers, in the order the preset lists them (`presets/style.toml`'s `[语气词]` values; a test pins the two).
TIERS = FILLER.names
KEEP, STANDARD, LEAN = TIERS
DEFAULT = STANDARD

#: Where a task's tier came from.
EXPLICIT, STYLE, CONFIG, DEFAULT_SOURCE, RECORD = "explicit", "style", "config", "default", "record"
#: Said beside a dry run's tier when a model still has to pick the style.
STYLE_UNDECIDED = "风格未定，档位未计入"

#: The prompt slots a tier fills (`filler_tiers_v1.toml`, and `[correct_only]` in `mode_texts_v1.toml`).
SLOTS = ("drop_filler_item", "keep_backchannels", "keep_tail", "pass2_backchannels")


@dataclass(frozen=True)
class TaskFillerTier:
    """A task's filler tier, its source (`EXPLICIT` / `STYLE` / `CONFIG` / `DEFAULT_SOURCE` / `RECORD`), and for
    a style's tier the style it came from. ``note``: what the tier does not account for yet."""

    value: str
    source: str
    style: str = ""
    note: str = ""

    def to_metadata(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"value": self.value, "source": self.source}
        out.update({key: value for key, value in (("style", self.style), ("note", self.note)) if value})
        return out


def checked(value: str, *, origin: str) -> str:
    """``value`` when it names a tier, else `ValueError` saying where it came from."""

    if value not in TIERS:
        raise ValueError(f"filler tier must be one of {' / '.join(TIERS)} (got {value!r}){origin}")
    return value


def resolve_task_filler_tier(explicit: str | None, *, tier: str = "", style: str = "", note: str = "",
                             config_path: str | Path | None = None) -> TaskFillerTier:
    """The tier a task runs at when it has none recorded: ``explicit`` (`--filler-tier`), else the style's
    ``tier`` (named by ``style``), else `config.toml`, else `标准`."""

    if explicit is not None:
        return TaskFillerTier(checked(explicit, origin=" (--filler-tier)"), EXPLICIT, note=note)
    if tier:
        return TaskFillerTier(tier, STYLE, style=style, note=note)
    loaded = settings.read(config_path)
    configured = settings.FILLER_TIER.configured(config=loaded)
    if configured is not None:
        where = f" in {loaded.path}" if loaded.path else ""
        return TaskFillerTier(checked(configured, origin=f" ([llm] filler_tier{where})"), CONFIG, note=note)
    return TaskFillerTier(DEFAULT, DEFAULT_SOURCE, note=note)


def task_filler_tier(explicit: str | None, recorded: str | None, *, knowledge_root: str | Path | None,
                     names: Sequence[str] | None, rev: int | None) -> TaskFillerTier:
    """The tier a task runs at. ``recorded``: the tier the task recorded with its choice of passes, which a
    resumed task keeps over everything else -- an explicit one that differs is warned about. ``names``: the
    task-level style selection as injected (at ``rev``); ``None`` while a model still has to pick it, when the
    style's tier is not counted."""

    if recorded is not None:
        if explicit is not None and explicit != recorded:
            current_reporter().warning(
                "filler-tier-recorded",
                f"--filler-tier {explicit} 与这个任务记下的档位「{recorded}」不同，续跑沿用记下的",
                impact="语气词照任务开始时的档位取舍",
                action="要换档位就删掉这个任务的 LLM 产物重跑",
            )
        return TaskFillerTier(recorded, RECORD)
    if explicit is not None:
        return resolve_task_filler_tier(explicit)
    if names is None:
        return resolve_task_filler_tier(None, note=STYLE_UNDECIDED)
    tier, style = first_style_tier(FILLER, knowledge_root, names, rev=rev) if names and knowledge_root is not None \
        else ("", "")
    return resolve_task_filler_tier(None, tier=tier, style=style)


def filler_texts(tier: str | None, *, correct_only: bool, cues: Mapping[str, str]) -> Dict[str, str]:
    """The prompt slots (`SLOTS`) for ``tier``, their cue words (``cues``: the task mode's
    `shape_backchannels` and the like) filled in. A correct-only task fills them from its mode's fixed text
    (``tier`` unused); ``tier`` None renders `保留`, the rules of a prompt set that does not follow the tier."""

    source: Mapping[str, str] = task_mode_texts(True) if correct_only else filler_tier_table()[tier or KEEP]
    missing = [slot for slot in SLOTS if slot not in source]
    if missing:
        where = "mode_texts_v1.toml [correct_only]" if correct_only else f"{FILLER_TIERS_FILE} [{tier or KEEP}]"
        raise ValueError(f"{where} lacks {', '.join(missing)}")
    return {slot: Template(str(source[slot])).safe_substitute(cues) for slot in SLOTS}
