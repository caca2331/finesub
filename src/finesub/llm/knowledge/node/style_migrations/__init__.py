"""One-time migrations of the styles a user already has (`docs/knowledge.md`, 「style 类别」).

A rule that moves between a style's free text, the factory default and a tier leaves the styles written before it
behind. Each such move is one `StyleMigration`: which styles wait for it, one LLM call per style and what that call
may write. The pending list, the warning, the call, the write and the CLI (`knowledge migrate-style`) are shared
(`core`); a new migration is a module with its spec, a prompt template and a line in `MIGRATIONS`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import base_style, filler_tier
from .core import StyleMigration, warn_if_pending

if TYPE_CHECKING:
    from ..repo import KnowledgeRepo

#: In the order a style goes through them: the factory default's lines first, so a later one sees the result.
MIGRATIONS: tuple[StyleMigration, ...] = (base_style.MIGRATION, filler_tier.MIGRATION)


def record_all(repo: KnowledgeRepo) -> None:
    """On every open: each migration this store has not met records the styles that wait for it."""

    for migration in MIGRATIONS:
        migration.record(repo)


def warn_pending(repo: KnowledgeRepo, subject_id: str, key: str) -> None:
    for migration in MIGRATIONS:
        warn_if_pending(migration, repo, subject_id, key)


def waiting(repo: KnowledgeRepo, subject_id: str) -> list[StyleMigration]:
    """The migrations a style is on the list of and still has something for."""

    return [m for m in MIGRATIONS if m.waits(repo.store, subject_id)]
