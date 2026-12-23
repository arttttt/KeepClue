"""Structured retrieval criteria — what to keep, independent of the backend.

A value object (specification): it carries the filters, and each store translates it
to its own query (e.g. a SQL WHERE). Only active memories are ever returned.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from keepclue.application.scope_contract import validate_scope_project
from keepclue.domain.memory_type import MemoryType


@dataclass(frozen=True)
class SearchCriteria:
    scope: str = "project"                  # 'project' (this + global) | 'global' | 'all'
    project: str | None = None
    type: MemoryType | None = None
    tags: tuple[str, ...] = ()              # memory must carry ALL of these
    related_files: tuple[str, ...] = ()     # memory must reference ANY of these
    created_after: str | None = None        # ISO-8601 lower bound; keep created_at >= this

    def __post_init__(self) -> None:
        # Parse created_after to a datetime and normalize it to UTC up front: a malformed
        # value would otherwise filter silently and wrongly, and a non-UTC offset would
        # mis-order under the string comparison the SQL store uses. Stored created_at is
        # always UTC ISO (domain.now()), so a UTC-normalized bound compares correctly.
        if self.created_after is not None:
            try:
                parsed = datetime.fromisoformat(self.created_after.replace("Z", "+00:00"))
            except ValueError:
                raise ValueError(
                    "created_after must be an ISO-8601 date or datetime (e.g. "
                    f"'2026-06-01' or '2026-06-01T00:00:00+00:00'); got {self.created_after!r}"
                )
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)  # naive input is taken as UTC
            object.__setattr__(self, "created_after", parsed.astimezone(timezone.utc).isoformat())
        # The scope↔project contract, shared with browse (one source of truth).
        validate_scope_project(self.scope, self.project)
