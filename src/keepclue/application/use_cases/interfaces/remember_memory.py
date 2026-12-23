"""Interface for the remember use case."""
from __future__ import annotations

from typing import Protocol

from keepclue.application.results.remember_result import RememberResult
from keepclue.domain.constants import DEFAULT_TYPE
from keepclue.domain.memory_type import MemoryType
from keepclue.domain.scope import Scope


class RememberMemoryUseCase(Protocol):
    def execute(
        self,
        *,
        content: str,
        type: MemoryType | str = DEFAULT_TYPE,
        scope: Scope | str = Scope.PROJECT,
        project: str | None = None,
        related_files: list[str] | None = None,
        tags: list[str] | None = None,
        topic_key: str | None = None,
    ) -> RememberResult: ...
