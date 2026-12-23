"""The project gate: a scope='project' operation must name a REGISTERED project.

On a miss it raises UnknownProject carrying near-match candidates, so the caller
can pick the real slug (recovery from a typo) or create_project. It needs registry
I/O, so it lives in the application layer BESIDE the pure scope_contract (structural
scope<->project rules), which it does not touch. global/all are scope-authoritative
and exempt — global is not a project.

Near-match is two-tier by design: TIER-1 (the shared `near_match` helper over the existing
slugs, on the error path only); TIER-2 (semantic, over project descriptions) is deferred —
see the project-entity/near-match-tier2 note.
"""
from __future__ import annotations

from keepclue.application.near_match import did_you_mean, near_matches
from keepclue.application.ports.project_repository import ProjectRepository
from keepclue.domain.scope import Scope


def near_match_candidates(projects: ProjectRepository, slug: str) -> list[str]:
    """The registered slugs closest to `slug`, so a typo'd slug suggests the real one
    instead of failing silently. Used on the error path of the gate and of delete_project."""
    return near_matches(slug, [registered.slug for registered in projects.list_all()])


class UnknownProject(Exception):
    """A scope='project' operation named a project not in the registry."""

    def __init__(self, slug: str, candidates: list[str]) -> None:
        self.slug = slug
        self.candidates = candidates
        suffix = did_you_mean(candidates)
        super().__init__(
            f"unknown project {slug!r} — create it with create_project, or use an "
            f"existing slug.{suffix}"
        )


class ProjectGate:
    def __init__(self, projects: ProjectRepository) -> None:
        self._projects = projects

    def check(self, scope: Scope | str, project: str | None) -> None:
        scope_value = scope.value if isinstance(scope, Scope) else scope
        # Only project-scoped operations are gated; global/all are exempt. (The
        # scope<->project structural rules are enforced earlier by scope_contract.)
        if scope_value != Scope.PROJECT.value or project is None:
            return
        if self._projects.exists(project):
            return
        raise UnknownProject(project, near_match_candidates(self._projects, project))
