"""MCP controller: exposes the use cases as MCP tools for AI agents.

`mcp` and `pydantic.Field` are imported lazily so the core and offline tests
don't require them. The `Literal` aliases are surfaced to MCP clients as
JSON-schema enums (so agents pick valid values) and are kept in sync with the
domain enums by a test.

Every tool declares the type it returns, so the SDK publishes an outputSchema for it
and answers with that structure; the tool boundary sends it as structured content only.
"""
from dataclasses import dataclass
from typing import Annotated, Literal, Optional

from typing_extensions import NotRequired, TypedDict  # pydantic needs these before 3.12

from keepclue.adapters.mcp.instructions import SERVER_INSTRUCTIONS, SERVER_NAME
from keepclue.application.results.browse_result import BrowseResult
from keepclue.application.results.deletion_result import DeletionResult
from keepclue.application.results.get_result import GetResult
from keepclue.application.results.remember_result import ReplacedMemory
from keepclue.application.results.search_result import SearchResult
from keepclue.domain.constants import SEARCH_LIMIT_MAX
from keepclue.domain.memory_type import MemoryType
from keepclue.domain.project import Project
from keepclue.infrastructure.composition import build_container
from keepclue.infrastructure.container import Container
from keepclue.infrastructure.package_version import installed_version

MemoryTypeName = Literal[
    "decision",
    "progress",
    "research",
    "rule",
    "learning",
    "working-notes",
]
StoreScope = Literal["project", "global"]
SearchScope = Literal["project", "global", "all"]

# The size cap, stated where the agent writes, so it learns the cap before a rejection
# instead of from one. Built from the per-type caps so the text cannot drift from them.
_CAP = max(member.max_tokens for member in MemoryType)
_RULE_CAP = MemoryType.RULE.max_tokens
_CONTENT_DESCRIPTION = (
    "The memory text: one focused idea, put concisely, in theses where it helps. "
    f"At most {_CAP} tokens, {_RULE_CAP} for a rule; longer content is rejected, never cut. "
    "Separate ideas go in separate memories. Markdown is fine."
)


class RememberAnswer(TypedDict):
    """What remember returns. `replaced` is there only for a supersede: a key that is
    absent rather than null costs the caller nothing on every other write."""

    id: str
    status: str
    replaced: NotRequired[ReplacedMemory]


@dataclass(frozen=True)
class RecallSource:
    id: str
    type: str


@dataclass(frozen=True)
class RecallAnswer:
    """What recall returns: the written answer and the memories it drew on, by id and
    type only, so the answer stays light on the caller's context."""

    project: str
    summary: str
    sources: list[RecallSource]


def build_mcp(container: Optional[Container] = None):
    from pydantic import Field  # lazy to keep imports light

    from keepclue.adapters.mcp.tool_annotations import (  # lazy: loads the MCP SDK
        DELETES,
        LOAD_UP_FRONT,
        READ_ONLY,
        WRITES,
    )
    from keepclue.adapters.mcp.tool_boundary import KeepClueMCPServer  # lazy: loads the MCP SDK

    container = container or build_container()
    # The transport (and its host/port) is chosen when the server is run, not here.
    mcp = KeepClueMCPServer(
        SERVER_NAME, version=installed_version(), instructions=SERVER_INSTRUCTIONS
    )

    # NOTE: optional params are typed `str = None` (etc.), NOT `Optional[str]`, on purpose.
    # Optional[...] renders in the tool schema as anyOf[T, null], which some MCP clients
    # surface as an "unknown" type; a bare concrete type reads cleanly. Enforced by
    # tests/integration/test_mcp_server.py::test_optional_params_expose_concrete_types —
    # do not "fix" these to Optional.

    @mcp.tool(annotations=WRITES)
    def remember(
        content: Annotated[
            str,
            Field(description=_CONTENT_DESCRIPTION),
        ],
        type: Annotated[
            MemoryTypeName,
            Field(description="Kind of memory (shapes retrieval): decision, progress, research, rule, learning, working-notes."),
        ] = "working-notes",
        project: Annotated[
            str,
            Field(description="Project slug in kebab-case. Omit and set scope='global' for cross-project knowledge."),
        ] = None,
        scope: Annotated[
            StoreScope,
            Field(description="'project' = belongs to one project; 'global' = applies everywhere (rules, cross-project lessons)."),
        ] = "project",
        related_files: Annotated[
            list[str],
            Field(description="File paths this memory concerns."),
        ] = None,
        tags: Annotated[
            list[str],
            Field(description="Optional keywords for later filtering."),
        ] = None,
        topic_key: Annotated[
            str,
            Field(description="Stable key (e.g. 'auth/jwt-model') to evolve one memory over time instead of creating duplicates."),
        ] = None,
    ) -> RememberAnswer:
        """Save a memory to the local store so it can be recalled later.

        A memory holds one focused idea; `content` says how long it may be. No LLM
        runs on write. Reusing a `topic_key` replaces the prior memory of that
        key: it leaves search and browse (get still reaches it). Returns {id, status},
        where status is "created", "duplicate" (identical content already stored), or
        "superseded" (a topic_key upsert); a supersede also returns `replaced` {id,
        chars}, the record it replaced. If `replaced.chars` is much larger than what you
        wrote, you may have dropped content: read it with get(id=...) and write the
        merged text.
        """
        result = container.remember.execute(
            content=content,
            type=type,
            project=project,
            scope=scope,
            related_files=related_files,
            tags=tags,
            topic_key=topic_key,
        )
        answer: RememberAnswer = {"id": result.id, "status": result.status}
        if result.replaced is not None:
            answer["replaced"] = result.replaced
        return answer

    @mcp.tool(annotations=READ_ONLY, meta=LOAD_UP_FRONT)
    def search(
        query: Annotated[
            str,
            Field(description="Natural-language description of what you're looking for."),
        ],
        scope: Annotated[
            SearchScope,
            Field(description="'project' (default) = the given project + global, and REQUIRES the project param; 'global' = only global; 'all' = every project (cross-project)."),
        ] = "project",
        project: Annotated[
            str,
            Field(description="Project slug to scope to. Required when scope='project' (the default), and must be omitted for scope='global'/'all'."),
        ] = None,
        type: Annotated[
            MemoryTypeName,
            Field(description="Restrict results to a single memory type."),
        ] = None,
        tags: Annotated[
            list[str],
            Field(description="Keep only memories carrying ALL of these tags."),
        ] = None,
        related_files: Annotated[
            list[str],
            Field(description="Keep only memories referencing ANY of these file paths."),
        ] = None,
        created_after: Annotated[
            str,
            Field(description="Keep only memories created at or after this ISO-8601 instant (e.g. '2026-06-01' or '2026-06-01T00:00:00+00:00')."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=SEARCH_LIMIT_MAX, description="Maximum number of hits to return."),
        ] = 10,
    ) -> list[SearchResult]:
        """Find memories by meaning, ranked by relevance.

        Returns a list of hits, each {id, type, scope, project, content, related_files,
        created_at, topic_key}, in rank order — there is no relevance score (read the hit
        content to judge relevance). `topic_key` lets you dereference a hit with `get` or
        evolve it with `remember(topic_key=...)`. Use scope='all' for cross-project search.
        Optional filters (type, tags, related_files, created_after) narrow the results.
        """
        return container.search.execute(
            query=query,
            scope=scope,
            project=project,
            type=type,
            tags=tags,
            related_files=related_files,
            created_after=created_after,
            limit=limit,
        )

    @mcp.tool(annotations=READ_ONLY)
    def browse(
        scope: Annotated[
            SearchScope,
            Field(description="'project' (default) = the given project + global, and REQUIRES the project param; 'global' = only global; 'all' = every project (cross-project)."),
        ] = "project",
        project: Annotated[
            str,
            Field(description="Project slug to scope to. Required when scope='project' (the default), and must be omitted for scope='global'/'all'."),
        ] = None,
        type: Annotated[
            MemoryTypeName,
            Field(description="Restrict results to a single memory type."),
        ] = None,
        tags: Annotated[
            list[str],
            Field(description="Keep only memories carrying ALL of these tags."),
        ] = None,
        related_files: Annotated[
            list[str],
            Field(description="Keep only memories referencing ANY of these file paths."),
        ] = None,
        created_after: Annotated[
            str,
            Field(description="Keep only memories created at or after this ISO-8601 instant (e.g. '2026-06-01' or '2026-06-01T00:00:00+00:00')."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=100, description="Maximum number of memories to return."),
        ] = 10,
    ) -> list[BrowseResult]:
        """List memories by filter, newest first — browse without a query.

        Use this for category retrieval ("all type=decision in this project") where
        a semantic query would only bias the order. No relevance ranking, so hits
        carry no score; they are ordered by recency. Each hit is {id, type, scope,
        project, content, related_files, created_at, topic_key, status}. Use `search` to
        find by meaning, or `get` to dereference one id/topic_key.
        """
        return container.browse.execute(
            scope=scope,
            project=project,
            type=type,
            tags=tags,
            related_files=related_files,
            created_after=created_after,
            limit=limit,
        )

    @mcp.tool(annotations=READ_ONLY)
    def get(
        id: Annotated[
            str,
            Field(description="Exact memory id (global, unique). Mutually exclusive with topic_key; id is the stronger key — with id, scope/project must not be set."),
        ] = None,
        topic_key: Annotated[
            str,
            Field(description="Resolve a memory by its stable topic_key — the active head plus its version chain. Needs project (or scope='global'). Mutually exclusive with id."),
        ] = None,
        project: Annotated[
            str,
            Field(description="Project the topic_key lives in. Required when scope='project' (the default); omit for scope='global'."),
        ] = None,
        scope: Annotated[
            StoreScope,
            Field(description="Where the topic_key lives: 'project' (default, needs project) or 'global'. Must not be set with id (id is global)."),
        ] = "project",
        chain_limit: Annotated[
            int,
            Field(ge=1, le=100, description="Max supersede-chain versions to return (newest first)."),
        ] = 10,
        chain_after: Annotated[
            str,
            Field(description="Chain cursor: the id of the last (oldest) chain entry you saw; returns the next-older window."),
        ] = None,
    ) -> GetResult:
        """Dereference ONE memory by exact id or topic_key — its full record plus its
        supersede chain (version history). Deterministic, no LLM, no ranking.

        Pass id OR topic_key, not both (id is the exact record of any status; topic_key
        resolves the chain's active head). A `[[wikilink]]` IS a topic_key, so
        get(topic_key="...") dereferences it. Returns {id, type, scope, project, content,
        related_files, created_at, topic_key, status, supersedes, chain, chain_total}: `chain`
        is the version lineage (newest first, light {id, status, created_at}, capped at
        chain_limit) and `chain_total` is the full length (page older versions with
        chain_after). A miss is a loud error (with near-match suggestions for a topic_key).
        Use `search` to find by meaning, `browse` to list a category.
        """
        return container.get.execute(
            id=id,
            topic_key=topic_key,
            project=project,
            scope=scope,
            chain_limit=chain_limit,
            chain_after=chain_after,
        )

    @mcp.tool(annotations=READ_ONLY)
    def recall(
        query: Annotated[
            str,
            Field(description="The question to answer from this project's memory."),
        ],
        project: Annotated[
            str,
            Field(description="Project slug to recall from."),
        ],
        force: Annotated[
            bool,
            Field(description="Acknowledge that recall is experimental — it uses an LLM to synthesize the answer and may be wrong. Must be true to run; otherwise the call is rejected. Prefer `search`/`browse` for verbatim memories."),
        ] = False,
    ) -> RecallAnswer:
        """Recall a project's memory as a synthesized, grounded answer.

        EXPERIMENTAL: a local LLM writes the answer, so it can be wrong — pass force=true
        to acknowledge this and run. Prefer `search`/`browse` for verbatim memories.

        Retrieves the memories most relevant to your query, then a local LLM writes an
        answer using ONLY those memories — never outside knowledge — and replies exactly
        "No relevant memories found." when none apply. Unlike `search` (a ranked list of
        hits), this returns a written answer. Returns {project, summary, sources}: `summary`
        is the answer and `sources` are the memories it drew on ({id, type}, not their
        content — so the answer stays light on the caller's context).
        """
        if not force:
            raise ValueError(
                "recall is an EXPERIMENTAL feature: it uses an LLM to synthesize the answer "
                "and may return an incorrect answer. If you want to proceed, call recall again "
                "with force=true. Prefer `search` or `browse` for verbatim memories."
            )
        bundle = container.recall.execute(project=project, query=query)
        return RecallAnswer(
            project=bundle.project,
            summary=bundle.summary,
            sources=[
                RecallSource(id=memory.id, type=section.type)
                for section in bundle.sections
                for memory in section.memories
            ],
        )

    @mcp.tool(annotations=DELETES)
    def delete(
        ids: Annotated[list[str], Field(description="Ids of the memories to delete.")],
        cascade: Annotated[
            bool,
            Field(description="Also delete every OLDER memory each id transitively supersedes, down to the chain root (the whole lineage). Default false deletes only the given ids."),
        ] = False,
    ) -> DeletionResult:
        """Permanently delete specific memories. Returns {deleted}.

        With cascade=true, each id is expanded to itself plus every older memory it
        transitively supersedes (down to the chain root) — use it to drop a whole supersede
        lineage at once. Superseded versions aren't returned by search/browse, so they can't
        be found and deleted by id; cascade is how you remove them.
        """
        return container.delete.delete(ids, cascade=cascade)

    # NOTE: purge (drop EVERYTHING) is deliberately NOT exposed as an MCP tool — it is too
    # destructive to put on the agent surface. It stays a CLI-only operation (guarded by an
    # interactive confirmation there). Agents delete narrowly via `delete` / `delete_project`.

    @mcp.tool(annotations=WRITES)
    def create_project(
        name: Annotated[
            str,
            Field(description="Project slug in kebab-case — the id, reused on every memory."),
        ],
        description: Annotated[
            str,
            Field(description="What this project is (optional)."),
        ] = None,
    ) -> Project:
        """Register a new project. Writing to or searching an unregistered project is
        rejected (with near-match suggestions), so create it first. Errors if the slug
        already exists. Returns {slug, description, created_at}.
        """
        return container.create_project.execute(name, description)

    @mcp.tool(annotations=DELETES)
    def delete_project(
        name: Annotated[
            str,
            Field(description="Project slug to delete, with ALL its memories."),
        ],
    ) -> Project:
        """Permanently delete a project and EVERYTHING in it — all its memories and
        their links, in one atomic cascade. Errors (with near-match suggestions) if the
        slug is unknown. Returns the deleted {slug, description, created_at}.
        """
        return container.delete_project.execute(name)

    @mcp.tool(annotations=WRITES)
    def update_project(
        name: Annotated[str, Field(description="Project slug to update.")],
        description: Annotated[
            str,
            Field(description="New description for the project (what it is)."),
        ],
    ) -> Project:
        """Set or change a project's description (the only way to edit it). Errors (with
        near-match suggestions) if the slug is unknown. Returns {slug, description, created_at}.
        """
        return container.update_project.execute(name, description)

    @mcp.tool(annotations=READ_ONLY)
    def list_projects() -> list[Project]:
        """List the registered projects (newest first). Returns a list of
        {slug, description, created_at}; the global scope is not a project and is excluded.
        """
        return container.list_projects.execute()

    return mcp
