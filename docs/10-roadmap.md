# 10 — Implementation status

| Area | Status | Reference |
|---|---|---|
| Typed memories, projects, explicit version history | Shipped | [Data model](04-data-model.md) |
| SQLite, sqlite-vec, FTS5 and weighted rank fusion | Shipped | [Architecture](03-architecture.md) |
| Shared service, deferred embedding and idle shutdown | Shipped | [Lifecycle](07-lifecycle-and-ram.md) |
| Search, browse, get and experimental recall | Shipped | [MCP API](05-mcp-api.md) |
| Optional reranking and local generation | Shipped | [Models](06-models.md) |
| Client setup and CLI | Shipped | [Usage](13-usage.md) |
| Background consolidation | Rejected | [Decision and rationale](08-consolidation.md) |

## Historical plans

The [skeleton](roadmap/phase-0-skeleton.md), [memory layer](roadmap/phase-1-memory-layer.md),
[storage migration](roadmap/sqlite-migration.md), [service](roadmap/phase-2-lifecycle.md),
[consolidation proposal](roadmap/phase-3-consolidation.md), [optional upgrades](roadmap/phase-4-polish.md)
and [later ideas](roadmap/post-mvp.md) preserve the original planning notes. Some proposals
were dropped or changed before implementation. Use the references above for current behavior.
