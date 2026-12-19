# 04 — Data Model

## Memory types

The type defines *what* artifact is stored and *how* it should later be searched/used.
Type is a **parameter** of a single write tool — not a separate tool per type (see [05-mcp-api.md](05-mcp-api.md)).

| Type | What it captures |
|---|---|
| `decision` | Architecture/approach choice, alternatives considered, rationale |
| `progress` | Where we left off, what's done, what's next |
| `research` | Findings, evaluations, references |
| `rule` | Behavioral rules for the agent (per‑project or global) |
| `learning` | A lesson learned, gotchas, the non‑obvious |
| `working-notes` | Scratch pad, temporary context (default if `type` omitted) |

Five earlier types were **retired** and remapped on load by a one‑time migration:
`debug`→`learning`, `design`/`feature`→`decision`, `code-snippet`/`discussion`→`working-notes`. The set is kept
deliberately small so the type is an obvious, low‑friction choice (a `rule` is also capped far tighter — see below).

## Scopes

| Operation | Scope | Eligible records |
|---|---|---|
| Search or browse | `project` (default) | The named project plus global records, sharing one result limit |
| Search or browse | `global` | Global records only |
| Search or browse | `all` | Every project and global records |
| Write or get by key | `project` or `global` | Exactly one scope |
| Get by ID | Omit scope and project | The exact record, including a historical version |

Project scope requires a registered slug. Other scopes reject a project argument.
A session ID records the source of a write. It does not select a search scope.

## Record

Logical schema of one memory. The example groups metadata under `payload` for readability. SQLite stores these fields as columns.

```jsonc
{
  "id": "5f3e9c…",                     // 160-bit random hex (40 chars) — longer than a uuid4
  "vector": [/* float32[dim] — embedding of content */],
  "payload": {
    "content": "Markdown text of the memory (problem / solution / reasoning)",
    "type": "decision",                 // one of the types above; default "working-notes"
    "scope": "project",                // project | global   (session scope deferred, not v1)
    "project": "checkout-api",          // kebab-case; __global__ for global rows
    "session_id": "5f3e9c…",             // which run created this (session tracking)
    "related_files": ["src/auth/jwt.ts"],
    "tags": ["authentication", "jwt"],   // optional keyword list; a property (not a type), searchable
    "hash": "sha256(normalized_content)",// for exact dedup
    "status": "active",                // active | superseded
    "supersedes": null,                // id of the previous version (record evolution)
    "topic_key": "auth/jwt-model",      // stable key for upserting an "evolving" record
    "created_at": "2026-06-13T18:42:00Z",
    "updated_at": "2026-06-13T18:42:00Z"
  }
}
```

### Recommended `content` shape
```markdown
## <short title>
**Problem:** what was wrong / why
**Solution:** what changed and why this way
**Files:** key files + what changed in each
**Testing:** how it was verified
```

## Memory size & atomicity

Keep one idea per memory. The limit is 128 tokens for a rule and 512 for other
types, further bounded by the [embedding window](06-models.md). Overlong content is
rejected with the measured size and limit. Tighten the wording or split independent ideas.

## Dedup & evolution on write (no LLM)

1. **Exact duplicate** → the `hash` of normalized content matches an **active** record **in the same project/scope**:
   don't spawn a new record, return its id with `status: "duplicate"`. Identical text carries no new information.
   The same content in another project is a distinct memory (kept), and re‑storing previously superseded content
   writes a fresh, retrievable record (the superseded one no longer matches the active‑only lookup).
2. **`topic_key` upsert (explicit evolution)** → if `topic_key` matches an existing record, the new one
   supersedes it (old → `status: superseded`, kept). This is the writer's explicit signal — **not** dedup.
3. An explicit new key for identical active text raises a conflict. Similar but distinct
   texts coexist unless the writer uses the same key to replace an earlier version.

## Evolution & staleness

A topic key identifies one evolving record in a project or global scope. Search and
browse show active versions. Use `get` by key for history, then by ID for an older text.
Two different keys can retain conflicting statements. When completing a task, update
its original key as well as any summary that describes the outcome. Use `created_at`
and check the underlying source when freshness matters.

## Projects (the registry)

A **project is a first‑class registered entity**, not just a slug carried on each memory — so a typo'd slug
can't silently spawn an invisible phantom project.

- **Table `projects`:** `slug` (PK, = the id reused on every memory; a rename is a cheap `UPDATE`), `description`
  (nullable), `created_at`. A separate aggregate from the memory store (its own repository), sharing one SQLite
  connection so the cascade below is atomic.
- **Foreign key + `ON DELETE CASCADE`** (the integrity mechanism): `memories.project → projects(slug)`. So a
  memory can only be written for a **registered** project (the gate becomes a DB invariant), and `delete_project`
  is a single `DELETE FROM projects` that the DB cascades projects → memories in one transaction.
  `PRAGMA foreign_keys=ON` on every connection.
- **The gate (application layer):** a `scope="project"` `remember`/`search`/`browse` for an **unknown** project
  raises an error carrying near‑match candidates (difflib over the registered slugs) — recover from a typo or
  `create_project`. `global`/`all` are exempt (global is a scope, not a project). A registered‑but‑empty project
  can still return global matches.
- **Reserved global sentinel:** a `__global__` row is seeded into `projects` (so global memories satisfy the FK),
  but it is exempt from the gate and hidden from `list_projects` — global stays "not a project" behaviorally.
- **Surface:** `create_project` (the only way to add one; re‑create errors), `update_project` (set/change the
  description — the seam for semantic tier‑2 near‑match later), `list_projects`, `delete_project`. See
  [05-mcp-api.md](05-mcp-api.md).

## Deletion

Hard delete only — no soft‑delete/inactivation. `delete` and `delete_project` are available to **both the
agent and the CLI**; `purge` (wipe everything) is **CLI‑only**, behind a confirmation prompt:
- `delete(ids)` removes specific memories. With `cascade=true` it also removes their older versions.
- `delete_project(name)` — remove a project and **all its memories** in one FK cascade. This is
  the unit of bulk deletion; there is no per‑project `clear`.
- `purge()` — remove everything: memories and the project registry (the `__global__` sentinel is re‑seeded).
  **CLI‑only**, behind a y/n confirmation (too destructive for the agent surface).

`delete(ids)` keeps any surviving **supersede chain** consistent: deleting the active head of a `topic_key`
promotes the newest surviving version to active, and deleting an interior version splices the `supersedes`
pointer around it — so a delete never strands a topic with history but no live record, nor leaves a dangling
pointer. (The supersede chain is encoded solely by the `supersedes` column; there is no separate links table.)

Superseding is separate: it keeps history via `status: superseded`; deletion physically removes records.

## Storage

- Embedded: **SQLite** (`sqlite-vec` for dense vectors + FTS5 for lexical, fused by RRF; relational core for metadata/transactions). One backend only — no mixing stores.
- **One set of tables for all projects** (cross‑project search is cheap); `project`/`scope` are columns.
- Data directory: `~/.keepclue/data/` — SQLite can keep committed writes in a WAL. Use a consistent snapshot for backups and experiments.
- Engine choice and rationale — in [09-tech-stack.md](09-tech-stack.md) and [adr/0001-storage-engine.md](adr/0001-storage-engine.md).
