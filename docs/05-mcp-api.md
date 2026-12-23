# 05 — MCP API (tool surface)

**Design rule: a small, obvious agent‑facing API driven by real tasks** — behavior via parameters
(not a tool per memory type, not a tool per operation). Minimal ≠ exactly two: we add a tool when a
real task needs it. An agent should learn the surface in seconds.

## Agent‑facing MCP tools

> **Terminology — two senses of "recall".** (1) **Retrieval** = finding relevant memories by meaning; this is what
> `search` does and what the **embedder** powers (measured as recall@k). (2) **`recall(query, project)` answer** =
> a synthesized answer to a question; it *retrieves* the relevant memories (the embedder) and then *synthesizes* an
> answer over them (the **generator**). So recall builds on retrieval and adds generation: `search` returns the
> hits, `recall` returns a written answer. Below, `recall` always means sense (2).

### `recall(query, project, force?) -> {project, summary, sources}` — opt‑in LLM synthesis
Call with `force=True` to acknowledge that the experimental answer may be wrong.
The service retrieves relevant memories and asks a local generator to synthesize an
answer. `sources` lists the retrieved evidence by ID and type. Use `get` to inspect
the records. Set `KEEPCLUE_GENERATOR=off` to disable synthesis.

### `remember(content, type?, project?, scope?, related_files?, tags?, topic_key?) -> {id, status, replaced?}`
The single write tool. No LLM on this path. (`importance` is **post‑MVP** — not a parameter yet.)
```python
remember("Using JWT with refresh rotation; httpOnly cookies; ...",
         type="decision", project="checkout-api", related_files=["src/auth/jwt.ts"])

remember("Always confirm destructive DB ops", type="rule", scope="global")   # a rule
remember("quick note about the retry loop", project="checkout-api")          # type defaults to working-notes
remember("Auth model v2: ...", type="decision", project="checkout-api",
         topic_key="auth/model")                                             # evolves the same record
```
- `content` is capped per type: 512 tokens, 128 for a `rule`; over the cap it is rejected with a message, never
  truncated. The `content` field's description states the cap, so an agent sees it before it writes.
- `type` default `working-notes`; `scope` default `project`. A project‑scoped write **requires** a `project` (or use `scope="global"`), and passing a `project` with `scope="global"` is rejected — the same scope↔project contract the read tools enforce.
- Behavior: reject blank content → normalize → **exact‑dup** check (hash, only against **active** records in the **same project/scope**) → **`topic_key` upsert** if matched (supersede) → **insert +
  lexical index → enqueue embed** (the vector is computed off the hot path — see
  [03-architecture.md](03-architecture.md#deferred-embedding-async-vector-computation)). Near‑similar memories are
  **not** suppressed here (see [04-data-model.md](04-data-model.md)).
- Returns `{id, status}`: `status` is `"created"` (new record), `"duplicate"` (identical content already **active in the same project/scope** — nothing written, the existing id is returned), or `"superseded"` (a `topic_key` upsert replaced a prior record; the prior is marked superseded, recorded in the `supersedes` column).
- A supersede also returns `replaced: {id, chars}` — the record it replaced and its length in characters. That
  record leaves search and browse, so a writer that sent only a delta, or reused someone else's key, drops content
  without noticing; a `chars` much larger than what it wrote is the sign to read the old version with `get(id)` and
  write the merged text. No memory text is returned, so the addition is fixed-size; the key is absent, not null, for
  `"created"` and `"duplicate"`.
- **Rules** are just `remember(type="rule")` and surface via `search` (`type=rule`) — no separate rule tools. The
  agent stores a rule only on an explicit user request.

### `search(query, scope?, project?, type?, tags?, related_files?, created_after?, limit?) -> list[MemoryHit]`
The single retrieval tool. `scope` decides project vs. global vs. **cross‑project**; the optional filters narrow it.
```python
search("how do we handle auth errors", project="checkout-api")  # project + global (default scope)
search("connection pool limits", scope="all")                   # cross‑project
search("redis", scope="all", type="decision", limit=5)          # cross‑project, typed
search("article-x", scope="all", tags=["article-x"])            # ALL given tags must be present
search("jwt", scope="all", related_files=["src/auth/jwt.ts"])   # references ANY of these files
search("changes", scope="all", created_after="2026-06-01")      # created at/after an ISO‑8601 instant
```
- `scope`: `project` (default = the named project + global; **requires** `project`) | `global` | `all` (every project). Passing `project` with `global`/`all` is rejected. (`session` is post‑MVP.)
- Filters (all optional): `type` (one type), `tags` (memory must carry **all** of them), `related_files`
  (references **any** of them), `created_after` (created at/after an ISO‑8601 date or datetime).
- Project scope is a **hard filter** (the named project + `global`); other projects are excluded from the default scope. Cross‑project search is the explicit `scope="all"` (see [04-data-model.md](04-data-model.md)).
- The default limit is 10 hits. Accepted values range from 1 to 20.
- Hits come in **rank order** (the list order is the ranking); there is **no relevance score** — the underlying
  RRF value is opaque and easily misread as a confidence, so it stays internal. Read the hit content to judge it.
- Hits carry `topic_key` (dereference a hit with `get`, or evolve it with `remember(topic_key=…)`) but **no
  `status`** — `search` returns active heads only, so a status field would be a constant.
- `MemoryHit = {id, type, scope, project, content, related_files, created_at, topic_key}`.

### `browse(scope?, project?, type?, tags?, related_files?, created_after?, limit?) -> list[BrowseHit]`
The query‑less companion to `search`: retrieve a **category**, newest first, with no relevance ranking. Use it
when a semantic query would only bias the order ("all `type=decision` in this project", "everything tagged
`feedback`"). Same filters and scoping rules as `search` (a `project` is required for `scope="project"`).
```python
browse(project="checkout-api")                       # newest memories in the project + global
browse(project="checkout-api", type="decision")      # recent decisions, newest first
browse(scope="all", tags=["feedback"])               # a category across every project
```
- No `query`, no ranking: hits are ordered by recency, so there is **no `score`**. Browse lists **active** memories
  only; to reach a superseded version, dereference it with `get` (by `id`, or a `topic_key`'s chain).
- `BrowseHit` adds `status` to the fields in `MemoryHit`. The default limit is 10
  and the maximum is 100. Project and global records share that limit.

### `get(id? | topic_key?, project?, scope?, chain_limit?, chain_after?) -> GetMemory`
Dereference **one** memory exactly — by global `id` or by `topic_key` — and get its **supersede chain** (version
history). Deterministic (an indexed point lookup, no LLM, no ranking): the counterpart to semantic `search` and
filtered `browse`. A `[[wikilink]]` **is** a `topic_key`, so this is how you follow one.
```python
get(id="9af3…")                                          # the exact record (any status), by global id
get(topic_key="auth/jwt-model", project="checkout-api")  # the chain's ACTIVE head + its history
get(topic_key="rule/x", scope="global")                  # a global topic_key
get(topic_key="auth/jwt-model", project="checkout-api", chain_limit=5, chain_after="…")  # page older versions
```
- **`id` and `topic_key` are mutually exclusive** — pass exactly one (both, or neither, is a loud error). `id` is the
  stronger key: a globally‑unique, immutable handle resolving the exact record of **any** status (so it reaches a
  **superseded** version `search`/`browse` won't surface); with `id`, `scope`/`project` must not be set. `topic_key` resolves the
  chain's **active head** within a `project` (or `scope="global"`) — the same scope↔project contract as the read tools.
- A **miss is a loud error** (with near‑match suggestions for a `topic_key`), not a silent empty — you are
  dereferencing a handle you believe exists (e.g. a stale `[[wikilink]]`).
- **Chain.** `chain` is the version lineage walked along the `supersedes` pointers, **newest → oldest**, as **light**
  entries `{id, status, created_at}` (no content — fetch a specific old version with another `get(id=…)`). Capped at
  `chain_limit` (default 10) and paged with `chain_after` (the id of the last entry you saw → the next‑older window);
  `chain_total` is the full depth, so you know whether to page.
- `GetMemory = {id, type, scope, project, content, related_files, created_at, topic_key, status, supersedes, chain, chain_total}`.

### Projects — `create_project` / `update_project` / `list_projects` / `delete_project`
A project is a **registered entity**, not just a slug on a memory: you must create it before writing to it, so a
typo can't silently spawn an invisible phantom project. `remember`/`search`/`browse` on an unknown `project` raise
an error carrying **near‑match suggestions**, so you can fix the slug or create it.
```python
create_project("checkout-api", description="payments + checkout")  # the only way to add a project
update_project("checkout-api", "new description")                  # set/change the description
list_projects()                                                    # the registered projects (global is not one)
delete_project("checkout-api")                                     # delete it AND all its memories (cascade)
```
- `create_project(name, description?) -> {slug, description, created_at}`. Re‑creating an existing slug **errors** (use `update_project` to change it).
- `update_project(name, description) -> {...}`. The only way to set/change a description; errors (with near‑match) on an unknown slug.
- `list_projects() -> [{slug, description, created_at}]`, newest first; the reserved global scope is excluded.
- `delete_project(name) -> {slug, description, created_at}` (the project removed). Deletes the project and, via the store's `ON DELETE CASCADE`, **all its memories — atomically**. Errors (with near‑match) on an unknown slug.

### Deletion — `delete` / `delete_project`
Hard delete only (no soft‑delete). Available to **both the agent and the CLI**. Wiping everything (`purge`) is **CLI‑only** (too destructive for the agent surface, and gated by a confirmation prompt) — see the operational section.
```python
delete(ids=["..."])                # remove specific memories
delete(ids=["..."], cascade=True)  # also remove every OLDER version they supersede (the whole lineage)
delete_project("x")         # remove a project and ALL its memories (one atomic cascade)
```
A whole project is the unit of bulk deletion (`delete_project`); there is no per‑project `clear`. Superseding (evolution) is separate and keeps history; deletion physically removes records. `delete(ids, cascade=True)` expands each id to itself plus every older member it transitively supersedes (down to the chain root) and removes them in one transaction — the way to drop a whole supersede lineage in one call — superseded versions are hidden from `search`/`browse` (surface them with `get` — by `id`, or a `topic_key`'s chain), so cascade is the convenient way to remove the lineage by its head.

## Server instructions and tool hints

Clients that load tools on demand (Claude Code, Codex) show the model little more than tool names and the
**server instructions** up front, and OpenCode puts the instructions into its system prompt. So KeepClue sends
instructions that say *when* to `search` and when to `remember`; how each tool works stays in its own description
(`src/keepclue/adapters/mcp/instructions.py`). The per‑agent proxy answers `initialize` itself, so the proxy sends
them; the service sends the same text to clients that connect to it directly. They are static text about KeepClue —
no memory is injected.

Every tool declares its side effects as MCP annotations, which clients use to decide whether to ask the user
before a call (Codex skips the prompt for read‑only tools and for non‑destructive, closed‑world writes):

| Annotation | Tools |
|---|---|
| read‑only | `search`, `browse`, `get`, `recall`, `list_projects` |
| writes, non‑destructive | `remember`, `create_project`, `update_project` |
| destructive | `delete`, `delete_project` |

All tools are closed‑world: they work on the local store and send no memory content anywhere (the only
network access is the first download of the local models). `update_project` overwrites the previous description
without keeping it, but is declared non‑destructive: it is one line that is easy to set again, and no memory is
touched. `search` also carries
`_meta["anthropic/alwaysLoad"]`, so Claude Code loads it at session start instead of deferring it.

## Response format

Every tool publishes an `outputSchema` and answers with **structured content only** (`structuredContent`, with an
empty `content` list). A list tool (`search`, `browse`, `list_projects`) answers `{"result": [...]}`; the others
answer the object itself. The MCP SDK would also render each structured answer as text blocks, one per list item,
for clients from before structured output; KeepClue drops that copy. A client that shows both, such as Kimi Code,
put every result in front of the model twice, and elsewhere the copy was about half of the bytes on the wire.
Claude Code and Codex read the structured content; OpenCode and Kimi Code read it when no text is sent. A failed
call is still a text result with `isError: true`.

## Operational CLI commands

| Command | Purpose |
|---|---|
| `keepclue version` | Read the installed distribution version |
| `keepclue update [--clean]` | Install the latest release and optionally remove unused managed builds |
| `keepclue stats` | Count memories by type and report pending vectors |
| `keepclue reindex --dry-run` | Preview a rebuild of embeddings |
| `keepclue reindex` | Rebuild vectors and stop the shared service so connectors can restart it |
| `keepclue setup --dry-run` | Preview client configuration |
| `keepclue purge` | Delete all memories and projects after confirmation (`--yes` skips the prompt) |

See [CLI usage](13-usage.md) for examples. The CLI calls the write operation `store`
and spells project commands with hyphens, for example `create-project`.
