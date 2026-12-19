# 02 — Requirements

Notation: **MUST** — required for v1, **SHOULD** — desirable, **MAY** — optional/later.

## Functional requirements

### Memory storage
- **FR‑1 (MUST).** Store typed "memories" (see [04-data-model.md](04-data-model.md)):
  `decision, progress, research, rule, learning, working-notes`.
- **FR‑2 (MUST).** Each memory holds: `content`, `type`, `project`, `related_files[]`, `tags[]`,
  `session_id`, `created_at`, `hash`. (`importance` is **post‑MVP** — not in the MVP model.)
- **FR‑3 (MUST).** Scopes: `project` (local) and `global`. Isolation is **soft** — projects organize memory,
  they are not a search wall. (A `session` scope is deferred — post‑v1, cheap to add later.)
- **FR‑3b (MUST).** Cross‑project search: retrieval can span all projects (`scope="all"`). The default scope
  (named project plus global) excludes other projects.
- **FR‑4 (SHOULD).** Check exact duplicates among active records in the same project or
  global scope. Writers explicitly revise a topic by reusing its key.
- **FR‑5 (MUST).** Deletion: `delete(ids)`, `delete_project(name)` — **hard**, available to both the agent
  and the CLI. Wiping everything (`purge()`) is **CLI‑only**, behind a confirmation prompt (too destructive
  for the agent surface). No soft‑delete/inactivation. (There is no per‑project `clear`; `delete_project` is the
  unit of bulk deletion — see [04-data-model.md](04-data-model.md).)

### Search and retrieval
- **FR‑6 (MUST).** Semantic search over local embeddings.
- **FR‑7 (SHOULD).** Hybrid: dense + lexical (BM25/sparse), merged via RRF.
- **FR‑8 (MUST).** Filtering by `scope`, `project`, `type`, `related_files`, `tags`, recency.
- **FR‑9 (SHOULD).** Rerank top candidates (optional local reranker).

### Sessions and context
- **FR‑10 (MUST).** Session tracking: stamp every memory with the `session_id` of the run that wrote it
  (provenance and grouping). Identity is per connection; concurrent runs in
  one project get distinct sessions. No "resume" hook and no `session_recap`.
- **FR‑11 (opt‑in).** `recall(query, project, force=True)` synthesizes an answer locally from
  retrieved memories. See [MCP API](05-mcp-api.md).
- **FR‑12 (MAY).** Tasks linked to memories.

### Rules
- **FR‑13 (SHOULD).** Per‑project and global rules (`rule`), retrievable by `search` (`type=rule`).

### Background processing
- **FR‑14 (withdrawn).** [Background consolidation](08-consolidation.md) was rejected.
- **FR‑15 (MUST).** A stored memory is searchable by text while its vector is pending.

### Integration
- **FR‑16 (MUST).** Connect via MCP to Claude Code / Cursor / Windsurf / any MCP client.
- **FR‑17 (SHOULD).** A CLI for debugging (`keepclue search/store/stats`).

### API simplicity
- **FR‑18 (MUST).** Minimal, obvious agent‑facing API **driven by real tasks — not a fixed number of tools**.
  Prefer behavior via parameters (type/scope/filters) over a tool per type or per operation; add a tool only
  when a real task needs it (e.g. `remember`, `search`, deletion, and `recall`). Minimal ≠ exactly two.
- **FR‑19 (MUST).** Operational commands (`stats`, `reindex`, `purge`) live in the CLI,
  NOT in the agent‑facing MCP surface.

## Non‑functional requirements

### Privacy / locality
- **NFR‑1 (MUST).** Cache model weights on first use and keep memory content local.
- **NFR‑2 (MUST).** Run embedding, reranking and generation locally.
- **NFR‑3 (SHOULD).** Support offline operation once required weights are cached.
- **NFR‑4 (MUST).** No telemetry.

### Lifecycle / resources (see [07-lifecycle-and-ram.md](07-lifecycle-and-ram.md))
- **NFR‑5 (MUST).** On‑demand: the service process exists only while ≥1 agent is working.
- **NFR‑6 (MUST).** Grace shutdown: after the last agent disconnects, the service exits after a configurable
  timeout (default ~5 min); if a new agent connects within it, the service stays up.
- **NFR‑7 (MUST).** No permanently running Docker daemon. Storage is embedded (in‑process).
- **NFR‑8 (MUST).** Minimal‑necessary footprint, not a fixed budget. The heavy parts (embedder + store) load
  **once** in the shared service — total `S + c·N` for N agents, not `S·N` (the connectors are thin). The shared
  service leaves ~0 resident when **no** agent is connected; while an agent works, its connector (tens of MB, in
  the agent's own process tree) lives with it. No hard ceiling — once local LLMs run they dominate the machine;
  KeepClue's job is to add the minimum, not to hit a number.
- **NFR‑9 (MUST).** Load the generator on demand for recall and release it afterwards.
- **NFR‑10 (MUST).** Correct on a 16 GB machine, including when the coding agent itself runs alongside.

### Concurrency
- **NFR‑11 (MUST).** Correct simultaneous operation of 10+ agents against the shared service.
- **NFR‑12 (MUST).** Writes are cheap: insert and schedule embedding. Concurrency is resolved inside one process.
- **NFR‑13 (SHOULD).** No lost writes under races (internal queue/lock, no "database is locked").

### Performance
- **NFR‑14 (SHOULD).** Target tens of milliseconds for MCP writes with deferred embedding.
- **NFR‑15 (SHOULD).** `search` latency — < ~200 ms at typical volume (tens to hundreds of thousands of records).

### Operations
- **NFR‑16 (SHOULD).** Install prebuilt releases with a shell command. Updates and optional cleanup preserve stored memories, models and client configuration.
- **NFR‑17 (SHOULD).** Data in a single directory (`~/.keepclue/`), easy to back up / move / delete.
- **NFR‑18 (MAY).** Export/import of memory (portability, no lock‑in).

### Engineering principles (code quality)
- **NFR‑19 (MUST).** Follow **SOLID**, **DRY**, **KISS** throughout. Prefer the simplest design that meets the
  requirement; do not over‑engineer.
- **NFR‑20 (MUST).** Separate architectural layers per **Clean Architecture**:
  - **domain** — entities & pure business rules (no framework/IO deps);
  - **application** — use cases + ports (interfaces); depends only on domain;
  - **adapters** — store / embedder / MCP / CLI implementations of the ports;
  - **infrastructure / composition root** — config, wiring (DI), entrypoints.
- **NFR‑21 (MUST).** Dependency rule: dependencies point **inward** (Dependency Inversion). Domain and use cases
  must NOT import MCP, the store engine (SQLite / `sqlite-vec`), ONNX Runtime, llama.cpp or any framework — those live behind ports.
- **NFR‑22 (SHOULD).** One reason to change per component (SRP); new stores/embedders/models are added as new
  adapters (OCP) without touching the core. Layout in [09-tech-stack.md](09-tech-stack.md).

### Testing (minimum bar)
- **NFR‑23 (MUST).** **Unit tests** cover the inner layers in isolation — domain rules and application use cases —
  using in‑memory/fake ports (no real MCP/DB/model).
- **NFR‑24 (MUST).** **Integration tests**, in separate suites, cover each adapter against its real boundary:
  store persistence (round‑trip), embedder, MCP controller, CLI, and the composition root.
- **NFR‑25 (SHOULD).** Tests run **offline and fast by default** (hash embedder; in‑memory fake repository for unit
  tests, temp‑file SQLite for integration). Heavy or
  real model backends sit behind an opt‑in marker. Strategy in [12-testing.md](12-testing.md).

### Version control
- **NFR‑26 (MUST).** Commit messages and pull/merge‑request titles & descriptions describe a change by its
  **behavior and intent** — they must **not** reference internal planning artifacts (phase numbers, step numbers,
  roadmap item ids, "MVP", or similar). The roadmap is internal structure, not changelog vocabulary.

## Core axiom constraints (what sets this project apart)

1. **No LLM on the write path.**
2. **No always‑on daemon / no Docker.** Embedded store + on‑demand service.
3. **Small model only** (≤4–8B), and even that one runs transiently, during recall.
4. **16 GB is the target bar**, not "32 GB + GPU recommended".
5. **Minimal, clear agent API** + **soft project isolation** with first‑class cross‑project search.
6. **Extra models are opt‑in.** Default = embedder + (optional) one generator; any additional small model
   must be justified by a measured gain or enabled explicitly.
7. **Clean layering.** SOLID/DRY/KISS; domain & use cases are framework‑agnostic behind ports.
