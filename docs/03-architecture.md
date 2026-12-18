# 03 — Architecture

## Overview

A single core — **one service process, started on demand** — with embedded storage and an
embedded embedder. Agents connect to it through thin shims. The optional generator runs only during an explicit recall request.

```
┌─────────────┐  ┌─────────────┐         ┌─────────────┐
│  Agent A    │  │  Agent B    │   ...   │  Agent N    │   (10+)
│ (Claude Code│  │ (Cursor)    │         │             │
│  / Cursor)  │  │             │         │             │
└──────┬──────┘  └──────┬──────┘         └──────┬──────┘
       │ MCP            │ MCP                   │ MCP
   ┌───▼────┐       ┌───▼────┐              ┌───▼────┐
   │mnemo-  │       │mnemo-  │     ...      │mnemo-  │   ← thin stdio proxies (~40 MB each,
   │ mcp    │       │ mcp    │              │ mcp    │      no embedder/store)
   └───┬────┘       └───┬────┘              └───┬────┘
       └────────────────┼───────────────────────┘
                        │ HTTP/streamable‑http (localhost)
              ┌─────────▼──────────────────────────────┐
              │        mnemo service (ONE process)      │  ← starts on demand,
              │  ┌───────────────┐  ┌────────────────┐  │     exits on grace timer
              │  │  MCP router    │  │ FIFO tool lock │  │
              │  │  (MCPServer)   │  │ and scheduler  │  │
              │  └──────┬─────────┘  └───────┬────────┘  │
              │  ┌──────▼─────────┐  ┌───────▼────────┐  │
              │  │  Embedder      │  │  Store         │  │
              │  │  (ONNX, CPU)   │  │ SQLite + vec   │  │
              │  │  loaded while  │  │ + FTS5         │  │
              │  │  service alive │  │ (on disk)      │  │
              │  └────────────────┘  └───────┬────────┘  │
              └──────────────────────────────┼───────────┘
                                             │ read/write
                                    ┌────────▼─────────┐
                                    │  ~/.mnemo/data/  │  files on disk
                                    └──────────────────┘
```

## Components

### 1. Connector (`mnemo-mcp`, thin MCP proxy)
- What goes into each agent's config (`command: mnemo-mcp`) — the agent‑facing command is unchanged; only its
  internals became a proxy.
- A **stdio** process that proxies MCP calls to the shared service over streamable‑http. No embedder/store —
  ~40 MB (Python + the MCP SDK), one per agent, living in the agent's own process tree.
- **Starts the service** on launch if it is not up (single‑spawn lock + readiness poll — see
  [07-lifecycle-and-ram.md](07-lifecycle-and-ram.md)); the service counts live connectors (per‑run `flock` markers
  the kernel frees on death) and idle‑exits on grace.
- **Owns the run's session id** (one per connector run) and sends it to the service as request metadata, so the
  service stamps provenance without inventing it.

### 2. mnemo service (core, one process)
- **MCP router** (the `mcp` SDK's `MCPServer`): exposes the tools from [05-mcp-api.md](05-mcp-api.md). Every tool
  call passes one boundary (`MnemoMCPServer.call_tool`) that runs calls one at a time in arrival order, binds the
  calling agent's session id for the call, and returns any failure to the agent as a readable tool error.
- **Write path**: `remember` commits the text, then schedules the vector. The
  [embedding scheduler](#deferred-embedding-async-vector-computation) handles backpressure.
- **Read path** (retrieval): `search` → query embedding → filtered cosine scan + FTS5 → (optional) rerank.
- **Embedder**: the ONNX model (pplx int8) loaded into the process while the service is alive. CPU. Powers both
  `search` and the background embed worker.
- **Store**: an embedded SQLite database (`sqlite-vec` for vectors + FTS5 for lexical). One file in `~/.mnemo/data/`. No separate daemon/Docker. See [adr/0001-storage-engine.md](adr/0001-storage-engine.md).

### 3. Optional model stages

The [reranker and generator](06-models.md) operate on reads. The generator produces a
transient answer to an explicit question. Only the writer revises a stored memory.
[Background consolidation](08-consolidation.md) was explored and rejected.

## Data flows

### Write

1. Validate scope, project, type and content length. Compute the normalized content hash.
2. Check for an active duplicate within the same project or global scope. Repeating the
   same text with a different explicit key raises a conflict.
3. Insert the memory and update FTS5. For an existing topic key the transaction also
   supersedes the active version and links its successor to it.
4. Schedule vector computation after commit. MCP normally defers this step. The CLI
   embeds inline. The MCP reply identifies the memory and reports the write status.

### Deferred embedding (async vector computation)
Rows without a vector serve as a durable queue. FTS5 can return the record immediately.
The dense path picks it up after its vector is stored.

**Embedding scheduler — a port, called by the use case.** Signalling lives in the **application layer, not the
repository** (the repo stays pure persistence). The use case owns "store, then schedule".
- `SyncEmbeddingScheduler` — embeds inline (`content_for(id) → encode → set_vector`). Used by the **CLI** (one‑shot
  process) and offline tests.
- `AsyncEmbeddingScheduler` — used by the **service**: `schedule(id)` just **notifies** (the row is already pending
  in the DB); a pool of worker threads drains the pending rows.

**Worker lifecycle.** Workers drain pending rows at startup and wake on a scheduler
notification. Each claims an ID before encoding it. When the backlog reaches
`MNEMO_EMBED_QUEUE_MAX` (256 by default), the writer encodes inline. Failed jobs retry
with backoff. After the retry budget expires the row remains searchable via FTS5 and
can be retried on the next service start. Shutdown allows a bounded drain period.

### Read

Both retrieval paths restrict the candidate set to active rows that match the requested
scope and filters. SQLite ranks dense candidates by cosine distance and lexical candidates
by FTS5 BM25. The application combines their ranks with weighted reciprocal rank fusion
(`k=60`, dense weight 0.6, lexical weight 0.4). Search can optionally rerank candidates.
Browse uses creation time. Exact reads by ID can also retrieve superseded versions.

`recall` retrieves evidence for a question and returns a summary and source references.
The MCP tool requires `force=true`. The [API reference](05-mcp-api.md) lists the response fields.

## Concurrency

Connectors share one service. Its FIFO tool boundary serializes reads and writes,
including recall. Background embedding runs independently. The CLI creates its own
container and accesses SQLite directly. See [lifecycle and RAM](07-lifecycle-and-ram.md)
and [the storage decision](adr/0001-storage-engine.md).
