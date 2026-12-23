# 09 — Tech Stack

Concrete choices for v1, with the rationale and the alternatives considered.

## Language / runtime: **Python**

- **Why:** the richest "batteries‑included" path for this stack — MCP SDK (MCPServer), ONNX Runtime,
  `sqlite-vec`, `llama-cpp-python`, model tooling.
- **Alternative:** TypeScript/Node (good MCP SDK, single‑binary‑ish via Bun). Viable, but the local‑ML
  ecosystem (embedders, llama.cpp bindings, GBNF) is smoother in Python. Pick TS only if the team is TS‑first.

## MCP layer: **MCPServer** (official `mcp` Python SDK, 2.x)

- Exposes the tools from [05-mcp-api.md](05-mcp-api.md).
- Transport: **streamable‑http** for the shared service + a thin **stdio connector** (`keepclue-mcp`) per agent.

## Connector: **Rust** (`connector/`)

- **Why:** one copy runs for every agent, and a Python one takes 56–62 MB of memory each; this one takes 1–3 MB.
  Everything that exists once — the service, the CLI, the settings — stays in Python.
- **Libraries:** `tokio` (one thread), `hyper` with its `http-body-util` and `bytes` (HTTP/1 client),
  `serde`/`serde_json`, `dlmalloc` (the allocator of macOS would keep the memory of large answers). No MCP SDK: the
  connector passes two methods on without looking into them and answers the few others itself. Our own code has no
  `unsafe`.

## Store (embedded): **SQLite + `sqlite-vec` + FTS5**

KeepClue's core is a **mutable, evolving typed store** (in‑place updates, atomic supersede, point lookups, edges)
that also needs vector search — an **OLTP** shape, not an append‑only vector warehouse. So the engine is a
relational one *with* a vector index, not a vector DB with bolted‑on relational features. One embedded file
under `~/.keepclue/data/`, no server, ~0 idle RAM. **One backend only — we don't mix stores.**

- **Relational core, edges, transactions, point lookups, in‑place updates:** native SQLite.
- **Vector search:** `sqlite-vec` — the embedding is a `BLOB` column on the `memories` row, ranked by the
  `vec_distance_cosine` scalar over a `WHERE`‑filtered scan (brute‑force; **no `vec0` virtual table**, so every
  structured filter — including the list‑valued `tags`/`related_files` via `json_each` — is a plain `WHERE`).
  Well under ~100 ms at our scale (single user; thousands–low‑hundred‑thousands of records); ANN is unnecessary.
  See [the ADR](adr/0001-storage-engine.md#why-a-blob-column--scalar-distance-not-a-vec0-virtual-table) for why
  `BLOB`+scalar over `vec0`.
- **Lexical search:** FTS5 (BM25), built into SQLite (external‑content over `content`, trigger‑synced).
- **Hybrid:** dense + lexical fused by weighted reciprocal rank fusion (k=60) in the application layer.

Full rationale and the alternatives weighed (LanceDB, a two‑store split, DuckDB, Postgres+pgvector, libSQL) are
in [adr/0001-storage-engine.md](adr/0001-storage-engine.md). In short: LanceDB (the earlier choice) is an
append‑optimized analytical vector store — strong on vector ANN but structurally awkward for a mutable
relational core (no multi‑row transaction, no joins/edges, costly in‑place updates). **libSQL/Turso** (a SQLite
fork with native DiskANN ANN) is the upgrade path if we ever outgrow brute‑force.

## Embeddings: **ONNX Runtime** (`onnxruntime`, CPU EP)

- Local, CPU, no API key. Default model = **`pplx-embed-v1-0.6b` int8 ONNX** (chosen 2026-06; see
  [06-models.md](06-models.md) and [research/embedder-benchmark.md](research/embedder-benchmark.md);
  1024 dimensions). The runtime loads a pinned ONNX model and caches weights on first use.

## Optional read stages

The generator uses llama.cpp through `llama-cpp-python` to answer explicit recall
requests. Reranking is disabled by default. See [model choices](06-models.md).

## On‑demand lifecycle: **connector‑spawned service** + grace idle‑exit

- The `keepclue-mcp` connector starts the shared service on demand (single‑spawn file lock + readiness poll); the
  service ref‑counts connectors and idle‑exits on a grace timer when the last one disconnects. No socket
  activation (dropped — it keeps a standing OS unit), no resident daemon. See [07-lifecycle-and-ram.md](07-lifecycle-and-ram.md).

## Packaging / install

- See [installation and updates](13-usage.md). `keepclue setup` configures MCP clients.
- The default `~/.keepclue/` layout separates data, model cache and runtime files.

## Dependency shortlist (Python)

```
mcp                      # MCPServer
sqlite-vec               # vector search inside SQLite (FTS5 is built in)
onnxruntime + tokenizers
llama-cpp-python         # shipped recall generator runtime (model stage can be disabled)
pydantic                 # schemas / config
typer                    # CLI
```

## Code architecture (Clean Architecture layers)

Dependencies point **inward** (domain ← application ← adapters ← infrastructure). The core is framework‑agnostic
(SOLID/DRY/KISS — see [02-requirements.md](02-requirements.md) NFR‑19..22).

```
src/keepclue/
├── domain/            # entities & pure rules: Memory, types, scopes, hashing/normalize. No deps.
├── application/       # use cases + ports (interfaces)
│   ├── ports/           TextEmbedder, MemoryRepository
│   └── use_cases/       application operations
├── adapters/          # implement ports / handle I/O
│   ├── store/           SQLite repositories
│   ├── embedding/       HashEmbedder (model-free tests)
│   ├── mcp/             MCPServer controller exposing remember/search/delete
│   └── cli/             Typer controller
└── infrastructure/    # composition root: config, wiring (DI), entrypoints
    ├── config.py
    └── composition.py   builds use cases from config (selects adapters)
```

- **Ports live in `application`**; concrete adapters implement them (Dependency Inversion).
- Domain and use cases import **nothing** from `mcp`, `sqlite`, ONNX Runtime, or `llama.cpp`.
- Adding a backend = a new adapter; the core stays untouched (Open/Closed). Adapters are swappable (Liskov).
