# 07 — Lifecycle (on‑demand) and RAM budget

The first request of an agent starts the service. When the last connector exits, the service
waits five minutes by default. A new connector during this interval resets the timer.
The service drains pending embedding work for a bounded time before shutdown. The next
start picks up rows that still need vectors.

## How on‑demand works

Socket activation (a standing launchd/systemd unit holding a listening socket) was considered and **dropped**:
even at ≈0 RAM it keeps OS apparatus registered when nothing runs, and it splits across launchd vs systemd. The
start is folded into the connector instead:

- **Start — the connector's job.** When a request of the agent finds no service, its `keepclue-mcp` connector runs
  `keepclue-launcher start`. That spawns the service under a **single‑spawn file lock** in `~/.keepclue/run/` (so a
  burst of connectors spawns exactly one), then polls until it accepts connections. A pidfile records the process;
  the service is detached (`start_new_session`), so it outlives the connector. An agent that never asks for
  anything starts nothing. If the start fails, the agent reads the reason and its next request tries again.
- **Exit — the service's job.** Each connector holds an exclusive `flock` on a per‑run marker in
  `~/.keepclue/run/connectors/` for its whole life; the **kernel frees the lock when the connector dies — for any
  reason, clean exit or crash/SIGKILL** — so the service counts live connectors by which markers are still locked
  (no PID tracking, immune to PID reuse). A background sweep checks every few seconds and is the **sole cleaner**
  of dead markers. When none are live it starts a grace timer (default 5 min, `KEEPCLUE_IDLE_GRACE_SECONDS`); a
  connector that appears within it cancels the shutdown, otherwise the service exits (committed data is already
  durable in the SQLite WAL). Boot counts as "the last one just left", so an orphan spawn no connector ever uses
  also exits.

So when no agent runs, **nothing** is registered — not even a socket. While agents run, each carries a thin
connector **in its own process tree** (not a daemon — it dies with the agent's MCP client); the one shared service
stays up until the last connector leaves.

## MCP transport and connectors

- The agent config points at the **thin stdio connector** `keepclue-mcp`, which passes requests to the shared
  service (`http://127.0.0.1:<port>/mcp`) and starts it on first use.
- A client that speaks streamable‑http directly can be given the URL instead — but then nothing starts the
  service for it, so it must already be running.

## RAM — minimal necessary, not a budget

The goal is to add the **minimum**, not to hit a number. The footprint is `S + c·N` for N connected agents —
the heavy parts load **once** in the shared service, with thin connectors — never `S·N`.

| State | What's in memory | RAM |
|---|---|---|
| **No agent connected** (after grace) | nothing — the service has exited | **~0** |
| **N agents, no generator** | one shared service `S` + one thin connector `c` per agent | **`S + c·N`** |
| **Recall with generation** | Generator loaded for the request | Depends on weights and context length |

Measured on real hardware (single‑user): with the chosen **pplx int8** embedder, **service `S` ≈ 1.2 GB**
(Python runtime + embedded SQLite store + the loaded embedder ~1.1 GB), **connector `c` ≈ 1–3 MB** (a Rust
program; physical footprint on macOS arm64 after thousands of calls, depending on the size of the answers). The
store is **brute‑force `sqlite-vec` + FTS5** — no ANN/HNSW index. So 10 agents ≈ `1200 + 3·10 = 1.23 GB`, vs
`1200·10 = 12 GB` if each agent ran its own server — the shared embedder is the decisive saving; the `c·N` tail
is negligible.

**The embedder is a pool of `KEEPCLUE_EMBED_WORKERS` independent instances** (default **1**, so the `S` above
is the single‑instance figure). Raising it gives *real* parallel encoding — the background embed workers and
`search` requests each lease their own instance, run with no lock, and return it. The RAM cost: the model
weights are largely shared (the `.onnx` file is mmap'd, so the OS page cache backs every session), but each
instance adds its own session + activations, so `S`'s embedder portion grows roughly with the worker count.
So `KEEPCLUE_EMBED_WORKERS` is the one knob for parallelism **and** RAM — set it to what the machine allows; when
all instances are busy a `search` simply waits for a free one (about one encode). The reranker and generator
are single‑instance pools (recall is single‑threaded).

## Settings (env / config)
```
KEEPCLUE_PORT=8765
KEEPCLUE_DATA_DIR=~/.keepclue/data
KEEPCLUE_IDLE_GRACE_SECONDS=300        # grace before shutdown after the last connector leaves
KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS=5 # how often the service sweeps for live connectors
KEEPCLUE_EMBEDDER=pplx                  # default (pplx-embed-v1-0.6b int8); hash for model-free tests
KEEPCLUE_MODELS_DIR=~/.keepclue/models     # model cache
KEEPCLUE_EMBED_MAX_TOKENS=2048          # embedder window cap; over it a memory is rejected (split it)
KEEPCLUE_EMBED_WORKERS=1                # embed worker threads = embedder instance-pool size = max parallel encodes (the RAM knob)
KEEPCLUE_SERVICE_READY_TIMEOUT=120
KEEPCLUE_EMBED_QUEUE_MAX=256
KEEPCLUE_EMBED_MAX_RETRIES=3
KEEPCLUE_EMBED_DRAIN_TIMEOUT=30
KEEPCLUE_RERANKER=off
KEEPCLUE_RERANK_TOP_K=20
KEEPCLUE_RERANKER_FILE=*Q8_0.gguf              # GGUF glob in the repo
KEEPCLUE_RERANKER_REVISION=<commit>            # optional override; the default bge is pinned in code, custom HF repos require this
KEEPCLUE_GENERATOR=unsloth/gemma-4-E2B-it-qat-GGUF  # synthesis generator: GGUF repo, absolute path or "off"
KEEPCLUE_GENERATOR_REVISION=<commit>            # optional override; default Gemma is pinned in code, custom HF repos require this
KEEPCLUE_GENERATOR_FILE=*UD-Q4_K_XL.gguf       # GGUF glob in the repo (QAT, near-lossless Q4)
KEEPCLUE_GENERATOR_CONTEXT=65536               # generator n_ctx (holds the recall bundle + answer)
KEEPCLUE_GENERATOR_MAX_TOKENS=2048             # synthesis output token cap
```

[Memory size limits](04-data-model.md#memory-size--atomicity) also apply to writes.
