# 06 — Models

## 1. Embedder

The service shares an embedder across agents. `search` and `recall` encode queries on
demand. MCP writes normally defer embedding to a worker. CLI writes embed inline.
Switching vector spaces requires a full reindex. Use the deterministic `hash` embedder
only for isolated tests. Topic replacement depends on an explicit key.

**Default: `pplx-embed-v1-0.6b`, int8 ONNX, on CPU.** Chosen 2026-06 after a full benchmark — see
[research/embedder-benchmark.md](research/embedder-benchmark.md) for the evidence. (q4 is the
**fast profile** — switch to it only if recall latency/throughput becomes a measured problem.)

**Requirements (what the chosen embedder had to satisfy):**
- **Local / offline.** Runs entirely on the machine, no cloud call ever.
- **CPU‑feasible.** Must run acceptably on CPU — the 16 GB target machine often has no discrete/CUDA GPU
  (e.g. Apple Silicon). A GPU/Metal may be used if present (faster) but is **not** required.
- **Context window.** The configured encoder window must accommodate a complete memory.
- **Good semantic quality.** Strong retrieval on paraphrased, conceptual queries.
- **Hybrid‑friendly (ideally).** Plays well with the dense + lexical/sparse hybrid step.
- **Fixed dimension.** The dimension is fixed at store init — changing the embedder later means a reindex.

**Why pplx-0.6b** (full results in [research/embedder-benchmark.md](research/embedder-benchmark.md)):
on our 44-memory / 50-query corpus it is the quality leader (r@1 .72 / MRR .96 / r@5 .95) and the
**only** candidate strong at **paraphrase** (MRR .96) — the dominant real recall pattern, since an agent
asks in different words than a memory was written; Gemma/Granite collapse on paraphrase (.71–.85).
CPU-only is a feature here: it meets the mandatory CPU-feasible requirement with no Metal dependency
(pplx OOMs on torch-MPS and has no MLX build, but doesn't need either).

**Why int8, not q4:** int8 is ≈ lossless vs fp32 (r@1 .72 / MRR .96) and the lightest pplx footprint
(1.1 GB); its cost is latency — ~195 ms/query, fine for an on-demand recall (not a hot path). q4 trades
−3 pp quality for 37 ms (≈ 5× faster) and is the **fast profile** to switch to *if* recall
latency/throughput under heavy concurrency turns out to be a real bottleneck — a one-line precision
change (`onnx/model_q4.onnx`). Start with int8; optimize latency only if measured.

| Variant | Runtime | p50 | RAM (footprint) | r@1 / MRR | Note |
|---|---|---:|---:|---:|---|
| **pplx-embed-v1-0.6b int8** ✅ | CPU | ~195 ms | 1.1 GB | .72 / .96 | default — MIT, dim 1024, 32K ctx, paraphrase .96, ≈ lossless |
| pplx-embed-v1-0.6b q4 | CPU | 37 ms | 1.3 GB | .69 / .94 | fast profile — ~5× faster, −3 pp quality; use if latency-bound |
| granite-embedding-97m-multilingual-r2 q4 | CPU | 3.6 ms | 0.8 GB | .58 / .85 | fallback: hard RAM/latency floor, Apache, multilingual; paraphrase .75 |
| embeddinggemma-300m 8bit | MLX | 7 ms | 3.4 GB | .64 / .91 | fallback: Metal-only target; no CPU path, gated |
| pplx-embed-v1-late-0.6b (ColBERT) | CPU | 124 ms | ~1.5 GB | .68 / .92 | rejected: ~26× storage (multi-vector), no win over dense |

### Runtime and limits

The default configuration loads `onnx/model_quantized.onnx` from the pinned
`perplexity-ai/pplx-embed-v1-0.6b` revision. The vector dimension is 1024.
The table above records benchmark candidates. The supported embedder settings are
`pplx` and `hash`.

The write limit is the smaller of the encoder window (`KEEPCLUE_EMBED_MAX_TOKENS`,
default 2048) and the memory type's limit (128 tokens for rules, 512 for other
memories). Increasing the window leaves the type limits in effect. Oversize writes
fail with an error so the caller can revise the content.

## 2. Generator for recall

The experimental MCP tool requires `recall(query=..., project=..., force=True)`.
The CLI equivalent is `keepclue recall PROJECT QUERY`. The generator runs locally via
`llama-cpp-python` and is released after synthesis. Its default model is
`unsloth/gemma-4-E2B-it-qat-GGUF` with the `*UD-Q4_K_XL.gguf` file pattern.
Set `KEEPCLUE_GENERATOR=off` to disable synthesis. Use `search`, `browse` or `get` for
verbatim evidence. A generated answer can be wrong.

## 3. Optional reranking

`KEEPCLUE_RERANKER=off` is the default. Set it to
`gpustack/bge-reranker-v2-m3-GGUF` for the pinned Q8 model. Search applies a
confidence policy to decide when to rerank. Recall can use the same reranker when
selecting evidence. Both stages operate on reads.

`KEEPCLUE_GENERATOR` and `KEEPCLUE_RERANKER` also take a model file of your own, by its
absolute path. Anything else names a Hugging Face repository.

See [runtime settings](07-lifecycle-and-ram.md), the [generator experiments](research/generator-benchmark.md)
and the [decision on consolidation](08-consolidation.md).
