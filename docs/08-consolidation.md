# 08 — Background consolidation (explored and rejected)

The proposal was to find similar memories with the embedder, route likely duplicates
through a reranker, flag contradictions with an inference model and generate merged
text with a local language model.

A mistaken merge can erase the distinction between a decision and a rejected option.
Generated summaries can introduce unsupported claims. Running additional models
also increases memory usage on developer machines, while external inference would
send private content off the machine. These costs ruled out automatic consolidation.

## How revisions work today

- Writers use the same `topic_key` to replace an earlier version deliberately.
- Exact duplicates are checked by normalized content hash within the project or global scope.
- `get` exposes the version history. Search and browse retrieve active records.
- Background workers compute embeddings. They leave the writer's text intact.
- The optional generator answers explicit `recall` requests. Its output is transient.

See [data model](04-data-model.md), [models](06-models.md) and the
[historical generator evaluation](research/generator-benchmark.md).
