# mnemo

Local‑first memory for AI coding agents — typed, deterministic, project‑scoped.

## What it is

A persistent memory layer for AI coding agents (Claude Code, Cursor, Windsurf, any MCP client) that
remembers decisions, bugs, progress, and rules across sessions, so you don't re‑explain your project
every time.

- **local‑first** — the embedder and the optional `recall` model run on your machine; external model
  providers are a possible option, not a requirement;
- **deterministic** — the writer controls the text and revisions. mnemo never runs
  a model over your memories to extract, merge, or summarize them, and nothing rewrites them in the
  background; a stored memory changes only on an explicit update using the same `topic_key`;
- **on‑demand** — nothing runs in the background; the shared service starts under load and exits after
  an idle grace period;
- **no Docker, no external DB** — the whole store is one process over SQLite + `sqlite-vec` + FTS5;
- **typed & project‑scoped** — `decision / progress / rule / learning / research / working-notes`,
  scoped per project, with first‑class cross‑project search on request (`scope=all`);
- **small MCP surface** — one write (`remember`) and four reads (`search` by meaning, `browse` by
  filter, `get` by id/topic_key, `recall` for an LLM‑synthesized answer), plus `delete` and project
  tools.

## How writes work

The service commits the memory and its full-text index first. Workers compute the vector
locally, so the text is searchable while the vector is pending. The CLI embeds inline.
Reusing a topic key preserves the previous version for inspection with `get`.
The experimental MCP `recall` tool uses a local generator only when called with `force=true`.

## Retrieval quality

Retrieval is tested in‑repo (`tools/eval/`) against public benchmarks (LoCoMo, LongMemEval) and a
real project‑fact set, where it compares favorably with other open‑source memory servers on Recall@k
and abstention.

## Install & use

mnemo runs on macOS and Linux, under Python 3.10+ whose `sqlite3` can load SQLite extensions: the
macOS system Python, the python.org installer for macOS and pyenv's default build cannot.

See [docs/13-usage.md](docs/13-usage.md) for install, the CLI, and one‑command MCP client setup
(`mnemo setup`). The full tool surface is in [docs/05-mcp-api.md](docs/05-mcp-api.md).
