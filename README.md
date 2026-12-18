# mnemo

Local‑first memory for AI coding agents — typed, deterministic, project‑scoped.

## What it is

A persistent memory layer for AI coding agents (Claude Code, Cursor, Windsurf, any MCP client) that
remembers decisions, bugs, progress, and rules across sessions, so you don't re‑explain your project
every time.

- **local-first** — your memories, embeddings and optional answer generation stay on your machine.
  Model weights download on first use.
- **deterministic revisions** — reuse a topic key to update an earlier entry. Its history stays available.
- **on-demand** — connectors share one service that exits after an idle grace period.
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

[Evaluation tools](tools/README.md) cover LoCoMo, LongMemEval and project-specific retrieval.

## Install & use

On macOS or Linux, open [GitHub Releases](https://github.com/arttttt/mnemo/releases)
and run the **Install** command from a calendar release. It installs the wheel and
its dependencies in an isolated [uv](https://docs.astral.sh/uv/) tool environment.
Then run:

```bash
mnemo version
mnemo setup --dry-run
mnemo setup
```

See [installation and updates](docs/13-usage.md) for requirements, migration from
a checkout and CLI examples. See the [MCP reference](docs/05-mcp-api.md) for tool
arguments and results.
