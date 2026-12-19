# KeepClue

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

## Upgrade from Mnemo

Run `mnemo update` once the first KeepClue release is available. The standard
installer backs up SQLite, moves `~/.mnemo` to `~/.keepclue` and leaves the old
path as a link. Existing sessions can stay open. Old commands and environment
variables are supported for two transition releases. See the [migration guide](docs/13-usage.md#upgrade-from-mnemo).

## Install & use

On Apple Silicon or Linux (x86-64 or ARM64 with glibc), install the latest
[release](https://github.com/arttttt/mnemo/releases) with one command.

```sh
curl -fsSL https://github.com/arttttt/mnemo/releases/latest/download/install.sh | sh
```

From a checkout, run `./install.sh`. To try a [CI build](docs/12-testing.md)
before release, unzip its artifact and run `sh install.sh` inside it. The archive
includes Python and native dependencies. Model weights download on first use.

```sh
export PATH="$HOME/.local/bin:$PATH"
keepclue version
keepclue setup --dry-run
keepclue setup
```

Update with `keepclue update`. Use `keepclue update --clean` to remove unused managed
builds. Both preserve memory, cached models and client settings.

See [installation and updates](docs/13-usage.md) for requirements, migration from
a checkout and CLI examples. See the [MCP reference](docs/05-mcp-api.md) for tool
arguments and results.
