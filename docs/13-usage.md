# 13 — Build, install, use, update

A practical flow for running and testing mnemo. `uv` is the primary path; plain `pip`/`venv` works too.

## Development helper

Run `./dev.sh` in a checkout for the menu. `./dev.sh install` creates an editable
development environment. `./dev.sh update` reinstalls the package and asks the running
service to stop. Pull changes separately. `./dev.sh test` accepts pytest arguments.

## Prerequisites

- **macOS or Linux.** CI tests both. Windows is not supported: the service and the connector use
  Unix-only modules (`fcntl`, `resource`) and signals.
- **Python 3.10+ whose `sqlite3` can load SQLite extensions** (CI runs 3.10 and 3.13). mnemo keeps its
  vectors in sqlite-vec, an SQLite extension, and Python can load one only when it was built with
  `--enable-loadable-sqlite-extensions`.
  - Can: the Python builds uv installs, Homebrew's, conda-forge's, and the packages of Debian and Ubuntu,
    Fedora, Arch and Alpine.
  - Cannot: the macOS system Python (`/usr/bin/python3`, which is also only 3.9), the python.org installer
    for macOS, and pyenv's default build.
  - To check an interpreter:
    `python3 -c "import sqlite3; sqlite3.connect(':memory:').enable_load_extension(True); print('ok')"`
    prints `ok`, or fails with an AttributeError. On such a Python mnemo installs, then stops when it
    opens the store, with an error that names the interpreter. An MCP client shows only that the
    service exited; the error is in `~/.mnemo/run/service.log`.
- **[uv](https://docs.astral.sh/uv/)** — effectively required, not just convenient: it provides a
  suitable interpreter. Note that uv takes a Python 3.10+ already on the machine before it downloads its
  own; if that one cannot load extensions, ask for uv's own with `uv venv --managed-python`. With plain
  `pip`/`venv` you must first install a suitable Python yourself.
- The default install includes the runtime for the pplx embedder and recall generator. Model weights are
  fetched once into `~/.mnemo/models`, then loaded cache-first without a network round-trip.

## 1. Get the code

```bash
git clone https://github.com/arttttt/mnemo.git
cd mnemo
```

## 2. Build & install (dev)

**uv:**
```bash
uv venv                          # create .venv
uv pip install -e ".[dev]"       # default pplx + recall runtimes, plus pytest
```

**pip:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Reinstall an editable package when its dependencies, version or entry points change.
Restart the service and reconnect clients to load new code.

## 3. Run targeted tests

See [Testing](12-testing.md) for the CI matrix and local commands.

## 4. Use it — CLI

For a model-free example use a temporary store. Keep the environment settings
inside the subshell so the example stays separate from your regular memory.

```bash
(
  set -e
  export MNEMO_EMBEDDER=hash
  MNEMO_DATA_DIR="$(mktemp -d)"
  export MNEMO_DATA_DIR
  export MNEMO_SQLITE_PATH="$MNEMO_DATA_DIR/memory.db"
  mnemo create-project checkout-api
  mnemo store "Use HTTP-only cookies for refresh tokens" --type decision --project checkout-api --topic-key auth/jwt-model
  mnemo store "Confirm destructive operations" --type rule --scope global
  mnemo search "refresh tokens" --project checkout-api
  mnemo browse --type rule --project checkout-api
  mnemo get --topic-key auth/jwt-model --project checkout-api --json
  mnemo stats
)
```

With a development install, activate the environment first using `source .venv/bin/activate`.
The hash embedder exercises the CLI without downloading weights. Use the default
`pplx` model for semantic retrieval.

#### Output: human by default, `--json` for agents/scripts

Every command prints **human-readable** text by default — scannable lists, the memory
type, the durable `topic_key`, a date, and a one-line snippet — meant for a person at a
terminal. Pass **`--json`** to get the bare JSON payload instead, the stable contract for
agents and scripts to parse:

```bash
mnemo search "how is auth done" --project checkout-api          # human: ranked list with snippets
mnemo search "how is auth done" --project checkout-api --json   # JSON: a list of hit objects
mnemo get --topic-key auth/jwt-model --project checkout-api --json
mnemo stats --json
```

`--json` works on every command (including `version` and `setup`). Under `--json`, `setup`
is non-interactive: name a client or pass `--all` to wire and get the result as JSON;
with neither, it reports the detected clients instead of prompting. Errors stay the same
in both modes — a clean message on stderr and a non-zero exit code.

The default store, cached weights and runtime files live in separate directories under
`~/.mnemo/`. The SQLite path can be overridden independently. Run experiments against
an isolated snapshot and account for committed changes in the write-ahead log.

### Config (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MNEMO_DATA_DIR` | `~/.mnemo/data` | data directory |
| `MNEMO_SQLITE_PATH` | `<data>/memory.db` | SQLite store file (SQLite + `sqlite-vec` + FTS5 — the store) |
| `MNEMO_EMBEDDER` | `pplx` | `pplx` (default, pplx-embed-v1-0.6b int8) · `hash` (model-free tests) |
| `MNEMO_MODELS_DIR` | `~/.mnemo/models` | local model cache |
| `MNEMO_EMBED_MAX_TOKENS` | `2048` | encoder window, subject to the 128-token rule cap and 512-token cap for other types |

## 5. Use it — MCP (one-command setup)

`mnemo setup` wires a client to the connector for you — no hand-editing JSON. It resolves the right
launch command (an absolute `mnemo-mcp`, or `uv run --directory <repo> mnemo-mcp` from a checkout) and
either runs the client's own `mcp add` or writes its config file. For clients that do not read the
tools' side-effect hints, it also adds permission rules (below).

```bash
mnemo setup                 # detect installed clients, list them, pick which to wire
mnemo setup cursor          # wire one explicitly (no prompt)
mnemo setup --all           # wire every detected client
mnemo setup --dry-run       # show what it would do, write nothing
```

Supported clients: **claude-code**, **codex** (via each one's official `mcp add`), and **kimi-code**,
**cursor**, **windsurf**, **opencode** (by writing their MCP config: `$KIMI_CODE_HOME/mcp.json` or
`~/.kimi-code/mcp.json` for Kimi Code; for OpenCode, `~/.config/opencode/opencode.json` in the shape
OpenCode 1 and 2 both read, or OpenCode 2's own shape when the file already uses it). The agent then has the mnemo
memory tools — **`remember`**, **`search`**, **`browse`**, **`get`**, **`recall`**, **`delete`**, and the project
tools (`create-project` / `update-project` / `list-projects` / `delete-project`). Wiping everything
(`purge`) is intentionally **CLI‑only**.

**Permission rules.** mnemo's tools run without an approval prompt, except the deletes (`delete`,
`delete_project`), which still ask. Codex gets this from the tools' annotations. Claude Code, Kimi Code
and OpenCode 2 ask before every MCP call their config does not allow, and OpenCode 1 runs every tool
unasked in its main agents, deletes included; none of them reads the annotations, so `setup` adds
these rules to their config, keeping everything else in the file:

| Client | File | Rules |
|---|---|---|
| Claude Code | `~/.claude/settings.json` (`$CLAUDE_CONFIG_DIR/settings.json` when set) | `permissions.allow`: `mcp__mnemo__*`; `permissions.ask`: `mcp__mnemo__delete*` |
| Kimi Code | `config.toml` next to `mcp.json` | two `[[permission.rules]]`: ask `mcp__mnemo__delete*`, then allow `mcp__mnemo__*` |
| OpenCode | `opencode.json` | `"permission"`: `"mnemo_*": "allow"`, `"mnemo_delete*": "ask"`, last; with OpenCode 2's `permissions` list, the same two rules at its end |

OpenCode applies these rules to every agent, after the agent's own defaults, so agents that deny
every tool by default, such as `explore`, can use mnemo's tools too.

Re-running `setup` adds only the rules that are missing; a file that already has them keeps its
content. Setup leaves a file alone when it cannot change it safely: not valid JSON or TOML, a Kimi
`permission.rules` written inline, or an OpenCode rule the user set for mnemo's tools with another
value (`"mnemo_*": "deny"`, say), which mnemo's rules would otherwise override. It then reports the
client as failed and prints the rules to add by hand. On Python 3.10, which cannot read TOML, it
prints Kimi Code's rules instead of writing them. `claude mcp add` refuses a server that is already
there, so on a machine where mnemo is wired, `setup claude-code` reports that failure but still adds
the rules.

Prefer to wire it by hand? Point the client's MCP config (stdio transport) at `mnemo-mcp`, e.g. for
Claude Code:
```bash
claude mcp add --scope user mnemo -- mnemo-mcp
# or, from a checkout without a global install:
claude mcp add --scope user mnemo -- uv run --directory /ABS/PATH/to/mnemo mnemo-mcp
```

> The on‑demand lifecycle is live: the `mnemo-mcp` connector **auto‑starts** the shared service on first use and
> the service **idle‑exits** after a grace period once no connector is alive — see
> [07-lifecycle-and-ram.md](07-lifecycle-and-ram.md). No manual start/stop needed (`./dev.sh stop` remains as a
> manual override).

## 6. Update a development checkout

```bash
git switch main
git pull --ff-only
./dev.sh update
```

Reconnect your MCP clients after updating. A connector starts the service on demand.

## 7. Contributing flow (gitflow: feature → main)

```bash
git checkout main && git pull
git checkout -b feature/<short-name>
# ... code + unit/integration tests ...
uv run pytest
git push -u origin feature/<short-name>
# open a PR into main; merge when green
```

No `develop` branch — feature branches target `main` directly.
