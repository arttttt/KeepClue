# 13 — Install, use and update mnemo

## Install a release

Use the latest [GitHub release](https://github.com/arttttt/mnemo/releases)
on Apple Silicon or Linux with glibc (x86-64 or ARM64). The installer uses a
POSIX shell, curl, tar, awk and either sha256sum or shasum. Each archive
includes Python 3.13, the CLI, MCP connector, service and native dependencies.
Model weights download on first use and stay under `~/.mnemo/models` by default.

```sh
curl -fsSL https://github.com/arttttt/mnemo/releases/latest/download/install.sh | sh
```

From a repository checkout run `./install.sh` for the same result. For a specific
version use the command in its release notes. An unzipped [CI artifact](12-testing.md)
has everything for an offline install. Run `sh install.sh` beside its `SHA256SUMS`
and `.tar.gz` files. An explicit `MNEMO_RELEASE_URL` overrides both sources and
must point to a directory containing those files.

The default prefix is `~/.local`. To change it, set `MNEMO_INSTALL_PREFIX` to an
absolute path before installing. Put the prefix's `bin` directory on your PATH
in your shell profile. For the default prefix, try the following in a terminal.

```sh
export PATH="$HOME/.local/bin:$PATH"
mnemo version
mnemo setup --dry-run
mnemo setup
```

## Update and clean up

```sh
mnemo update
mnemo update --clean
```

Choose the second command to remove unused managed versions after a successful
update. The same option works with `./install.sh --clean` and `curl ... | sh -s -- --clean`.
The installer verifies SHA-256, tests the new build on temporary storage, then
switches all three commands together through `~/.local/share/mnemo/current`.
It leaves client configuration, the database and model caches in place.

Old processes can finish using their original runtime. Close the connected MCP
clients and let the old service exit after its idle grace period (five minutes
by default). Reconnect to load the new version. Run `mnemo update --clean`
again to remove versions that were still running during the first cleanup.

## Migrate from a checkout

1. Close client sessions. For an old development checkout, `./dev.sh stop` there
   stops the service. Deactivate the development environment.
2. Run `./install.sh` or the release command above. If an existing tool owns a
   command in the target directory, the installer stops. Move that tool aside
   or choose another prefix. Cleanup leaves source checkouts and unrelated tools alone.
3. Check `mnemo version` and `command -v mnemo-mcp`. In each client, replace the
   old `uv run --directory ... mnemo-mcp` command and arguments with the stable
   path to `mnemo-mcp` from the new prefix. Preserve any custom environment
   variables, especially storage paths. Preview automatic setup with
   `mnemo setup --dry-run`.
4. Reopen the clients. The default store remains under `~/.mnemo/data`.
   Future updates keep the same executable paths.

## Use the CLI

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

All commands except the installer command `update` support `--json`. Under `--json`, `setup`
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

## Connect MCP clients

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

## Development from source

Install [uv](https://docs.astral.sh/uv/) and a C++ toolchain for
`llama-cpp-python`. Development requires Python 3.10+ with loadable SQLite
extensions. The command below selects a compatible managed Python.

Use a feature branch based on `main`. Source installs report `0.0.0.dev0`.
Release builds receive their version in a temporary checkout.

```bash
git clone https://github.com/arttttt/mnemo.git
cd mnemo
uv sync --managed-python --python 3.13 --locked --extra dev
source .venv/bin/activate
mnemo version
```

The optional `./dev.sh` helper provides a menu. `./dev.sh install` creates an
editable environment. Pull changes separately, then run `./dev.sh update` to
reinstall dependencies and stop the old service. Reconnect clients to load new code.
See [testing](12-testing.md) for targeted tests and the CI matrix.

## Publish a release

Under **Actions → Release → Run workflow**, select `main` and run the workflow.
Once all checks pass, it publishes a GitHub Release automatically. For builds
without publication, run [tests](../.github/workflows/tests.yml) instead.

The [release workflow](../.github/workflows/release.yml) selects one UTC date
for the selected commit. The first release uses
`YYYY.MM.DD`. Further releases that day use one more than the highest suffix,
starting with `.1`. Existing tags from the previous version scheme are ignored.
Python normalizes leading zeros, so tag `2027.01.02.1` corresponds to CLI
version `2027.1.2.1`.

The [CI jobs](12-testing.md) stamp the package and lock file in temporary
checkouts. After all checks pass, the publish job compares the installers,
verifies the three archives and attaches those exact files, `SHA256SUMS`
and `install.sh` to the GitHub release. The tag targets the tested commit.
