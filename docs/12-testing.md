# 12 — Testing

Testing is a first‑class requirement (NFR‑23..25), not an afterthought. Two distinct kinds, kept in separate suites.

## Layers → test kind

| Layer | Kind | How |
|---|---|---|
| `domain` (entities, rules) | **unit** | pure, no I/O — hashing, normalization, entity invariants |
| `application` (use cases) | **unit** | drive use cases with in‑memory/fake ports; assert behavior (dedup, scoping) |
| `adapters` (store / embedder / mcp / cli) | **integration** | exercise each adapter against its real boundary |
| `infrastructure` (container / config) | **integration** | wiring builds a working use case from config |

## Layout

```
tests/
├── unit/
│   ├── test_domain.py
│   └── test_use_cases.py
└── integration/
    ├── test_store_contract.py         # storage behavior and persistence
    ├── test_cli.py                    # CLI commands end-to-end
    ├── test_mcp_server.py             # what each MCP tool answers
    ├── test_connector_contract.py     # the connector's protocol, on the real program
    ├── test_connector_failures.py     # what happens when the service fails
    └── test_pplx_embedder.py          # real embedder (marked heavy)
```

## Principles

- **Fast & offline by default:** tests use the `hash` embedder; unit tests inject an in‑memory fake repository,
  integration tests run against a temp‑file SQLite store — no network, no heavy deps.
- **Heavy/networked tests are opt‑in:** real model integrations live behind `@pytest.mark.heavy` and
  are skipped unless explicitly requested.
- **Ports enable isolation:** because use cases depend on ports, unit tests inject fakes — no MCP/DB needed to test core logic.
- **Each behavior is tested once,** at the boundary where a user would notice it broken. A test stays only
  if it can fail for a realistic mistake that no other check catches.
- **Determinism:** the `hash` embedder is deterministic, so semantic‑ranking assertions are stable in CI.

## Running tests

Run the tests for the changed behavior locally. For example, to check the MCP boundary:

```bash
uv run --extra dev pytest tests/integration/test_mcp_server.py tests/integration/test_mcp_wire_contract.py
```

The [tests workflow](../.github/workflows/tests.yml) runs the default suite on pull
requests and pushes to `main`. Changes confined to Markdown, `docs/` and `LICENSE`
are skipped. A new CI run on `main` cancels the previous automatic run on that
branch. Updating, closing or merging a pull request cancels any checks still
running for that PR. Manual tests and release builds run independently of these
automatic checks. Each job installs locked dependencies
with `uv sync --locked --extra dev`, tests and builds the connector, and runs
`uv run --locked --extra dev pytest`.

The connector's own tests run with `cargo test --manifest-path connector/Cargo.toml`.
The Python tests drive the program installed at `.venv/bin/keepclue-mcp`, so run
`./dev.sh connector` after changing it.

| Runner | Managed Python | Tests | Actions artifact |
|---|---|---|---|
| Ubuntu 24.04 x86-64 | 3.10 | Whole suite | None, source compatibility only |
| Ubuntu 24.04 x86-64 | 3.13 | Whole suite | `mnemo-linux-x86_64` |
| Ubuntu 24.04 ARM64 | 3.13 | Processes, signals, locks and memory | `mnemo-linux-arm64` |
| macOS 15 Apple Silicon | 3.13 | Processes, signals, locks and memory | `mnemo-macos-arm64` |

The macOS job runs only for a release and when the tests workflow is started by hand,
because GitHub's macOS runners have a long queue. Start it by hand for a change that
may behave differently on macOS, or to get a macOS archive before a release.

Each 3.13 job builds the native archive and exercises the installer in a temporary
directory before uploading. The checks cover the version, native imports, MCP
startup, checksum rejection, updates, cleanup and persistence of a test memory.
The workflow downloads the native archives of 2026.12.18, the last one named Mnemo,
and 2026.12.19, the last one with the connector in Python. It checks their pinned
digests before running each version's own installer in a disposable home. The update
test keeps the old MCP connector open and checks the service PID and the stored
record, and for 2026.12.18 also the backup, compatibility link and conflict handling.
The platform artifact names still start with `mnemo-` so the released updaters can
download them.

A Linux build measures which glibc its native files need and fails above 2.39, the
version of the pinned image. The archive carries the measured version, and the
installer refuses a system with an older one before it changes anything.

Regular CI builds use `0.0.0.dev<run_id>`. The release workflow supplies a calendar
version to the same jobs.

To try a trusted build, download the matching artifact from the Actions run,
unzip it and run `sh install.sh` in the extracted folder. Keep the script,
`SHA256SUMS` and the archive together. To test alongside an existing installation
without opening its store, use a temporary prefix and data directory.

```sh
(
  set -e
  unset MNEMO_DATA_DIR MNEMO_SQLITE_PATH MNEMO_INSTALL_PREFIX
  trial=$(mktemp -d)
  export KEEPCLUE_INSTALL_PREFIX="$trial/local" KEEPCLUE_DATA_DIR="$trial/data"
  export KEEPCLUE_SQLITE_PATH="$trial/data/memory.db" KEEPCLUE_EMBEDDER=hash
  sh install.sh
  "$trial/local/bin/keepclue" version
  "$trial/local/bin/keepclue" stats
)
```

The default selection excludes `heavy` tests. Run a specific model test with
`uv run --extra dev pytest -m heavy tests/integration/test_pplx_embedder.py`.
This may download model weights. Retrieval evaluations under `tools/eval/` run
separately. Use an isolated copy for experiments involving existing memories.
