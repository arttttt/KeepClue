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
    ├── test_container.py              # composition root wires a working use case
    ├── test_cli.py                    # CLI commands end-to-end
    ├── test_mcp_server.py             # MCP tools registered + callable
    └── test_pplx_embedder.py          # real embedder (marked heavy)
```

## Principles

- **Fast & offline by default:** tests use the `hash` embedder; unit tests inject an in‑memory fake repository,
  integration tests run against a temp‑file SQLite store — no network, no heavy deps.
- **Heavy/networked tests are opt‑in:** real model integrations live behind `@pytest.mark.heavy` and
  are skipped unless explicitly requested.
- **Ports enable isolation:** because use cases depend on ports, unit tests inject fakes — no MCP/DB needed to test core logic.
- **One behavior per test;** integration tests assert the adapter honors its port contract.
- **Determinism:** the `hash` embedder is deterministic, so semantic‑ranking assertions are stable in CI.

## Running tests

Run the tests for the changed behavior locally. For example, to check the MCP boundary:

```bash
uv run --extra dev pytest tests/integration/test_mcp_server.py tests/integration/test_mcp_wire_contract.py
```

The [tests workflow](../.github/workflows/tests.yml) runs the default suite on pull
requests and pushes to `main`. Changes confined to Markdown, `docs/` and `LICENSE`
are skipped. A manual run is also available. Each job installs locked dependencies
with `uv sync --locked --extra dev` and runs `uv run pytest`.

| Runner | Managed Python versions |
|---|---|
| Ubuntu | 3.10, 3.13 |
| macOS | 3.13 |

The default selection excludes `heavy` tests. Run a specific model test with
`uv run --extra dev pytest -m heavy tests/integration/test_pplx_embedder.py`.
This may download model weights. Retrieval evaluations under `tools/eval/` run
separately. Use an isolated copy for experiments involving existing memories.
