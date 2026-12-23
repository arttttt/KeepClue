#!/usr/bin/env bash
# KeepClue dev helper. Run it from the repo:  ./dev.sh  -> shows a menu.
set -euo pipefail

cd "$(dirname "$0")"

VENV=".venv"
storage="$HOME/.keepclue"
if [[ ! -e "$storage" && -d "$HOME/.mnemo" ]]; then storage="$HOME/.mnemo"; fi
DATA_DIR="${KEEPCLUE_DATA_DIR:-${MNEMO_DATA_DIR:-$storage/data}}"

require_uv() {
  command -v uv >/dev/null 2>&1 || {
    echo "error: 'uv' not found — install it: https://docs.astral.sh/uv/" >&2
    exit 1
  }
}

cmd_install() {
  require_uv
  uv venv
  uv pip install -e ".[dev]"
  cmd_connector
  echo
  echo "Installed (editable: default runtime + dev)."
}

cmd_update() {
  # Re-sync the environment to the current checkout (you manage git/branches yourself),
  # then stop the shared service so it respawns on demand with the new code.
  require_uv
  uv pip install -e ".[dev]"
  cmd_connector
  cmd_stop
}

cmd_connector() {
  # Runs after the Python install: replacing an older one removes the commands it had.
  command -v cargo >/dev/null 2>&1 || {
    echo "error: 'cargo' not found — install Rust: https://rustup.rs/" >&2
    return 1
  }
  cargo build --release --locked --manifest-path connector/Cargo.toml \
    --target-dir connector/target || return 1
  # Removed first, so that connectors already running keep the file they started from.
  rm -f "$VENV/bin/keepclue-mcp" "$VENV/bin/mnemo-mcp"
  cp connector/target/release/keepclue-mcp "$VENV/bin/keepclue-mcp"
  ln -s keepclue-mcp "$VENV/bin/mnemo-mcp"
}

cmd_test() {
  require_uv
  # The tests run the program in .venv, which may be older than its source.
  cmd_connector || return 1
  uv run pytest "$@"
}

cmd_test_heavy() {
  require_uv
  uv run pytest -m heavy
}

cmd_demo() {
  require_uv
  # subshell so the demo env does not leak into the menu session
  (
    tmp="$(mktemp -d)"
    unset MNEMO_SQLITE_PATH MNEMO_DATA_DIR MNEMO_MODELS_DIR
    export KEEPCLUE_EMBEDDER=hash KEEPCLUE_DATA_DIR="$tmp/data"
    export KEEPCLUE_SQLITE_PATH="$tmp/data/memory.db" KEEPCLUE_MODELS_DIR="$tmp/models"
    echo "--- store ---"
    uv run keepclue create-project demo
    uv run keepclue store "Use JWT with refresh rotation; httpOnly cookies" --type decision --project demo
    uv run keepclue store "Always confirm destructive DB operations" --type rule --scope global
    echo "--- search (project + global) ---"
    uv run keepclue search "destructive operations" --project demo
    echo "--- stats ---"
    uv run keepclue stats
    rm -rf "$tmp"
  )
}

cmd_mcp() {
  echo "Add KeepClue to Claude Code (runs in this checkout's venv):"
  echo
  echo "  claude mcp add --scope user mnemo -- uv run --directory \"$(pwd)\" keepclue-mcp"
}

cmd_stop() {
  pid_file="$(dirname "$DATA_DIR")/run/service.pid"
  if [ -f "$pid_file" ] && kill "$(cat "$pid_file")" 2>/dev/null; then
    echo "Stopped keepclue-service (pid $(cat "$pid_file"))."
    rm -f "$pid_file"
  else
    echo "No running keepclue-service."
  fi
}

cmd_clean() {
  rm -rf "$VENV" build dist connector/target .pytest_cache ./*.egg-info src/*.egg-info
  find . -type d -name __pycache__ -prune -exec rm -rf {} +
  echo "Removed venv, caches and build artifacts."
}

cmd_purge_data() {
  read -r -p "Delete ALL memory data in '$DATA_DIR' ? [y/N] " ans
  case "$ans" in
    y | Y) rm -rf "$DATA_DIR" && echo "Deleted $DATA_DIR" ;;
    *) echo "Cancelled." ;;
  esac
}

print_menu() {
  cat <<EOF

  KeepClue dev helper
  ----------------
  1) install        create .venv + editable install (dev + embed)
  2) update         reinstall deps, rebuild connector, stop service (no git, no tests)
  3) test           run the test suite (offline)
  4) test (heavy)   real-embedder tests (downloads model)
  5) demo           quick offline CLI demo
  6) mcp            print the Claude Code MCP add command
  7) stop           stop the running KeepClue service
  8) clean          remove .venv, caches, build artifacts
  9) purge-data     delete memory data ($DATA_DIR)  [destructive]
  10) connector     build the connector and put it into .venv
  0) quit
EOF
}

dispatch() {
  case "$1" in
    1 | install) cmd_install ;;
    2 | update) cmd_update ;;
    3 | test) shift || true; cmd_test "$@" ;;
    4 | test-heavy) cmd_test_heavy ;;
    5 | demo) cmd_demo ;;
    6 | mcp) cmd_mcp ;;
    7 | stop) cmd_stop ;;
    8 | clean) cmd_clean ;;
    9 | purge-data | purge_data) cmd_purge_data ;;
    10 | connector) cmd_connector ;;
    *) echo "invalid choice: $1" >&2; return 1 ;;
  esac
}

# Escape hatch for scripting/CI:  ./dev.sh test -m heavy
if [ "$#" -gt 0 ]; then
  dispatch "$@"
  exit $?
fi

# Default: interactive menu
while true; do
  print_menu
  read -r -p "> " choice || break
  case "$choice" in
    0 | q | quit | exit) break ;;
    "") continue ;;
  esac
  set +e
  dispatch "$choice"
  set -e
  echo
done
