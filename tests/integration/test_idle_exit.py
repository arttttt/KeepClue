"""The shared service idle-exits once no connector is alive.

Drives the real boundary with short idle timings: a real service and real
connectors as subprocesses. Liveness is keyed to the connector's flock, which the
kernel frees on death — so these cover the live-keeps-alive, clean-release, and
SIGKILL (crash) paths end to end.
"""
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from tests.support.mcp_wire import service_env
from tests.support.stdio_agent import StdioAgent

_GRACE = "1"
_INTERVAL = "0.2"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _is_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _env(host: str, port: int, data_dir: Path) -> dict:
    return {
        **service_env(host, port, data_dir),
        "KEEPCLUE_IDLE_GRACE_SECONDS": _GRACE,
        "KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS": _INTERVAL,
    }


def _wait(predicate, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_exits_when_no_connector_ever_connects(tmp_path):
    """An orphan spawn that no connector uses exits after the grace period."""
    host, port = "127.0.0.1", _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-c", "from keepclue.adapters.mcp.service import main; main()"],
        env=_env(host, port, tmp_path / "data"),
    )
    try:
        assert _wait(lambda: proc.poll() is not None, timeout=8.0), "service did not idle-exit"
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_live_connector_keeps_service_then_exit_on_release(tmp_path):
    """An idle connector keeps the service up past grace; once it leaves, the service exits."""
    host, port = "127.0.0.1", _free_port()
    with StdioAgent(_env(host, port, tmp_path / "data")) as agent:
        agent.shake_hands()
        assert agent.request("tools/list")["result"]["tools"]
        # Past the grace period, but still up: a connector is alive.
        time.sleep(float(_GRACE) + 1.0)
        assert _is_listening(host, port)

    # The connector went away cleanly -> the sweep reaps its marker -> the service exits.
    assert _wait(lambda: not _is_listening(host, port), timeout=8.0), "service did not exit after release"


def test_sigkilled_connector_lets_service_exit(tmp_path):
    """The crash path: a SIGKILLed connector's flock is freed by the kernel, so
    the service it spawned idle-exits (no PID tracking, immune to PID reuse)."""
    host, port = "127.0.0.1", _free_port()
    with StdioAgent(_env(host, port, tmp_path / "data")) as agent:
        agent.shake_hands()
        assert agent.request("tools/list")["result"]["tools"]

        # Kill the connector outright — no clean unregister runs.
        agent.process.send_signal(signal.SIGKILL)
        agent.process.wait(timeout=5)
        assert _is_listening(host, port)  # the detached service survives its connector

    # It now sees no live connector -> exits.
    assert _wait(lambda: not _is_listening(host, port), timeout=8.0), "service did not idle-exit after crash"
