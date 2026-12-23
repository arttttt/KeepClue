"""Shared fixtures for integration tests that drive the running shared service."""
import socket
import subprocess
import sys
import time

import pytest

from tests.support.mcp_wire import service_env


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def free_tcp_port() -> int:
    return free_port()


def _wait_until_listening(proc, host: str, port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited early with code {proc.returncode}")
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"service did not start on {host}:{port}")


SERVICE_CODE = "from keepclue.adapters.mcp.service import main; main()"


@pytest.fixture
def service_code() -> str:
    """What the process of ``service`` runs; a test may put something before it."""
    return SERVICE_CODE


@pytest.fixture
def service(tmp_path, service_code):
    """A running `keepclue-service` (offline: memory store + hash embedder).

    Yields ``(host, port)``.
    """
    pytest.importorskip("mcp")
    pytest.importorskip("uvicorn")
    pytest.importorskip("sqlite_vec")
    host, port = "127.0.0.1", free_port()
    proc = subprocess.Popen(
        [sys.executable, "-c", service_code],
        env=service_env(host, port, tmp_path),
    )
    try:
        _wait_until_listening(proc, host, port)
        yield host, port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
