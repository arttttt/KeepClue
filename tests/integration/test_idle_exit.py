"""The shared service stays while a connector lives, and leaves once none does.

A real service and a real connector. The service counts connectors by a file lock, which the
system frees even when a connector is killed; test_connector_contract covers one that leaves
in good order.
"""
import socket
import time

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from tests.support.mcp_wire import service_env
from tests.support.stdio_agent import StdioAgent

_GRACE = 1.0


def _is_listening(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_the_service_stays_for_an_idle_connector_and_leaves_after_it_is_killed(
    free_tcp_port, tmp_path
):
    env = {
        **service_env("127.0.0.1", free_tcp_port, tmp_path / "data"),
        "KEEPCLUE_IDLE_GRACE_SECONDS": str(_GRACE),
        "KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS": "0.2",
    }
    with StdioAgent(env) as agent:
        agent.shake_hands()
        assert agent.request("tools/list")["result"]["tools"]
        time.sleep(_GRACE + 1)
        assert _is_listening(free_tcp_port)
        agent.process.kill()
        agent.process.wait(timeout=5)

    deadline = time.monotonic() + 15
    while _is_listening(free_tcp_port):
        assert time.monotonic() < deadline, "the service did not exit"
        time.sleep(0.1)
