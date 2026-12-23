"""The boundary KeepClue puts around every MCP tool call (KeepClueMCPServer.call_tool)."""
import logging
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

import anyio
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from keepclue.adapters.mcp.tool_boundary import KeepClueMCPServer
from keepclue.adapters.session.meta_session_provider import SESSION_META_KEY, MetaSessionProvider

_NO_SESSION = "<no session>"


class _Occupancy:
    """How many tool bodies run at once (tools run on worker threads)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def __enter__(self):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def __exit__(self, *exc):
        with self._lock:
            self.active -= 1


def _server(occupancy: _Occupancy | None = None, entered: list | None = None) -> KeepClueMCPServer:
    server = KeepClueMCPServer("boundary-test")
    provider = MetaSessionProvider()
    occupancy = occupancy or _Occupancy()
    entered = entered if entered is not None else []

    @server.tool()
    def whoami() -> str:  # sync, so the SDK runs it on a worker thread
        return provider.current_session_id() or _NO_SESSION

    @server.tool()
    def crash() -> str:
        raise RuntimeError("disk on fire")

    @server.tool()
    def slow() -> str:
        with occupancy:
            time.sleep(0.1)
        return "done"

    @server.tool()
    def record(tag: int) -> str:
        entered.append(tag)
        return str(tag)

    return server


def _run_guarded(scenario, timeout: float = 10.0):
    """Run an async ``scenario`` on its own thread under a watchdog. A call slot that blocks
    the event loop itself cannot be interrupted by any deadline inside that loop; this
    turns such a hang into a failed test instead of a stuck suite."""
    outcome = {}

    def target():
        try:
            outcome["value"] = anyio.run(scenario)
        except BaseException as exc:  # handed back to the test thread below
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        pytest.fail(f"the event loop was still blocked after {timeout}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _request(server, meta) -> Context:
    """A Context for a call that arrived as a request carrying ``meta`` as its `_meta`."""
    return Context(request_context=SimpleNamespace(meta=meta), mcp_server=server)


def _answer(result):
    """A str-returning tool's answer: structured {"result": ...} only, no text copy."""
    assert result.content == []
    return result.structured_content["result"]


def test_the_session_sent_with_the_request_is_bound_for_the_call_only():
    server = _server()

    async def call_then_read_after():
        result = await server.call_tool("whoami", {}, _request(server, {SESSION_META_KEY: "s-1"}))
        return _answer(result), MetaSessionProvider().current_session_id()

    during, after = anyio.run(call_then_read_after)
    assert during == "s-1"  # visible to the tool on its worker thread
    assert after is None  # unbound once the call returns


def test_a_crash_reaches_the_caller_with_its_message_and_is_logged(caplog):
    server = _server()

    with caplog.at_level(logging.INFO, logger="keepclue.mcp"):
        with pytest.raises(ToolError, match=r"^Error executing tool crash: disk on fire$"):
            anyio.run(server.call_tool, "crash", {}, None)

    (record,) = [r for r in caplog.records if r.name == "keepclue.mcp"]
    assert record.levelno == logging.INFO
    assert isinstance(record.exc_info[1], RuntimeError)  # the traceback of the real cause


def test_concurrent_calls_run_one_at_a_time():
    """Calls from several agents arrive concurrently; their tool bodies must never overlap."""
    occupancy = _Occupancy()
    server = _server(occupancy)

    async def three_at_once():
        async with anyio.create_task_group() as group:
            for _ in range(3):
                group.start_soon(server.call_tool, "slow", {}, None)

    _run_guarded(three_at_once)
    assert occupancy.peak == 1


def test_waiting_calls_run_in_arrival_order():
    entered = []
    server = _server(entered=entered)

    async def queue_three_behind_a_slow_call():
        async with anyio.create_task_group() as group:
            group.start_soon(server.call_tool, "slow", {}, None)
            await anyio.sleep(0.02)  # the slow call holds the slot
            for tag in (1, 2, 3):
                group.start_soon(server.call_tool, "record", {"tag": tag}, None)
                await anyio.sleep(0.005)  # arrive strictly in this order

    _run_guarded(queue_three_behind_a_slow_call)
    assert entered == [1, 2, 3]


def test_the_server_stays_responsive_while_calls_wait():
    """One call runs, another waits for its turn — and requests that need no call slot (here,
    listing the tools) are still answered meanwhile: the waiting does not block the loop."""
    server = _server()
    running, listed = threading.Event(), threading.Event()

    @server.tool()
    def held() -> str:
        running.set()
        return "listed meanwhile" if listed.wait(5) else "nothing was answered"

    async def list_tools_while_a_call_waits():
        outcome = []

        async def hold():
            outcome.append(_answer(await server.call_tool("held", {}, None)))

        async with anyio.create_task_group() as group:
            group.start_soon(hold)
            while not running.is_set():
                await anyio.sleep(0.001)
            group.start_soon(server.call_tool, "whoami", {}, None)  # waits for its turn
            await anyio.sleep(0.01)
            assert await server.list_tools()
            listed.set()
        return outcome

    assert _run_guarded(list_tools_while_a_call_waits) == ["listed meanwhile"]
