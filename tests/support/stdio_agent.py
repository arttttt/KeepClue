"""A bare stdio MCP agent: JSON lines to and from a real connector process.

The SDK's own client hides what the connector contract is about: the exact messages, their
order, malformed lines, and what happens when a pipe closes with calls still running.
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading

from tests.support.mcp_wire import CONNECTOR

LATEST_HANDSHAKE = "2025-11-25"
MODERN = "2026-07-28"
_META = "io.modelcontextprotocol/"


def envelope(version: str = MODERN) -> dict:
    """The ``_meta`` that marks a request of a protocol without a handshake."""
    return {f"{_META}protocolVersion": version, f"{_META}clientCapabilities": {}}


class StdioAgent:
    """Starts the connector on entry; on exit closes its stdin and makes sure it is gone."""

    def __init__(self, env: dict, *, command: str = CONNECTOR, cwd=None) -> None:
        self._command = command
        self._env = env
        self._cwd = cwd
        self._lines: queue.Queue[bytes] = queue.Queue()

    def __enter__(self) -> StdioAgent:
        self.process = subprocess.Popen(
            [self._command], env=self._env, cwd=self._cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close_stdin()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)

    def _read(self) -> None:
        for line in self.process.stdout:
            self._lines.put(line)

    def send_line(self, line: bytes) -> None:
        self.process.stdin.write(line + b"\n")
        self.process.stdin.flush()

    def send(self, **message) -> None:
        self.send_line(json.dumps({"jsonrpc": "2.0", **message}).encode())

    def receive(self, timeout: float = 30) -> dict:
        """The next message from the connector, whichever request it answers."""
        return json.loads(self._lines.get(timeout=timeout))

    def request(self, method: str, params: dict | None = None, id: int | str = 1) -> dict:
        """Send one request and return its answer; nothing else may be in flight."""
        self.send(id=id, method=method, **({} if params is None else {"params": params}))
        answer = self.receive()
        assert answer["id"] == id and type(answer["id"]) is type(id), answer
        return answer

    def shake_hands(self, version: str = LATEST_HANDSHAKE) -> dict:
        answer = self.request("initialize", {
            "protocolVersion": version, "capabilities": {},
            "clientInfo": {"name": "test-agent", "version": "1"},
        }, id=0)
        self.send(method="notifications/initialized")
        return answer["result"]

    def close_stdin(self) -> None:
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass  # the connector is already gone
