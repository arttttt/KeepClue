"""Service-side session provider: reads the session id supplied by the client.

In the shared service the session id is owned by the per-agent connector
(`keepclue-mcp`), which generates one id per run and sends it on every request
as MCP `_meta`. The MCP server binds that id for the duration of the tool call
(`bind_session`); this provider just reads the bound id — the service never invents
one. The binding is a context variable, so it follows the call onto the worker
thread that runs the tool. Liskov-substitutable behind SessionProvider; returns None
when no id was supplied (e.g. a client that connects directly).
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# The key keeps the old name: during an update a connector and a service of different
# versions talk to each other.
SESSION_META_KEY = "mnemo_session_id"

_current_session_id: ContextVar[str | None] = ContextVar("session_id", default=None)


@contextmanager
def bind_session(session_id: str | None) -> Iterator[None]:
    """Make ``session_id`` the current session for everything run inside the block."""
    token = _current_session_id.set(session_id)
    try:
        yield
    finally:
        _current_session_id.reset(token)


class MetaSessionProvider:
    def current_session_id(self) -> str | None:
        return _current_session_id.get()
