"""What a stdio agent may rely on from the connector, message by message.

Runs the installed `keepclue-mcp` as a real process in front of a real service. The answers
of the tools themselves are pinned in test_mcp_wire_contract; this is about the connector's
own part: the protocol around them, and calls that overlap, are cancelled or are cut off.
"""
import sqlite3
import time
from contextlib import contextmanager

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from keepclue.adapters.embedding.hash_embedder import HashEmbedder
from tests.integration.conftest import SERVICE_CODE
from tests.support.mcp_wire import service_env
from tests.support.sqlite_store import opened_store
from tests.support.stdio_agent import LATEST_HANDSHAKE, MODERN, StdioAgent, envelope

_NOT_FOUND = -32601
_INVALID_PARAMS = {"code": -32602, "message": "Invalid request parameters", "data": ""}


@pytest.fixture
def agent(service, tmp_path):
    host, port = service
    with StdioAgent(service_env(host, port, tmp_path)) as running:
        yield running


@contextmanager
def _store_locked(tmp_path):
    """Hold the store's write lock, so a write stays unanswered until the block ends."""
    connection = sqlite3.connect(tmp_path / "memory.db", isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield
    finally:
        connection.close()


def _create_project(agent: StdioAgent, name: str, id: int) -> None:
    agent.send(id=id, method="tools/call", params={
        "name": "create_project", "arguments": {"name": name},
    })


def _project_names(agent: StdioAgent) -> set[str]:
    answer = agent.request("tools/call", {"name": "list_projects", "arguments": {}}, id=900)
    return {project["slug"] for project in answer["result"]["structuredContent"]["result"]}


def test_the_handshake_agrees_on_a_version_and_offers_only_tools(agent):
    for asked, agreed in (
        ("2024-11-05", "2024-11-05"),
        ("2025-03-26", "2025-03-26"),
        ("2025-06-18", "2025-06-18"),
        (LATEST_HANDSHAKE, LATEST_HANDSHAKE),
        ("1999-01-01", LATEST_HANDSHAKE),
        (MODERN, LATEST_HANDSHAKE),  # that protocol has no handshake to agree on it with
    ):
        result = agent.shake_hands(asked)
        assert result["protocolVersion"] == agreed, asked
        assert result["capabilities"] == {"tools": {"listChanged": False}}
        assert set(result) == {"protocolVersion", "capabilities", "serverInfo", "instructions"}

    # An agent that speaks both protocols may put the ``_meta`` of the one on the other.
    answer = agent.request("initialize", {
        "protocolVersion": LATEST_HANDSHAKE, "capabilities": {},
        "clientInfo": {"name": "test-agent", "version": "1"}, "_meta": envelope(MODERN),
    })
    assert answer["result"]["protocolVersion"] == LATEST_HANDSHAKE


def test_requests_the_connector_answers_itself(agent):
    agent.shake_hands()
    assert agent.request("ping")["result"] == {}
    for method in ("prompts/list", "resources/list", "server/discover", "no/such/method"):
        error = agent.request(method)["error"]
        assert error == {"code": _NOT_FOUND, "message": "Method not found", "data": method}


def test_invalid_parameters_are_refused(agent):
    agent.shake_hands()
    for method, params in (
        ("initialize", None),
        ("tools/call", None),
        ("tools/call", {"name": "search", "arguments": []}),
        ("tools/call", {"name": 7}),
        ("tools/list", {"cursor": 7}),
    ):
        assert agent.request(method, params)["error"] == _INVALID_PARAMS, (method, params)


def test_a_call_may_leave_its_arguments_out(agent):
    agent.shake_hands()
    for params in ({"name": "list_projects"}, {"name": "list_projects", "arguments": None}):
        assert agent.request("tools/call", params)["result"]["structuredContent"] == {"result": []}


def test_answers_carry_the_id_of_the_request_unchanged(agent):
    agent.shake_hands()
    for id in (0, 7, "7", "запрос"):
        agent.request("ping", id=id)  # request() compares the value and its type
        agent.request("tools/call", {"name": "list_projects", "arguments": {}}, id=id)


def test_lines_that_are_not_requests_are_skipped_in_silence(agent):
    agent.shake_hands()
    for line in (
        b"not json", b"", b"[]", b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]',
        b'{"jsonrpc":"2.0","id":null,"method":"ping"}',
        b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}',
        b'{"jsonrpc":"2.0","id":true,"method":"ping"}',
        b'{"id":1,"method":"ping"}',
        b'{"jsonrpc":"2.0","id":1,"method":"ping","params":[]}',
        b'{"jsonrpc":"2.0","method":"notifications/unknown"}',
        b'{"jsonrpc":"2.0","id":1,"result":{}}',
    ):
        agent.send_line(line)
    agent.request("ping", id="after")  # the first answer to arrive is this one


def test_text_reaches_the_store_and_returns_unchanged(agent):
    agent.shake_hands()
    description = 'Память агента — "кавычки", \\ и 🧠'
    created = agent.request("tools/call", {
        "name": "create_project", "arguments": {"name": "api", "description": description},
    })
    assert created["result"]["structuredContent"]["description"] == description


def test_a_broken_character_does_not_leave_the_request_unanswered(agent):
    agent.shake_hands()
    agent.send_line(
        b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"create_project",'
        b'"arguments":{"name":"api","description":"caf\xe9"}}}'
    )
    assert agent.receive()["result"]["structuredContent"]["description"] == "caf\ufffd"


def test_the_protocol_without_a_handshake(agent):
    discovered = agent.request("server/discover", {"_meta": envelope()})["result"]
    assert discovered["supportedVersions"] == [MODERN]
    assert discovered["capabilities"] == {"tools": {"listChanged": False}}
    assert discovered["resultType"] == "complete" and discovered["instructions"]

    listed = agent.request("tools/list", {"_meta": envelope()})["result"]
    assert listed["tools"] and listed["resultType"] == "complete"

    # It has no ping, and the connector must not claim a version it does not speak.
    assert agent.request("ping", {"_meta": envelope()})["error"]["code"] == _NOT_FOUND
    refused = agent.request("server/discover", {"_meta": envelope("2099-01-01")})["error"]
    assert refused["code"] == -32022
    assert refused["data"] == {"supported": [MODERN], "requested": "2099-01-01"}


def test_a_waiting_call_does_not_hold_up_other_requests(agent, tmp_path):
    agent.shake_hands()
    with _store_locked(tmp_path):
        _create_project(agent, "slow", id=1)
        time.sleep(0.5)  # let the call reach the service
        agent.request("ping", id=2)
    assert agent.receive()["id"] == 1


def test_a_cancelled_call_is_never_answered(agent, tmp_path):
    agent.shake_hands()
    with _store_locked(tmp_path):
        _create_project(agent, "cancelled", id=1)
        time.sleep(0.5)
        agent.send(method="notifications/cancelled", params={"requestId": 1})
        agent.request("ping", id=2)
    # Tools run one at a time, so this answer comes after the cancelled call has ended.
    # The write had already begun, and a write that has begun is completed.
    assert "cancelled" in _project_names(agent)


def test_closing_stdin_answers_calls_in_flight_and_ends_the_connector(agent, tmp_path):
    agent.shake_hands()
    with _store_locked(tmp_path):
        _create_project(agent, "cut-off", id=1)
        time.sleep(0.5)
        agent.close_stdin()
        assert agent.receive(timeout=5) == {
            "jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "Connection closed"},
        }
        assert agent.process.wait(timeout=5) == 0


@pytest.mark.parametrize("service_code", [
    "import mcp.server._streamable_http_modern as sdk; assert sdk._SSE_PING_INTERVAL == 15;"
    f"sdk._SSE_PING_INTERVAL = 0.2; {SERVICE_CODE}"
], ids=["0.2 s"])
def test_a_call_that_takes_longer_than_fifteen_seconds_is_answered(agent, tmp_path):
    """After 15 s without an answer the service switches to an event stream; here, sooner."""
    agent.shake_hands()
    with _store_locked(tmp_path):
        _create_project(agent, "patient", id=1)
        time.sleep(1.5)
    answer = agent.receive()
    assert answer["id"] == 1
    assert answer["result"]["structuredContent"]["slug"] == "patient"


def test_the_memories_of_one_agent_share_a_session_of_their_own(service, tmp_path):
    host, port = service
    for contents in (("one", "two"), ("three",)):
        with StdioAgent(service_env(host, port, tmp_path)) as agent:
            agent.shake_hands()
            if "one" in contents:
                _create_project(agent, "api", id=1)
                agent.receive()
            for content in contents:
                stored = agent.request("tools/call", {
                    "name": "remember", "arguments": {"content": content, "project": "api"},
                })
                assert stored["result"]["structuredContent"]["status"] == "created"

    with opened_store(tmp_path, HashEmbedder().dim) as (repo, _registry):
        session = {memory.content: memory.session_id for memory in repo.list_all()}
    assert session["one"] and session["three"]
    assert session["one"] == session["two"] != session["three"]


def test_connectors_that_start_together_share_one_service(free_tcp_port, tmp_path):
    data_dir = tmp_path / "data"
    env = {
        **service_env("127.0.0.1", free_tcp_port, data_dir),
        "KEEPCLUE_IDLE_GRACE_SECONDS": "0.5",
        "KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS": "0.1",
    }
    agents = [StdioAgent(env) for _ in range(5)]
    pid_file = tmp_path / "run" / "service.pid"
    try:
        for agent in agents:
            agent.__enter__()
        for agent in agents:
            agent.send(id=0, method="tools/list", params={"_meta": envelope()})
        for agent in agents:
            assert agent.receive()["result"]["tools"]
        log = (tmp_path / "run" / "service.log").read_text()
        assert log.count("Uvicorn running on") == 1 and "address already in use" not in log
        assert pid_file.exists()
    finally:
        for agent in agents:
            agent.__exit__()
    deadline = time.monotonic() + 15
    while pid_file.exists():  # the shared service leaves after the last connector
        assert time.monotonic() < deadline, "the service did not exit"
        time.sleep(0.1)
