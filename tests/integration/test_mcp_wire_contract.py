"""What an agent sees on the MCP wire — pinned, so an SDK upgrade cannot change it silently.

Every assertion is on the JSON a client receives (see ``tests.support.mcp_wire.wire``),
over the real boundaries: a streamable-http client against `keepclue-service`, and a stdio
client through the `keepclue-mcp` connector in front of it.
"""
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from tests.support.mcp_wire import connector_params, over_http, through_connector, wire

_GOLDEN_TOOLS = Path(__file__).parent / "golden" / "mcp_tools.json"
_DEFINITION_KEYS = ("name", "description", "inputSchema", "outputSchema", "annotations", "_meta")

# Failing calls whose message keepclue writes. The agent reads it after the prefix
# "Error executing tool <name>: "; the envelope and the prefix are pinned exactly, the
# message only by a phrase that identifies it — its wording belongs to the code that
# raises it and is checked there. (The near-match case needs a registered "api" project.)
_TOOL_FAILURES = [
    ("search", {"query": "x"}, "scope='project' needs a project to scope to"),
    ("search", {"query": "x", "project": "ap"}, "unknown project 'ap'"),
    ("recall", {"query": "x", "project": "api"}, "call recall again with force=true"),
    ("create_project", {"name": "Bad Slug"}, "invalid project slug 'Bad Slug'"),
]
# Failures whose message the SDK writes: pinned exactly.
_UNKNOWN_TOOL = ("nope_tool", {}, "Unknown tool: nope_tool")
# An argument the tool's schema rejects. pydantic writes the message, and its tail links
# to a docs URL that embeds the pydantic version, so only the stable head is pinned.
_BAD_ARGUMENT = ("search", {"query": "x", "scope": "nope", "project": "api"})
_BAD_ARGUMENT_HEAD = (
    "Error executing tool search: 1 validation error for searchArguments\nscope\n"
    "  Input should be 'project', 'global' or 'all' [type=literal_error, "
    "input_value='nope', input_type=str]"
)


def _url(host: str, port: int) -> str:
    return f"http://{host}:{port}/mcp"


def _run(fn, *args):
    """Run one client flow; a transport that hangs fails the test instead of the suite."""
    import anyio

    async def bounded():
        with anyio.fail_after(60):
            return await fn(*args)

    return anyio.run(bounded)


def _definitions(listed) -> dict:
    """Each tool's definition as sent. Descriptions are compared verbatim: the server
    strips a docstring's indentation itself, so the text is the same on every Python."""
    definitions = {}
    for tool in wire(listed)["tools"]:
        definitions[tool["name"]] = {key: tool[key] for key in _DEFINITION_KEYS if key in tool}
    return definitions


def test_tool_definitions_match_the_pinned_contract(service, tmp_path):
    """Names, descriptions, input/output schemas, annotations and _meta of every tool, as
    listed over HTTP and through the connector. Regenerate deliberately with
    UPDATE_GOLDEN=1."""
    host, port = service
    served = _definitions(_run(over_http, _url(host, port), lambda s: s.list_tools()))
    relayed = _definitions(_run(through_connector, host, port, tmp_path, lambda s: s.list_tools()))

    if os.environ.get("UPDATE_GOLDEN") == "1":
        _GOLDEN_TOOLS.write_text(
            json.dumps(served, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    assert served == json.loads(_GOLDEN_TOOLS.read_text(encoding="utf-8"))
    assert relayed == served  # the connector lists exactly what the service serves


def test_clients_on_the_2026_protocol_are_served_the_same(service, tmp_path):
    """The other tests use the earlier handshake. A client that negotiates the 2026-07-28
    protocol gets the same tools and instructions, and can read a failed call."""
    from mcp import Client

    from keepclue.adapters.mcp.instructions import SERVER_INSTRUCTIONS

    host, port = service

    async def seen_by(target):
        async with Client(target) as client:
            listed = _definitions(await client.list_tools())
            failed = wire(await client.call_tool("search", {"query": "x"}))
            return client.protocol_version, client.instructions, listed, failed

    for target in (_url(host, port), connector_params(host, port, tmp_path)):
        protocol, instructions, listed, failed = _run(seen_by, target)
        assert (protocol, instructions) == ("2026-07-28", SERVER_INSTRUCTIONS), target
        assert listed == json.loads(_GOLDEN_TOOLS.read_text(encoding="utf-8")), target
        assert failed["isError"] is True and "structuredContent" not in failed
        (block,) = failed["content"]
        assert block["type"] == "text"
        assert block["text"].startswith(
            "Error executing tool search: scope='project' needs a project to scope to"
        )


def _success(result: dict) -> dict:
    """A successful result without its isError flag: a server may send it as false or leave
    it out, and absent means false."""
    assert result.get("isError", False) is False, result.get("content", [])[:1]
    return {key: value for key, value in result.items() if key != "isError"}


def _structured(result: dict):
    """A successful result: structured content only, with no text copy of it."""
    body = _success(result)
    assert set(body) == {"content", "structuredContent"} and body["content"] == [], body
    return body["structuredContent"]


def test_successful_results_carry_only_structured_content(service, tmp_path):
    """Object, list and empty-list results as the service serves them — and relayed
    unchanged by the connector."""
    host, port = service

    async def write(session):
        created = await session.call_tool("create_project", {"name": "api"})
        await session.call_tool(
            "remember", {"content": "jwt refresh rotation", "project": "api", "topic_key": "auth/jwt"}
        )
        return wire(created)

    async def reads(session):
        calls = [
            ("get", {"topic_key": "auth/jwt", "project": "api"}),
            ("search", {"query": "jwt", "project": "api"}),
            ("search", {"query": "nothing here", "scope": "global"}),
        ]
        return [wire(await session.call_tool(name, args)) for name, args in calls]

    created = _run(over_http, _url(host, port), write)
    served = _run(over_http, _url(host, port), reads)
    relayed = _run(through_connector, host, port, tmp_path, reads)
    record, hits, empty = served

    assert _structured(created)["slug"] == "api"
    assert _structured(record)["topic_key"] == "auth/jwt"

    # A list result: the items as {"result": [...]}.
    items = _structured(hits)["result"]
    assert [item["content"] for item in items] == ["jwt refresh rotation"]

    assert _structured(empty) == {"result": []}

    assert relayed == served  # the connector relays successful results unchanged


def test_every_answer_matches_the_schema_its_tool_publishes(service, tmp_path):
    """MCP clients built on the TypeScript SDK (Kimi Code, OpenCode) check each structured
    answer against the outputSchema the tool listed, and fail the call on a mismatch. Every
    tool but recall (it needs a model) is called through the connector and checked the same way."""
    from jsonschema import validate

    host, port = service

    async def every_tool(session):
        schemas = {tool.name: wire(tool)["outputSchema"] for tool in (await session.list_tools()).tools}
        calls = [
            ("create_project", {"name": "api"}),
            ("update_project", {"name": "api", "description": "the API"}),
            ("remember", {"content": "jwt v1", "project": "api", "topic_key": "auth/jwt"}),
            ("remember", {"content": "jwt v2", "project": "api", "topic_key": "auth/jwt"}),
            ("search", {"query": "jwt", "project": "api"}),
            ("browse", {"project": "api"}),
            ("get", {"topic_key": "auth/jwt", "project": "api"}),
            ("list_projects", {}),
            ("create_project", {"name": "doomed"}),
            ("delete_project", {"name": "doomed"}),
        ]
        answers = [(name, wire(await session.call_tool(name, args))) for name, args in calls]
        head = _structured(answers[3][1])["id"]
        answers.append(("delete", wire(await session.call_tool("delete", {"ids": [head]}))))
        return schemas, answers

    schemas, answers = _run(through_connector, host, port, tmp_path, every_tool)

    assert set(schemas) - {name for name, _ in answers} == {"recall"}
    assert all(schemas.values())  # every tool publishes an outputSchema
    for name, result in answers:
        validate(_structured(result), schemas[name])


async def _introduction(session) -> tuple:
    return session.server_info.name, session.server_info.version, session.instructions


def test_the_handshake_names_keepclue_and_says_when_to_use_it(service, tmp_path):
    """The connector answers the handshake itself, so it must introduce KeepClue as the
    service does. Clients that load tools on demand show the model the instructions first."""
    from keepclue.adapters.mcp.instructions import SERVER_INSTRUCTIONS
    from keepclue.infrastructure.package_version import installed_version

    host, port = service
    expected = ("keepclue", installed_version(), SERVER_INSTRUCTIONS)
    assert _run(over_http, _url(host, port), _introduction) == expected
    assert _run(through_connector, host, port, tmp_path, _introduction) == expected


def test_tool_failures_reach_the_agent_as_readable_errors(service, tmp_path):
    """A failing call is a tool result the agent can read — isError plus the exact message —
    whether it comes straight from the service or through the connector."""
    host, port = service
    _run(over_http, _url(host, port), lambda s: s.call_tool("create_project", {"name": "api"}))

    async def failing_calls(session):
        calls = [(name, args) for name, args, _ in _TOOL_FAILURES]
        calls += [_UNKNOWN_TOOL[:2], _BAD_ARGUMENT]
        return [wire(await session.call_tool(name, args)) for name, args in calls]

    served = _run(over_http, _url(host, port), failing_calls)
    relayed = _run(through_connector, host, port, tmp_path, failing_calls)

    for (name, args, phrase), result in zip(_TOOL_FAILURES, served):
        assert set(result) == {"content", "isError"} and result["isError"] is True, (name, args)
        (block,) = result["content"]
        prefix = f"Error executing tool {name}: "
        assert block["type"] == "text" and block["text"].startswith(prefix), (name, args)
        assert phrase in block["text"][len(prefix):], (name, args)
    unknown_tool = served[len(_TOOL_FAILURES)]
    assert unknown_tool == {"content": [{"type": "text", "text": _UNKNOWN_TOOL[2]}], "isError": True}
    bad_argument = served[-1]
    assert set(bad_argument) == {"content", "isError"} and bad_argument["isError"] is True
    (block,) = bad_argument["content"]
    assert block["type"] == "text" and block["text"].startswith(_BAD_ARGUMENT_HEAD)
    assert relayed == served  # the connector relays every failure verbatim
