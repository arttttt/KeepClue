"""The tools over a real store, called in-process.

What a client receives is pinned in test_mcp_wire_contract, tool definitions included; the
rules behind the refusals are tested with the use cases.
"""
import asyncio

import pytest

pytest.importorskip("mcp")
pytest.importorskip("sqlite_vec")

from keepclue.adapters.mcp.server import build_mcp
from keepclue.application.fusion.fuser import Fuser
from keepclue.application.use_cases.recall_project import RecallProjectUseCaseImpl
from keepclue.domain.memory_type import MemoryType
from keepclue.infrastructure.composition import build_container
from keepclue.infrastructure.config import Config


class _StubGenerator:
    """Stands in for the recall model, which is too heavy for a test."""

    def generate(self, prompt, *, max_tokens):
        assert "jwt refresh rotation" in prompt  # the gathered memory reached the prompt
        return "auth uses jwt refresh rotation"


def _server(tmp_path):
    container = build_container(Config(
        data_dir=str(tmp_path),
        embedder="hash",
        reranker="off",  # the default is a model to download
        sqlite_path=str(tmp_path / "memory.db"),
    ))
    container.recall = RecallProjectUseCaseImpl(
        container.repository, container.embedder, Fuser(),
        reranker=None, generator=_StubGenerator(),
        rerank_top_k=20, generator_max_tokens=128,
    )
    return build_mcp(container)


@pytest.fixture
def mcp(tmp_path):
    server = _server(tmp_path)
    _call(server, "create_project", {"name": "api"})
    return server


def _tools(mcp):
    return {tool.name: tool for tool in asyncio.run(mcp.list_tools())}


def _call(mcp, name, args):
    """A tool's answer as the agent receives it: structured content only, a list tool's
    items unwrapped from its {"result": [...]}."""
    result = asyncio.run(mcp.call_tool(name, args))
    assert result.content == []  # no text copy of the structured answer
    payload = result.structured_content
    return payload["result"] if set(payload) == {"result"} else payload


def test_optional_params_expose_concrete_types(mcp):
    # Optional[...] would render as anyOf[T, null] (some MCP clients show that as
    # "unknown"); every parameter must expose a concrete type or enum instead.
    for name, tool in _tools(mcp).items():
        for pname, pschema in (tool.input_schema.get("properties") or {}).items():
            assert "anyOf" not in pschema, f"{name}.{pname} uses anyOf"
            assert "type" in pschema or "enum" in pschema, f"{name}.{pname} lacks a type"


def test_remember_states_the_size_caps_it_enforces(mcp):
    """An agent reads the cap before it writes, not from a rejection: the content field
    names the caps remember enforces — the largest per-type cap and the rule's."""
    content = _tools(mcp)["remember"].input_schema["properties"]["content"]["description"]
    largest = max(member.max_tokens for member in MemoryType)

    assert f"At most {largest} tokens, {MemoryType.RULE.max_tokens} for a rule" in content


def test_remember_search_and_delete_roundtrip(mcp):
    stored = _call(mcp, "remember", {"content": "jwt refresh rotation", "type": "decision",
                                     "project": "api", "topic_key": "auth/jwt"})

    (found,) = _call(mcp, "search", {"query": "jwt rotation", "project": "api"})
    assert (found["id"], found["topic_key"]) == (stored["id"], "auth/jwt")

    assert _call(mcp, "delete", {"ids": [stored["id"]]})["deleted"] == 1
    assert _call(mcp, "search", {"query": "jwt rotation", "project": "api"}) == []


def test_remember_names_the_record_a_supersede_replaced(mcp):
    """Only a supersede carries `replaced`; other answers have no such key at all."""
    full = "auth: jwt access tokens, refresh rotation, httpOnly cookies"

    first = _call(mcp, "remember", {"content": full, "project": "api", "topic_key": "auth/jwt"})
    duplicate = _call(mcp, "remember", {"content": full, "project": "api", "topic_key": "auth/jwt"})
    delta = _call(mcp, "remember", {"content": "ttl 30 min", "project": "api", "topic_key": "auth/jwt"})

    assert set(first) == {"id", "status"} and first["status"] == "created"
    assert set(duplicate) == {"id", "status"} and duplicate["status"] == "duplicate"
    assert delta["status"] == "superseded"
    assert delta["replaced"] == {"id": first["id"], "chars": len(full)}


def test_recall_synthesizes_a_grounded_answer(mcp):
    remembered = _call(mcp, "remember", {"content": "jwt refresh rotation", "type": "decision", "project": "api"})

    # force=True acknowledges that the answer is written by a model and may be wrong
    result = _call(mcp, "recall", {"query": "auth", "project": "api", "force": True})

    assert result["project"] == "api"
    assert result["summary"] == "auth uses jwt refresh rotation"  # the synthesized answer
    # the supporting memory comes back only as a light reference — id + type, never its content
    assert result["sources"] == [{"id": remembered["id"], "type": "decision"}]
    assert "sections" not in result  # full memory content is not dumped to the caller


def test_delete_cascade_removes_the_whole_supersede_lineage(mcp):
    """An agent cannot do this by id: search and browse show only the newest version."""
    for version in ("auth v1", "auth v2", "auth v3"):
        head = _call(mcp, "remember", {"content": version, "project": "api", "topic_key": "auth/model"})

    assert len(_call(mcp, "search", {"query": "auth", "project": "api"})) == 1
    assert _call(mcp, "delete", {"ids": [head["id"]], "cascade": True})["deleted"] == 3
    assert _call(mcp, "search", {"query": "auth", "project": "api"}) == []


def test_update_and_list_projects(mcp):
    _call(mcp, "create_project", {"name": "svc"})

    updated = _call(mcp, "update_project", {"name": "api", "description": "the API"})
    assert updated["description"] == "the API"

    listed = {p["slug"] for p in _call(mcp, "list_projects", {})}
    assert listed == {"api", "svc"}  # __global__ excluded


def test_browse_lists_memories_without_a_query(mcp):
    a = _call(mcp, "remember", {"content": "alpha", "type": "decision", "project": "api"})
    b = _call(mcp, "remember", {"content": "beta", "project": "api"})

    hits = _call(mcp, "browse", {"project": "api"})
    created = [hit["created_at"] for hit in hits]
    assert created == sorted(created, reverse=True)  # newest first
    assert {hit["id"] for hit in hits} == {a["id"], b["id"]}
    assert all("topic_key" in hit and hit["status"] == "active" for hit in hits)


def test_get_dereferences_by_topic_key_with_its_chain(mcp):
    old = _call(mcp, "remember", {"content": "auth v1", "project": "api", "topic_key": "auth/model"})
    head = _call(mcp, "remember", {"content": "auth v2", "project": "api", "topic_key": "auth/model"})

    result = _call(mcp, "get", {"topic_key": "auth/model", "project": "api"})
    assert result["id"] == head["id"] and result["content"] == "auth v2"
    assert result["status"] == "active" and result["topic_key"] == "auth/model"
    assert [e["status"] for e in result["chain"]] == ["active", "superseded"]
    assert result["chain_total"] == 2

    assert _call(mcp, "get", {"id": old["id"]})["content"] == "auth v1"


def _store_rows(db_path) -> dict:
    """Every row of every table — FTS and vector tables included — to compare a store
    before and after a call."""
    import sqlite3

    import sqlite_vec

    connection = sqlite3.connect(db_path)
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        tables = [name for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )]
        return {table: sorted(map(repr, connection.execute(f'SELECT * FROM "{table}"')))
                for table in tables}
    finally:
        connection.close()


def test_a_reading_tool_leaves_the_store_unchanged(mcp, tmp_path):
    """A tool declared read-only is run without the user's approval and alongside other
    calls, so it must not change the store at all."""
    reads = {
        "search": {"query": "jwt rotation", "project": "api"},
        "browse": {"project": "api"},
        "get": {"topic_key": "auth/jwt", "project": "api"},
        "recall": {"query": "auth", "project": "api", "force": True},
        "list_projects": {},
    }
    declared = {name for name, tool in _tools(mcp).items() if tool.annotations.read_only_hint}
    assert set(reads) == declared

    for content in ("jwt refresh rotation", "jwt refresh rotation, every 15 minutes"):
        _call(mcp, "remember", {"content": content, "project": "api", "topic_key": "auth/jwt"})
    before = _store_rows(tmp_path / "memory.db")
    for name, args in reads.items():
        assert _call(mcp, name, args)  # the call did read something
        assert _store_rows(tmp_path / "memory.db") == before, name
