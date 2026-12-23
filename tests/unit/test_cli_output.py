"""What the CLI prints for a person, where it decides something about the data.

The plain wording and the JSON form are covered through the real commands in
tests/integration/test_cli.py.
"""
from __future__ import annotations

from types import SimpleNamespace

from keepclue.adapters.cli import output


def _hit(**overrides):
    base = dict(
        id="ea8abf22089543053ce9ec37e5acfcf618713238",
        type="decision",
        content="MCP agent surface — behavior via params, not a tool per type/op.",
        created_at="2026-06-25T20:58:47.906469+00:00",
        topic_key="api/surface",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_render_json_keeps_non_ascii_unescaped(capsys):
    output.render({"q": "auth поток"}, "", as_json=True)
    assert "поток" in capsys.readouterr().out  # ensure_ascii=False


def test_format_hits_falls_back_to_a_short_id_when_no_topic_key():
    rendered = output.format_hits([_hit(topic_key=None)])
    assert "id:ea8abf220895" in rendered            # 12-char prefix, the only handle
    assert "ea8abf22089543053" not in rendered      # not the full 40-char id


def test_format_hits_collapses_whitespace_and_elides_long_content():
    long = "word " * 60  # ~300 chars after collapse, well over the snippet width
    rendered = output.format_hits([_hit(content="alpha\n\n   beta\t" + long)])
    snippet = rendered.splitlines()[-1].strip()
    assert snippet.startswith("alpha beta word")  # newlines/tabs collapsed to single spaces
    assert snippet.endswith("…")                  # elided
    assert len(snippet) <= output._SNIPPET_WIDTH


def test_format_remember_shows_what_a_supersede_replaced():
    result = SimpleNamespace(
        id="new456", status="superseded", replaced=SimpleNamespace(id="old123", chars=1840)
    )
    assert output.format_remember(result) == "superseded — new456 (replaced old123, 1840 chars)"


def test_format_get_omits_absent_optional_fields_and_marks_no_topic_key():
    created_at = "2026-06-25T10:00:00+00:00"
    rendered = output.format_get(SimpleNamespace(
        id="head01", type="decision", scope="global", project=None, content="the body",
        related_files=[], created_at=created_at, topic_key=None, status="active",
        supersedes=None, chain_total=1,
        chain=[SimpleNamespace(id="head01", status="active", created_at=created_at)],
    ))
    assert "(no topic_key)" in rendered
    assert "supersedes:" not in rendered
    assert "files:" not in rendered
    assert "project:" not in rendered


def test_format_recall_shows_the_summary_and_its_sources():
    rendered = output.format_recall({
        "project": "keepclue",
        "query": "auth",
        "total": 2,
        "summary": "Auth uses JWT with refresh rotation.",
        "sources": [{"id": "m1", "type": "decision"}, {"id": "m2", "type": "learning"}],
    })
    assert "Auth uses JWT with refresh rotation." in rendered
    assert "[decision] m1" in rendered and "[learning] m2" in rendered
