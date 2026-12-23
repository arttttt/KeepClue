"""Synthesized recall — a generator turns the grouped bundle into a query-focused summary."""
from __future__ import annotations

import pytest

pytest.importorskip("sqlite_vec")

from keepclue.adapters.embedding.hash_embedder import HashEmbedder
from keepclue.application.fusion.fuser import Fuser
from keepclue.application.recall.builder import build_recall_pipeline
from keepclue.application.recall.request import RecallRequest
from keepclue.domain.memory import Memory
from tests.support.sqlite_store import open_store


class _EchoGenerator:
    """A deterministic stand-in: asserts what it was asked, returns a fixed summary."""

    def generate(self, prompt, *, max_tokens):
        assert "auth jwt rotation" in prompt   # the gathered memory reached the prompt
        assert "Question: auth" in prompt      # and the query focused it
        assert max_tokens == 123
        return "  auth uses jwt rotation  "    # whitespace proves the stage strips it


def test_generator_fills_a_query_focused_summary_alongside_the_grouping(tmp_path):
    embedder = HashEmbedder()
    repo, _ = open_store(tmp_path, embedder.dim, projects=("api",))
    content = "auth jwt rotation"
    repo.add(Memory.create(content, type="decision", project="api"), embedder.encode(content))
    pipeline = build_recall_pipeline(
        repo, embedder, Fuser(), generator=_EchoGenerator(), max_tokens=123
    )
    bundle = pipeline.run(RecallRequest(project="api", query="auth"))

    assert bundle.summary == "auth uses jwt rotation"  # stripped
    assert bundle.total == 1  # the structured grouping is still present alongside the summary
