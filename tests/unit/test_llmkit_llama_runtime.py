"""LlamaCppRuntime.unload always ends unloaded — even if the model's close() raises."""
from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

from llmkit.runtime.llama_cpp import GgufSource, LlamaCppRuntime


class _RaisingModel:
    def close(self) -> None:
        raise RuntimeError("native close blew up")


def test_unload_drops_the_handle_even_when_close_raises(caplog):
    runtime = LlamaCppRuntime(GgufSource(model="/nonexistent.gguf"))
    runtime._llama = _RaisingModel()

    with caplog.at_level(logging.WARNING, logger="llmkit.llama"):
        runtime.unload()  # must not raise

    assert runtime._llama is None  # always ends unloaded → a later load() re-initialises
    assert any("close() failed" in record.getMessage() for record in caplog.records)


def test_load_resolves_the_configured_revision(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.gguf").touch()
    captured = {}

    def resolve_snapshot(repo, **kwargs):
        captured.update(repo=repo, **kwargs)
        return str(snapshot)

    class FakeLlama:
        def __init__(self, **kwargs):
            captured["model_path"] = kwargs["model_path"]

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setattr("llmkit.runtime.hf_cache.resolve_snapshot", resolve_snapshot)

    runtime = LlamaCppRuntime(
        GgufSource(
            model="org/model",
            filename="*.gguf",
            revision="immutable-commit",
        )
    )
    runtime.load()

    assert captured["repo"] == "org/model"
    assert captured["revision"] == "immutable-commit"
    assert captured["model_path"] == str(snapshot / "model.gguf")


class _ChatModel:
    def create_chat_completion(self, **kwargs):
        self.asked = kwargs
        return {"choices": [{"message": {"content": "chat-answer"}}]}


def test_complete_applies_chat_template_and_sampling_when_chat_enabled():
    runtime = LlamaCppRuntime(
        GgufSource(model="/x.gguf", chat=True, temperature=1.0, top_p=0.95, top_k=64, min_p=0.0)
    )
    runtime._llama = model = _ChatModel()

    assert runtime.complete("hello", max_tokens=16) == "chat-answer"
    assert model.asked["messages"] == [{"role": "user", "content": "hello"}]
    assert (model.asked["temperature"], model.asked["top_p"], model.asked["top_k"]) == (1.0, 0.95, 64)
