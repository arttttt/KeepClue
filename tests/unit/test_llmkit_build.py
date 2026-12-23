"""build_* wires a capability from one config; construction is lazy, so nothing is loaded."""
from __future__ import annotations

from llmkit.build import build_embedder, build_generator, build_reranker
from llmkit.capabilities.llama_cpp_generator import LlamaCppGenerator
from llmkit.capabilities.llama_cpp_reranker import LlamaCppReranker
from llmkit.config import ModelConfig
from llmkit.lifecycle.residency import Resident
from llmkit.runtime.llama_cpp import GgufSource
from llmkit.runtime.onnx_encoder import OnnxSource


def test_a_gguf_source_is_run_with_llama_cpp():
    config = ModelConfig(source=GgufSource(model="some/repo"))
    assert isinstance(build_reranker(config), LlamaCppReranker)
    assert isinstance(build_generator(config), LlamaCppGenerator)


def test_build_embedder_sizes_the_pool():
    embedder = build_embedder(
        ModelConfig(source=OnnxSource(repo="some/repo"), residency=Resident(), pool_size=4),
        dim=8,
    )
    assert embedder._manager._size == 4  # KEEPCLUE_EMBED_WORKERS flows through to the pool size
