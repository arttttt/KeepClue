"""OnnxEmbedder — masked mean-pool + normalize; count_tokens is tokenizer-only (no session)."""
from __future__ import annotations

import numpy as np
import pytest

from llmkit.capabilities.onnx_embedder import OnnxEmbedder
from llmkit.lifecycle.manager import ResidencyManager
from llmkit.lifecycle.residency import Resident
from llmkit.ports.tokenizer import Encoding
from llmkit.runtime.onnx_encoder import EncoderOutput


class _FakeEncoderRuntime:
    def __init__(self, output=None, mask=None) -> None:
        self._output = output
        self._mask = mask
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def run(self, encodings):
        assert self.loaded  # the manager must have loaded it before the call
        return EncoderOutput(output=self._output, attention_mask=self._mask)


class _FakeTokenizer:
    def count(self, text):
        return len(text.split())

    def encode_batch(self, inputs):
        return [Encoding(ids=[1], attention_mask=[1], type_ids=[0]) for _ in inputs]


def _embedder(runtime, tokenizer=None) -> OnnxEmbedder:
    return OnnxEmbedder(
        ResidencyManager(lambda: runtime, Resident()), tokenizer or _FakeTokenizer(),
        dim=3, max_input=512,
    )


def test_the_vector_is_the_mean_of_the_tokens_without_padding_normalized():
    # two tokens and one of padding (mask 0): mean [3,4,0], divided by its length 5
    output = np.array([[[6.0, 0.0, 0.0], [0.0, 8.0, 0.0], [99.0, 99.0, 99.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.int64)

    vector = _embedder(_FakeEncoderRuntime(output, mask)).encode("x")

    assert vector == pytest.approx([0.6, 0.8, 0.0])


def test_count_tokens_uses_the_tokenizer_without_loading_the_model():
    runtime = _FakeEncoderRuntime()
    embedder = _embedder(runtime)

    assert embedder.count_tokens("a b c") == 3
    assert not runtime.loaded  # tokenizer-only: the heavy session is never loaded or leased
