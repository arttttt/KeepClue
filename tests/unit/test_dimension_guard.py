"""verify_store_dimension: fail fast when the embedder and store dimensions disagree."""
from __future__ import annotations

import pytest

from keepclue.infrastructure.dimension_guard import verify_store_dimension


class _Queue:
    """A minimal EmbeddingQueue stand-in exposing only the dimension the guard reads."""

    def current_dim(self):
        return 1024


def test_raises_with_an_actionable_message_on_mismatch():
    with pytest.raises(ValueError) as excinfo:
        verify_store_dimension(_Queue(), 384)
    message = str(excinfo.value)
    assert "1024" in message and "384" in message  # both dimensions named
    assert "reindex" in message                     # and the fix is spelled out
