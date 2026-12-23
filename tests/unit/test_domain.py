import pytest

from keepclue.domain.hashing import content_hash
from keepclue.domain.memory import Memory


def test_content_hash_is_stable_under_normalization():
    assert content_hash("  Hello   World\n") == content_hash("hello world")


def test_create_rejects_empty_content():
    # Blank content otherwise hashes to the empty-string digest, collapsing every empty
    # memory store-wide into one "duplicate".
    for blank in ("", "\n\t "):
        with pytest.raises(ValueError):
            Memory.create(blank)
