import pytest

from keepclue.domain.constants import GLOBAL_PROJECT
from keepclue.domain.hashing import content_hash, normalize
from keepclue.domain.memory import Memory
from keepclue.domain.memory_type import MemoryType
from keepclue.domain.scope import Scope


def test_normalize_collapses_whitespace_and_lowercases():
    assert normalize("  Hello   World\n") == "hello world"


def test_content_hash_is_stable_under_normalization():
    assert content_hash("Hello   World") == content_hash("hello world")


def test_create_defaults_to_working_notes_and_active():
    memory = Memory.create("a note")
    assert memory.type is MemoryType.WORKING_NOTES
    assert memory.scope is Scope.PROJECT
    assert memory.status == "active"
    assert memory.hash == content_hash("a note")


def test_global_scope_forces_global_project():
    memory = Memory.create("a rule", type="rule", scope="global", project="ignored")
    assert memory.scope is Scope.GLOBAL
    assert memory.project == GLOBAL_PROJECT


def test_mark_superseded():
    memory = Memory.create("x")
    memory.mark_superseded()
    assert memory.status == "superseded"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_create_rejects_empty_content(blank):
    # Blank content otherwise hashes to the empty-string digest, collapsing every empty
    # memory store-wide into one "duplicate". The create factory enforces the invariant.
    with pytest.raises(ValueError):
        Memory.create(blank)
