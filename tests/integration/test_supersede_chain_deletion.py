"""Deletion keeps the supersede / topic_key chain consistent.

A topic_key chain is `v1 <- v2 <- v3` (v3 active, v1/v2 superseded): each successor
carries `supersedes = prior.id` (the chain's single encoding).

Deleting a member must not strand the chain: deleting the active head promotes the
prior to active, and deleting an interior node splices the pointer so nothing dangles.
"""
import sqlite3

import pytest

pytest.importorskip("sqlite_vec")

from keepclue.adapters.embedding.hash_embedder import HashEmbedder
from keepclue.domain.memory import Memory
from tests.support.sqlite_store import open_store

_TOPIC = "auth/model"
_PROJECT = "api"


@pytest.fixture
def repo(tmp_path):
    return open_store(tmp_path, HashEmbedder().dim, projects=(_PROJECT,))[0]


def _chain(repo, length):
    """v1 <- v2 <- ... as {number: id}, built the way the use case does it."""
    embedder = HashEmbedder()
    ids = {}
    for number in range(1, length + 1):
        memory = Memory.create(f"auth model v{number}", project=_PROJECT, topic_key=_TOPIC)
        if number == 1:
            repo.add(memory, embedder.encode(memory.content))
        else:
            memory.supersedes = ids[number - 1]
            repo.supersede(memory, embedder.encode(memory.content))
        ids[number] = memory.id
    return ids


@pytest.mark.parametrize("deleted, cascade, left", [
    # left: {survivor: what it supersedes}, for the chain 1 <- 2 <- 3 <- 4 <- 5
    ([5], False, {1: None, 2: 1, 3: 2, 4: 3}),        # the head: the one before takes over
    ([4, 5], False, {1: None, 2: 1, 3: 2}),           # the head and the one before it
    ([1], False, {2: None, 3: 2, 4: 3, 5: 4}),        # the root
    ([2, 3, 4], False, {1: None, 5: 1}),              # neighbours inside
    ([2, 4], False, {1: None, 3: 1, 5: 3}),           # every other one
    ([1, 2, 3, 4, 5], False, {}),
    ([5], True, {}),                                  # with everything older
    ([3], True, {4: None, 5: 4}),
    ([1], True, {2: None, 3: 2, 4: 3, 5: 4}),
    ([4, 2], True, {5: None}),                        # overlapping
])
def test_the_rest_of_the_chain_stays_linked_with_its_newest_active(repo, deleted, cascade, left):
    ids = _chain(repo, 5)
    options = {"cascade": True} if cascade else {}

    assert repo.delete([ids[n] for n in deleted], **options) == 5 - len(left)

    assert {m.id: m.supersedes for m in repo.list_all()} == {
        ids[n]: ids.get(older) for n, older in left.items()
    }
    active = repo.find_active_by_topic_key(_TOPIC, _PROJECT)
    assert (active and active.id) == (ids[max(left)] if left else None)


def test_cascade_delete_aborts_and_rolls_back_on_a_corrupt_cycle(repo, tmp_path):
    """`supersedes` has no foreign key. Were it ever corrupted into a cycle, the delete must
    neither spin nor remove half of the chain."""
    ids = _chain(repo, 3)
    conn = sqlite3.connect(str(tmp_path / "memory.db"))
    conn.execute("UPDATE memories SET supersedes = ? WHERE id = ?", (ids[3], ids[1]))
    conn.commit()
    conn.close()

    with pytest.raises(ValueError, match="cycle"):
        repo.delete([ids[3]], cascade=True)

    assert {m.id for m in repo.list_all()} == set(ids.values())
