"""Async embed worker pool, exercised against the real (thread-safe) SQLite store."""
import sqlite3
import threading
import time

import pytest

from keepclue.adapters.embedding.async_embedding_scheduler import AsyncEmbeddingScheduler
from keepclue.adapters.embedding.hash_embedder import HashEmbedder
from keepclue.domain.memory import Memory
from tests.support.sqlite_store import open_store


def _repo(tmp_path):
    # "api" registered so the pending writes satisfy the memories.project FK.
    repo, _ = open_store(tmp_path, HashEmbedder().dim, projects=("api",))
    return repo


def _wait(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not predicate():
        time.sleep(0.01)
    return predicate()


def _pending(repo, content):
    memory = Memory.create(content, project="api")
    repo.add(memory)  # pending, no vector
    return memory


@pytest.fixture
def short_retry_backoff(monkeypatch) -> float:
    monkeypatch.setattr(
        "keepclue.adapters.embedding.async_embedding_scheduler._RETRY_BACKOFF_BASE", 0.05
    )
    return 0.05


class _FlakyStore:
    """Wraps a real store and raises a store error on a chosen method — once (a transient
    blip) or always (a persistent fault) — then delegates. Proves the background loops
    survive a store fault instead of dying silently."""

    def __init__(self, inner, method, *, always=False):
        self._inner = inner
        self._method = method
        self._always = always
        self._raised = False

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name != self._method or (self._raised and not self._always):
            return attr

        def fail(*args, **kwargs):
            self._raised = True
            raise sqlite3.OperationalError("database is locked")

        return fail


def test_worker_embeds_scheduled_memory(tmp_path):
    """The worker sleeps when it has nothing to do, so a new memory must wake it."""
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), repo)
    asleep = threading.Event()
    wait = scheduler._cond.wait

    def tell_then_wait(timeout=None):
        asleep.set()  # under the lock schedule() needs, so its wake-up cannot come too early
        return wait(timeout)

    scheduler._cond.wait = tell_then_wait
    scheduler.start()
    try:
        assert asleep.wait(3.0)
        memory = _pending(repo, "redis cache eviction")
        scheduler.schedule(memory.id)
        assert _wait(lambda: repo.has_vector(memory.id))
        assert repo.pending_count() == 0
    finally:
        scheduler.stop()


def test_recovery_embeds_preexisting_pending_on_start(tmp_path):
    # Pending rows already in the DB (a crash mid-embed, or a migration) get embedded
    # with no explicit schedule() — the workers' first pass drains them. Recovery is free.
    repo = _repo(tmp_path)
    a, b = _pending(repo, "alpha"), _pending(repo, "beta")
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), repo)
    scheduler.start()
    try:
        assert _wait(lambda: repo.has_vector(a.id) and repo.has_vector(b.id))
    finally:
        scheduler.stop()


def test_backpressure_embeds_inline_at_cap(tmp_path):
    # queue_max=0 → a write always sees the backlog "full" and embeds synchronously,
    # on the caller's thread, without any worker. The queue can never grow unbounded.
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), repo, queue_max=0)
    memory = _pending(repo, "embed me inline")
    scheduler.schedule(memory.id)  # no workers started — must embed here
    assert repo.has_vector(memory.id) is True


def test_drain_waits_for_all_pending(tmp_path):
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), repo, workers=2)
    scheduler.start()
    try:
        ids = [_pending(repo, f"note {i}").id for i in range(8)]
        for memory_id in ids:
            scheduler.schedule(memory_id)
        scheduler.drain(timeout=3.0)
        assert repo.pending_count() == 0
        assert all(repo.has_vector(memory_id) for memory_id in ids)
    finally:
        scheduler.stop()


def test_transient_failure_is_retried(tmp_path, short_retry_backoff):
    class FlakyEmbedder(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def encode(self, text):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient")
            return super().encode(text)

    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(FlakyEmbedder(), repo, max_retries=3)
    scheduler.start()
    try:
        memory = _pending(repo, "retry me")
        scheduler.schedule(memory.id)
        assert _wait(lambda: repo.has_vector(memory.id))
    finally:
        scheduler.stop()


def test_a_permanent_failure_is_given_up_after_spaced_retries(tmp_path, short_retry_backoff):
    """A model that always fails must not keep a worker busy: each retry waits longer, and
    after the last one the memory is left to the word search."""
    class Broken(HashEmbedder):
        tried_at: list[float] = []

        def encode(self, text):
            self.tried_at.append(time.monotonic())
            raise RuntimeError("always fails")

    embedder = Broken()
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(embedder, repo, max_retries=3)
    scheduler.start()
    try:
        memory = _pending(repo, "doomed note")
        scheduler.schedule(memory.id)
        scheduler.drain(timeout=8.0)  # waits for the retries
        assert repo.has_vector(memory.id) is False and repo.pending_count() == 1
        first, second, third = embedder.tried_at
        assert second - first >= short_retry_backoff
        assert third - second >= 2 * short_retry_backoff
    finally:
        scheduler.stop()


def test_worker_survives_a_store_error_during_embed_and_keeps_going(tmp_path, monkeypatch):
    # A store op in _embed_one (here set_vector) raising once must NOT kill the worker: it
    # backs off, the item stays pending, and the next pass embeds it.
    monkeypatch.setattr(
        "keepclue.adapters.embedding.async_embedding_scheduler._STORE_ERROR_BACKOFF", 0.01
    )
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), _FlakyStore(repo, "set_vector"))
    scheduler.start()
    try:
        memory = _pending(repo, "survive a store write error")
        scheduler.schedule(memory.id)
        assert _wait(lambda: repo.has_vector(memory.id))  # embedded despite the one-time fault
        assert scheduler._threads[0].is_alive()           # the worker did not die
    finally:
        scheduler.stop()


def test_worker_survives_a_store_error_during_claim_and_keeps_going(tmp_path, monkeypatch):
    # A store read in the claim scan (next_unembedded) raising once must NOT kill the worker.
    monkeypatch.setattr(
        "keepclue.adapters.embedding.async_embedding_scheduler._STORE_ERROR_BACKOFF", 0.01
    )
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(HashEmbedder(), _FlakyStore(repo, "next_unembedded"))
    scheduler.start()
    try:
        memory = _pending(repo, "survive a store read error")
        scheduler.schedule(memory.id)
        assert _wait(lambda: repo.has_vector(memory.id))
        assert scheduler._threads[0].is_alive()
    finally:
        scheduler.stop()


def test_drain_returns_by_deadline_under_a_persistent_store_error(tmp_path):
    # If the claim scan keeps failing, drain must still return by its deadline — so an
    # idle-exit tears the process down — instead of raising out of the idle-monitor thread.
    repo = _repo(tmp_path)
    scheduler = AsyncEmbeddingScheduler(
        HashEmbedder(), _FlakyStore(repo, "next_unembedded", always=True)
    )
    start = time.monotonic()
    scheduler.drain(timeout=0.2)  # no workers started; must not raise or hang
    assert time.monotonic() - start < 2.0
