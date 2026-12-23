"""The SQLite store is safe under concurrent readers and writers.

Validates the single-writer + per-thread-reader model at the adapter level (a
precursor to the full multi-agent service stress).
"""
import concurrent.futures as cf

from keepclue.adapters.embedding.hash_embedder import HashEmbedder
from keepclue.application.retrieval import Retrieval
from keepclue.application.search_criteria import SearchCriteria
from keepclue.domain.memory import Memory
from tests.support.sqlite_store import open_store

_ALL = SearchCriteria(scope="all")


def test_concurrent_writes_and_reads_lose_nothing(tmp_path):
    embedder = HashEmbedder()
    repo, _ = open_store(tmp_path, embedder.dim, projects=("api",))
    writers, per_writer = 8, 10

    def write(w):
        for i in range(per_writer):
            memory = Memory.create(f"note {w}-{i} redis cache", project="api")
            repo.add(memory, embedder.encode(memory.content))

    def read(_):
        # Runs alongside the writers; must not error (and never sees a torn DB).
        return repo.retrieve_channels(
            Retrieval(criteria=_ALL, limit=5, text="redis cache",
                      vector=embedder.encode("redis cache"))
        )

    with cf.ThreadPoolExecutor(max_workers=writers * 2) as pool:
        tasks = [pool.submit(write, w) for w in range(writers)]
        tasks += [pool.submit(read, r) for r in range(writers)]
        for task in cf.as_completed(tasks):
            task.result()  # re-raise any error from a worker

    assert len(repo.list_all()) == writers * per_writer  # zero lost writes
