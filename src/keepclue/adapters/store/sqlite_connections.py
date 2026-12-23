"""SQLite connection management: one serialized writer + per-thread readers.

A pure RESOURCE: it owns connections, the writer lock and shutdown — nothing
else. Driving transactions (BEGIN/COMMIT/ROLLBACK, retry, read snapshots) is the
SQL executors' job; every connection is opened in manual mode
(``isolation_level=None``) so the executors, and only they, control transaction
boundaries — there is no implicit-transaction "legacy" mode anywhere.

SQLite in WAL mode allows a single writer and many concurrent readers. So all
writes share one writer connection guarded by a lock (serializing them before
they reach SQLite, avoiding SQLITE_BUSY), while each thread gets its own reader
connection — readers never block one another or the writer.
"""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from keepclue.adapters.private_files import close_file_to_others, private_file
from keepclue.adapters.store.sqlite_vec_extension import load_sqlite_vec


class SqliteConnections:
    def __init__(self, path: str) -> None:
        database = Path(path).expanduser()
        database.parent.mkdir(parents=True, exist_ok=True)
        private_file(database)
        # SQLite creates these with the access of the database, but goes on using the ones a
        # killed process has left, and memories are in them too.
        for suffix in ("-wal", "-shm"):
            close_file_to_others(database.with_name(database.name + suffix))
        self._path = path
        self._write_lock = threading.Lock()
        self._writer = self._open()
        self._reader_local = threading.local()
        # Per-thread readers live in thread-local storage, which can't be enumerated;
        # keep a flat registry too so close() can release every one (and its -wal/-shm).
        self._readers: list[sqlite3.Connection] = []
        self._readers_lock = threading.Lock()

    @contextmanager
    def writer(self) -> Iterator[sqlite3.Connection]:
        """The single writer connection, held under a lock for the call."""
        with self._write_lock:
            yield self._writer

    def reader(self) -> sqlite3.Connection:
        """A read connection private to the calling thread (WAL → concurrent)."""
        conn = getattr(self._reader_local, "conn", None)
        if conn is None:
            conn = self._open()
            self._reader_local.conn = conn
            with self._readers_lock:
                self._readers.append(conn)
        return conn

    def close(self) -> None:
        """Close the writer and every reader connection. Closing the writer lets SQLite
        checkpoint and drop the -wal/-shm sidecars. Call on a clean shutdown; after it
        the instance must not be used again."""
        with self._write_lock:
            self._writer.close()
        with self._readers_lock:
            for conn in self._readers:
                conn.close()
            self._readers.clear()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, check_same_thread=False)
        # Manual mode: never auto-open a transaction. The executors own every
        # BEGIN/COMMIT, so this connection just runs whatever they drive on it.
        conn.isolation_level = None
        conn.row_factory = sqlite3.Row
        load_sqlite_vec(conn)
        for pragma in (
            "journal_mode=WAL",
            "synchronous=NORMAL",
            "busy_timeout=5000",
            "foreign_keys=ON",
        ):
            conn.execute(f"PRAGMA {pragma}")
        return conn
