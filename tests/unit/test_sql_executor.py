"""What the SQL executors do with a busy database and a failed read, over a fake connection.

Transactions on a real database are covered in tests/integration/test_sql_executor_db.py.
"""
import sqlite3
from contextlib import contextmanager

import pytest

from keepclue.adapters.store.executors import SqlReadExecutor, SqlWriteExecutor
from keepclue.adapters.store.transaction import BusyRetry, SnapshotRead


class FakeConn:
    """Records executed SQL and tracks transaction state by the verbs it sees."""

    def __init__(self):
        self.calls: list[str] = []
        self.in_transaction = False

    def execute(self, sql, *params):
        self.calls.append(sql)
        self.in_transaction = sql.startswith("BEGIN")
        return self


class FakeConns:
    def __init__(self, conn: FakeConn):
        self._conn = conn

    @contextmanager
    def writer(self):
        yield self._conn

    def reader(self):
        return self._conn


class _Work:
    """Fails with ``message`` the first ``times`` times."""

    def __init__(self, message: str, times: int):
        self.runs = 0
        self._message, self._times = message, times

    def __call__(self, _conn):
        self.runs += 1
        if self.runs <= self._times:
            raise sqlite3.OperationalError(self._message)
        return "done"


def _write(conn, work, max_attempts=5):
    retry = BusyRetry(max_attempts=max_attempts, base_delay=0)
    return SqlWriteExecutor(FakeConns(conn), retry=retry).execute(work)


def test_write_takes_the_lock_at_once_and_returns_the_result():
    conn = FakeConn()
    assert _write(conn, lambda c: "ok") == "ok"
    assert conn.calls == ["BEGIN IMMEDIATE", "COMMIT"]


def test_write_retries_busy_then_succeeds():
    conn = FakeConn()
    work = _Work("database is locked", times=2)
    assert _write(conn, work) == "done"
    assert work.runs == 3
    # each failed attempt rolled back before the final commit
    assert conn.calls.count("ROLLBACK") == 2 and conn.calls[-1] == "COMMIT"


@pytest.mark.parametrize("message, runs", [
    ("no such table: memories", 1),  # not a matter of waiting
    ("database is locked", 3),
])
def test_write_gives_up(message, runs):
    work = _Work(message, times=100)
    with pytest.raises(sqlite3.OperationalError, match=message):
        _write(FakeConn(), work, max_attempts=3)
    assert work.runs == runs


def test_snapshot_read_rolls_back_on_error():
    conn = FakeConn()
    with pytest.raises(sqlite3.OperationalError):
        SqlReadExecutor(FakeConns(conn), strategy=SnapshotRead()).execute(_Work("x", times=1))
    assert conn.calls == ["BEGIN", "ROLLBACK"]
