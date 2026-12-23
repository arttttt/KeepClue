"""The SQL executors against a real SQLite database."""
import pytest

pytest.importorskip("sqlite_vec")

from keepclue.adapters.store.executors import SqlReadExecutor, SqlWriteExecutor
from keepclue.adapters.store.sqlite_connections import SqliteConnections
from keepclue.adapters.store.transaction import SnapshotRead


@pytest.fixture
def executors(tmp_path):
    """(read, write) over a database with one empty table ``t``."""
    conns = SqliteConnections(str(tmp_path / "x.db"))
    write = SqlWriteExecutor(conns)
    write.execute(lambda c: c.execute("CREATE TABLE t (x INTEGER)"))
    yield SqlReadExecutor(conns), write
    conns.close()


def _count(connection) -> int:
    return connection.execute("SELECT count(*) FROM t").fetchone()[0]


def _insert(connection) -> None:
    connection.execute("INSERT INTO t VALUES (1)")


def test_write_rollback_discards_partial_unit(executors):
    read, write = executors

    def bad(c):
        _insert(c)
        raise RuntimeError("boom after a write")

    with pytest.raises(RuntimeError):
        write.execute(bad)
    assert read.execute(_count) == 0


def test_a_snapshot_does_not_see_a_write_made_during_it(executors):
    """The two halves of a search must agree on what the store holds."""
    read, write = executors

    def count_twice(c):
        before = _count(c)
        write.execute(_insert)
        return before, _count(c)

    assert read.execute(count_twice, strategy=SnapshotRead()) == (0, 0)
    assert read.execute(_count) == 1  # the snapshot has ended
