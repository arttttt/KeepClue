import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from keepclue.infrastructure import home_migration as migration
from keepclue.infrastructure.config import Config
from tools.bundle.activate import check_storage


@pytest.fixture
def layout(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "SQLITE_PATH", "MODELS_DIR"):
        monkeypatch.delenv(f"MNEMO_{name}", raising=False)
        monkeypatch.delenv(f"KEEPCLUE_{name}", raising=False)
    legacy = tmp_path / ".mnemo"
    (legacy / "data").mkdir(parents=True)
    root = tmp_path / ".local/share/mnemo"
    root.mkdir(parents=True)
    return legacy, tmp_path / ".keepclue", root


def test_move_with_active_writer_and_committed_wal_pages(layout):
    old, new, root = layout
    for name in ("models", "backups", "run"):
        (old / name).mkdir()
        (old / name / "example").write_text(name)
    model = (old / "models/example").stat()
    db = Path("data/memory.db")
    with closing(sqlite3.connect(old / db)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY)")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("INSERT INTO notes VALUES(1)")
        writer.commit()
        writer.execute("INSERT INTO notes VALUES(2)")
        migration.migrate_home(old.parent, root)
        assert old.is_symlink() and new.is_dir()
        for suffix in ("", "-wal", "-shm"):
            assert (old / f"{db}{suffix}").samefile(new / f"{db}{suffix}")
        with closing(sqlite3.connect(new / db, timeout=0.1)) as reader:
            assert reader.execute("SELECT * FROM notes").fetchall() == [(1,)]
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                reader.execute("INSERT INTO notes VALUES(3)")
            writer.commit()
            reader.execute("INSERT INTO notes VALUES(3)")
            reader.commit()
            assert writer.execute("SELECT * FROM notes").fetchall() == [(1,), (2,), (3,)]
    migration.migrate_home(old.parent, root)
    backup, = old.parent.glob(".keepclue-backup-*/memory.db")
    with closing(sqlite3.connect(backup)) as copy:
        assert copy.execute("SELECT * FROM notes").fetchall() == [(1,)]
    assert os.path.samestat(model, (new / "models/example").stat())
    assert (new / "backups/example").read_text() == "backups"
    assert (new / "run/example").read_text() == "run"


@pytest.mark.parametrize("after_swap", [False, True])
def test_retry_an_interrupted_exchange(layout, monkeypatch, after_swap):
    old, new, root = layout
    exchange = migration._exchange

    def interrupt(a, b):
        if after_swap:
            exchange(a, b)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(migration, "_exchange", interrupt)
        with pytest.raises(KeyboardInterrupt):
            migration.migrate_home(old.parent, root)
    assert (old / "data").is_dir()
    migration.migrate_home(old.parent, root)
    assert old.is_symlink() and new.samefile(old)
    assert not (root / ".home-migration").exists()


def test_unsupported_filesystem_keeps_legacy_store(layout, monkeypatch):
    old, new, root = layout

    def unsupported(*args):
        raise OSError("no exchange")

    monkeypatch.setattr(migration, "_exchange", unsupported)
    with pytest.raises(OSError, match="no exchange"):
        migration.migrate_home(old.parent, root)
    assert not new.is_symlink() and not new.exists()
    assert old.is_dir() and not old.is_symlink()


def test_corrupt_database_aborts_before_move(layout):
    old, new, root = layout
    db = old / "data/memory.db"
    db.write_bytes(b"invalid sqlite data")
    with pytest.raises(sqlite3.DatabaseError):
        migration.migrate_home(old.parent, root)
    assert not new.exists() and not new.is_symlink()
    assert db.read_bytes() == b"invalid sqlite data"


def test_default_config_follows_migration_and_new_installs_use_keepclue(layout, monkeypatch):
    old, new, root = layout
    monkeypatch.setattr(Path, "home", lambda: old.parent)
    assert Config.from_env().data_dir == str(old / "data")
    migration.migrate_home(old.parent, root)
    assert Config.from_env().sqlite_path == str(new / "data/memory.db")
    assert Config.from_env().models_dir == str(new / "models")

    fresh = old.parent / "fresh"
    monkeypatch.setattr(Path, "home", lambda: fresh)
    assert Config.from_env().data_dir == str(fresh / ".keepclue/data")
    assert not (fresh / ".mnemo").exists()


def test_snapshot_covers_a_custom_database_in_the_legacy_directory(layout, monkeypatch):
    old, new, root = layout
    custom = old / "notes.sqlite"
    with closing(sqlite3.connect(custom)) as db:
        db.execute("CREATE TABLE notes (id INTEGER)")
    monkeypatch.setenv("MNEMO_SQLITE_PATH", str(custom))
    migration.migrate_home(old.parent, root)
    backup, = old.parent.glob(".keepclue-backup-*/memory.db")
    with closing(sqlite3.connect(backup)) as copy:
        assert copy.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)
    assert custom.samefile(new / "notes.sqlite")


def test_custom_prefix_only_migrates_an_update_using_home_storage(layout, monkeypatch):
    old, new, _ = layout
    root = old.parent / "custom/share/mnemo"
    root.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: old.parent)
    check_storage(root, updating=False)
    assert not new.exists()
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(old.parent / "external"))
    check_storage(root, updating=True)
    assert not new.exists()
    monkeypatch.delenv("KEEPCLUE_DATA_DIR")
    check_storage(root, updating=True)
    assert old.is_symlink() and new.samefile(old)
