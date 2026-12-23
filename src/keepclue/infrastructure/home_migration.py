"""One-time storage move, retried by every installer under its installation lock."""
from __future__ import annotations

import ctypes
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from keepclue.adapters.store.sqlite_vec_extension import load_sqlite_vec
from keepclue.infrastructure.paths import path_override, storage_root


def _exchange(old: Path, new: Path) -> None:
    """Exchange names atomically, including when a legacy writer still has SQLite open."""
    libc = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(old), os.fsencode(new)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(*paths, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, paths[0], -100, paths[1], 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError("Atomic directory exchange is unavailable on this system")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(old))


def _snapshot(database: Path, home: Path) -> None:
    """SQLite's online backup includes committed WAL pages. Never copy a moving WAL by hand."""
    if not database.exists():
        return
    deadline = time.monotonic() + 30

    def check_deadline(status: int, remaining: int, total: int) -> None:
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out backing up the old database")

    folder = Path(tempfile.mkdtemp(prefix=".keepclue-backup-", dir=home))
    destination = folder / "memory.db"
    try:
        with (
            closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(destination)) as copy,
        ):
            source.backup(copy, pages=512, progress=check_deadline)
            # The memories table's dimension constraint calls vec_length().
            load_sqlite_vec(copy)
            if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("The storage backup failed SQLite integrity_check")
    except BaseException:
        destination.unlink(missing_ok=True)
        folder.rmdir()
        raise
    print(f"KeepClue database backup: {destination}", file=sys.stderr)


def _identity(path: Path) -> str:
    info = path.lstat()
    return f"{info.st_dev}:{info.st_ino}"


def migrate_home(home: Path, install_root: Path) -> None:
    """Caller owns .install.lock. A pending journal identifies our directory across a crash."""
    old, new = home / ".mnemo", home / ".keepclue"
    journal = install_root / ".home-migration"
    if journal.exists():
        original = journal.read_text()
        if not new.is_symlink() and new.is_dir() and _identity(new) == original:
            if old.is_symlink() and old.readlink() == Path(new.name):
                journal.unlink()
                return
            raise ValueError(f"Unexpected legacy path after migration: {old}")
        if not old.is_dir() or old.is_symlink() or _identity(old) != original:
            raise ValueError("Storage changed during migration. Check both directories.")
        if new.is_symlink() and new.readlink() == Path(new.name):
            new.unlink()  # crash before exchange, take a fresh backup on retry

    if storage_root(home) != old:
        return
    original = _identity(old)
    default = old / "data/memory.db"
    data = Path(path_override("DATA_DIR") or old / "data")
    configured = Path(path_override("SQLITE_PATH") or data / "memory.db")
    # External stores are never moved. Also cover non-default files inside the tree.
    for database in dict.fromkeys((default, configured)):
        if database.resolve().is_relative_to(old.resolve()):
            _snapshot(database, home)
    # Write the identity before staging the self-link. Until the exchange the old
    # directory is untouched. Afterwards the same link resolves to the new directory.
    with tempfile.NamedTemporaryFile(mode="w", dir=install_root, delete=False) as stream:
        pending = Path(stream.name)
        stream.write(original)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(journal)
    # TODO(KeepClue): retire the ~/.mnemo alias after two transition releases.
    # Only remove a verified compatibility link, never an old user directory.
    new.symlink_to(new.name, target_is_directory=True)
    try:
        if _identity(old) != original:
            raise ValueError("Legacy directory changed during backup")
        _exchange(old, new)
    except OSError:
        if new.is_symlink() and new.readlink() == Path(new.name):
            new.unlink()
        raise
    if _identity(new) != original or not old.samefile(new):
        raise ValueError("Cannot verify the migrated storage directory")
    journal.unlink()
    print(f"Moved {old} to {new}. Existing clients can still use {old}.")
