"""The store is readable by its owner only, also when an earlier release created it."""
import pytest

from keepclue.infrastructure.private_files import private_directory, private_file


def _mode(path) -> int:
    return path.stat().st_mode & 0o777


def test_new_files_and_directories_are_private(tmp_path):
    private_directory(tmp_path / "a" / "data")
    private_file(tmp_path / "a" / "data" / "memory.db")
    assert _mode(tmp_path / "a" / "data") == 0o700
    assert _mode(tmp_path / "a" / "data" / "memory.db") == 0o600


def test_existing_ones_are_narrowed_and_keep_their_content(tmp_path):
    directory, file = tmp_path / "data", tmp_path / "data" / "memory.db"
    directory.mkdir(mode=0o755)
    file.write_bytes(b"memories")
    file.chmod(0o644)
    private_directory(directory)
    private_file(file)
    assert (_mode(directory), _mode(file)) == (0o700, 0o600)
    assert file.read_bytes() == b"memories"


def test_access_the_owner_gave_up_is_not_returned(tmp_path):
    file = tmp_path / "memory.db"
    file.write_bytes(b"")
    file.chmod(0o444)
    private_file(file)
    assert _mode(file) == 0o400


def test_a_volume_without_permissions_still_works(tmp_path, monkeypatch, caplog):
    directory = tmp_path / "data"
    directory.mkdir(mode=0o755)

    def refuse(*_args, **_kwargs):
        raise PermissionError("not supported")

    monkeypatch.setattr(type(directory), "chmod", refuse)
    private_directory(directory)
    assert "cannot restrict access" in caplog.text


def test_the_store_and_its_wal_are_private(tmp_path):
    pytest.importorskip("sqlite_vec")
    from tests.support.sqlite_store import opened_store

    with opened_store(tmp_path, 8, projects=("api",)):
        for name in ("memory.db", "memory.db-wal", "memory.db-shm"):
            assert _mode(tmp_path / name) == 0o600, name
