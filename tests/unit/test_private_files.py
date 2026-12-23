"""The store is readable by its owner only, also when an earlier release created it."""
import pytest

from keepclue.adapters.private_files import close_to_others, private_directory, private_file
from keepclue.infrastructure.config import Config


def _mode(path) -> int:
    return path.stat().st_mode & 0o777


def test_new_files_and_directories_are_private(tmp_path):
    private_directory(tmp_path / "a" / "data")
    private_file(tmp_path / "a" / "data" / "memory.db")
    assert _mode(tmp_path / "a" / "data") == 0o700
    assert _mode(tmp_path / "a" / "data" / "memory.db") == 0o600


def test_an_existing_file_is_closed_to_others_and_keeps_its_content(tmp_path):
    file = tmp_path / "memory.db"
    file.write_bytes(b"memories")
    file.chmod(0o644)
    private_file(file)
    assert _mode(file) == 0o600
    assert file.read_bytes() == b"memories"


def test_what_a_link_leads_to_keeps_its_access(tmp_path):
    shared, link, dangling = (tmp_path / name for name in ("shared.log", "a.log", "b.log"))
    shared.touch()
    shared.chmod(0o664)
    link.symlink_to(shared)
    dangling.symlink_to(tmp_path / "not-there-yet")
    private_file(link)
    private_file(dangling)
    assert _mode(shared) == 0o664


@pytest.mark.parametrize("name", [".keepclue", ".mnemo"])
def test_the_folder_of_an_earlier_release_is_closed_to_others(tmp_path, monkeypatch, name):
    home = tmp_path / name
    (home / "data").mkdir(parents=True)
    home.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    Config.from_env()
    assert _mode(home) == 0o700


@pytest.mark.parametrize("name", ["shared", ".keepclue"])
def test_a_folder_the_user_chose_keeps_its_access(tmp_path, monkeypatch, name):
    """It may be a volume or a project, with other things in and beside it."""
    parent, volume = tmp_path / name, tmp_path / name / "volume"
    volume.mkdir(parents=True)
    for folder in (parent, volume):
        folder.chmod(0o775)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(volume))
    Config.from_env()
    assert (_mode(parent), _mode(volume)) == (0o775, 0o775)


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
    close_to_others(directory)
    assert "cannot restrict access" in caplog.text


def test_the_store_and_its_wal_are_private(tmp_path):
    pytest.importorskip("sqlite_vec")
    from tests.support.sqlite_store import opened_store

    with opened_store(tmp_path, 8, projects=("api",)):
        for name in ("memory.db", "memory.db-wal", "memory.db-shm"):
            assert _mode(tmp_path / name) == 0o600, name


def test_a_wal_left_by_a_killed_process_is_closed_too(tmp_path):
    pytest.importorskip("sqlite_vec")
    from tests.support.sqlite_store import opened_store

    names = ("memory.db", "memory.db-wal", "memory.db-shm")
    with opened_store(tmp_path, 8, projects=("api",)):  # still open, so the files stay
        for name in names:
            (tmp_path / name).chmod(0o644)
        with opened_store(tmp_path, 8):
            assert [_mode(tmp_path / name) for name in names] == [0o600] * 3
