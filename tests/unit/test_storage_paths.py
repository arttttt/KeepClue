import pytest

from keepclue.infrastructure.config import Config
from keepclue.infrastructure.paths import storage_root


def test_select_existing_store_without_creating_a_second_one(tmp_path):
    old, new = tmp_path / ".mnemo", tmp_path / ".keepclue"
    assert storage_root(tmp_path) == new
    old.mkdir()
    assert storage_root(tmp_path) == old
    assert not new.exists()
    old.rename(new)
    old.symlink_to(new.name)
    assert storage_root(tmp_path) == new


def test_external_paths_and_current_settings_take_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("MNEMO_DATA_DIR", raising=False)
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("KEEPCLUE_PORT", "4555")
    monkeypatch.setenv("MNEMO_PORT", "1234")
    monkeypatch.setenv("MNEMO_SQLITE_PATH", str(tmp_path / "elsewhere.db"))
    monkeypatch.setenv("MNEMO_MODELS_DIR", str(tmp_path / "cache"))
    config = Config.from_env()
    assert config.data_dir == str(tmp_path / "custom")
    assert config.sqlite_path == str(tmp_path / "elsewhere.db")
    assert config.models_dir == str(tmp_path / "cache")
    assert config.port == 4555
    monkeypatch.setenv("KEEPCLUE_PORT", "bad")
    with pytest.raises(ValueError, match="KEEPCLUE_PORT"):
        Config.from_env()


def test_legacy_settings_still_work_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMO_EMBEDDER", "hash")
    monkeypatch.setenv("MNEMO_PORT", "1234")
    config = Config.from_env()
    assert (config.data_dir, config.embedder, config.port) == (
        str(tmp_path / "data"), "hash", 1234,
    )
    monkeypatch.setenv("MNEMO_PORT", "bad")
    with pytest.raises(ValueError, match="MNEMO_PORT"):  # the name the user has set
        Config.from_env()


def test_refuse_ambiguous_database_before_creating_data_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KEEPCLUE_SQLITE_PATH", str(tmp_path / "a"))
    monkeypatch.setenv("MNEMO_SQLITE_PATH", str(tmp_path / "b"))
    with pytest.raises(ValueError, match="Conflicting"):
        Config.from_env()
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("kind", ["file", "directory", "broken-link", "foreign-link"])
def test_conflicting_storage_is_never_merged(tmp_path, kind):
    old, new = tmp_path / ".mnemo", tmp_path / ".keepclue"
    old.mkdir()
    if kind == "file":
        new.touch()
    elif kind == "directory":
        new.mkdir()
    else:
        new.symlink_to(tmp_path / "missing" if kind == "broken-link" else old)
    with pytest.raises(ValueError):
        storage_root(tmp_path)
