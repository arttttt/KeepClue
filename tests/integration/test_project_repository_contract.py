"""The project registry in a real store; updating and listing are covered through the CLI."""
import pytest

pytest.importorskip("sqlite_vec")

from keepclue.adapters.store.sqlite_connections import SqliteConnections
from keepclue.adapters.store.sqlite_project_repository import SqliteProjectRepositoryImpl
from keepclue.domain.constants import GLOBAL_PROJECT
from keepclue.domain.project import Project


@pytest.fixture
def projects(tmp_path):
    registry = SqliteProjectRepositoryImpl(SqliteConnections(str(tmp_path / "memory.db")))
    for slug in ("first", "second"):
        registry.create(Project.create(slug))
    return registry


def test_the_global_project_exists_but_is_not_listed(projects):
    # Global memories refer to it, but it is not a project of the user's.
    assert projects.exists(GLOBAL_PROJECT) is True
    assert {p.slug for p in projects.list_all()} == {"first", "second"}


def test_delete_removes_the_row(projects):
    projects.delete("first")
    assert projects.exists("first") is False and projects.exists("second") is True


def test_delete_all_wipes_and_reseeds_the_global_sentinel(projects):
    projects.delete_all()

    assert projects.list_all() == []                # every real project gone
    assert projects.exists(GLOBAL_PROJECT) is True  # the sentinel is re-seeded, registry usable
