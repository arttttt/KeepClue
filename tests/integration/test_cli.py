"""The `keepclue` commands on a real store: the JSON that scripts parse (--json), the text a
person reads, and mistakes answered with a message instead of a traceback."""
import json
from importlib.metadata import version as package_version

import pytest

testing = pytest.importorskip("typer.testing")
pytest.importorskip("sqlite_vec")

from keepclue.adapters.cli import app as cli_app
from tests.support.sqlite_store import open_store


class _Cli:
    def invoke(self, *args, input=None):
        return testing.CliRunner().invoke(cli_app.app, list(args), input=input)

    def text(self, *args, input=None) -> str:
        result = self.invoke(*args, input=input)
        assert result.exit_code == 0, result.output
        return result.stdout

    def json(self, *args):
        return json.loads(self.text(*args, "--json"))

    def fails(self, *args) -> str:
        result = self.invoke(*args)
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        return result.output


@pytest.fixture
def new_cli(tmp_path, monkeypatch):
    """Commands on a data folder that holds nothing yet, with no model to download."""
    monkeypatch.setenv("KEEPCLUE_EMBEDDER", "hash")
    monkeypatch.setenv("KEEPCLUE_RERANKER", "off")
    monkeypatch.setenv("KEEPCLUE_GENERATOR", "off")
    monkeypatch.setenv("KEEPCLUE_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(tmp_path))
    return _Cli()


@pytest.fixture
def cli(new_cli):
    """The same with the projects ``api`` and ``other``."""
    for slug in ("api", "other"):
        new_cli.text("create-project", slug)
    return new_cli


def _store_versions(cli, count):
    """Versions of one topic, oldest first; returns the id of the newest."""
    for number in range(1, count + 1):
        stored = cli.json(
            "store", f"auth v{number}", "--project", "api", "--topic-key", "auth/model"
        )
    return stored["id"]


def test_version_is_told_without_opening_the_store(new_cli, monkeypatch):
    monkeypatch.setattr(
        cli_app, "build_container", lambda *a, **k: pytest.fail("the store was opened")
    )
    assert new_cli.text("version").strip() == package_version("keepclue")
    assert new_cli.json("version") == {"version": package_version("keepclue")}


@pytest.mark.parametrize("args, told", [
    # --scope is 'project' unless told otherwise, so without --project there is no project
    (["store", "orphan note"], "project"),
    (["search", "anything"], "project"),
    (["browse"], "project"),
    (["recall", "api", "   "], "query"),
    (["create-project", "Bad Slug"], "kebab-case"),
    # the hash embedder counts one token per word
    (["create-project", "fresh", "--description", "word " * 129], "128-token limit"),
    (["update-project", "api", "word " * 129], "128-token limit"),
])
def test_a_mistake_is_answered_with_what_is_wrong_and_changes_nothing(cli, args, told):
    before = cli.json("list-projects"), cli.json("stats")
    assert told in cli.fails(*args)
    assert (cli.json("list-projects"), cli.json("stats")) == before


def test_store_then_search(cli):
    memory_id = cli.json("store", "JWT refresh rotation", "--type", "decision", "--project", "api")["id"]
    assert [hit["id"] for hit in cli.json("search", "jwt rotation", "--project", "api")] == [memory_id]


def test_browse_lists_memories_without_a_query(cli):
    a = cli.json("store", "alpha", "--project", "api")["id"]
    b = cli.json("store", "beta", "--project", "api")["id"]

    hits = cli.json("browse", "--project", "api")
    created = [hit["created_at"] for hit in hits]
    assert created == sorted(created, reverse=True)  # newest first
    assert {hit["id"] for hit in hits} == {a, b}
    assert all("score" not in hit for hit in hits)  # browse carries no score
    assert all("topic_key" in hit and hit["status"] == "active" for hit in hits)


def test_store_sets_tags_and_files(cli):
    memory_id = cli.json(
        "store", "jwt rotation", "--project", "api", "--tag", "auth", "--file", "src/auth.py"
    )["id"]

    def found_with(*filters):
        return [hit["id"] for hit in cli.json("search", "jwt rotation", "--project", "api", *filters)]

    assert found_with("--tag", "auth") == [memory_id]
    assert found_with("--file", "src/auth.py") == [memory_id]
    assert found_with("--tag", "cache") == []


def test_delete_purge_and_stats(cli):
    one = cli.json("store", "one", "--project", "api")["id"]
    cli.text("store", "two", "--project", "api")
    cli.text("store", "three", "--project", "other")

    stats = cli.json("stats")
    assert stats["total"] == 3
    assert stats["pending"] == 0  # the CLI embeds inline (sync scheduler), so nothing pending
    assert cli.json("delete", one)["deleted"] == 1
    assert cli.json("purge", "--yes")["deleted"] == 2
    assert cli.json("stats")["total"] == 0


def test_purge_asks_until_the_answer_is_clear(cli):
    cli.text("store", "keep me", "--project", "api")

    declined = cli.invoke("purge", input="maybe\n\nn\n")
    assert declined.exit_code != 0
    assert cli.json("stats")["total"] == 1

    cli.text("purge", input="maybe\ny\n")
    assert cli.json("stats")["total"] == 0


def test_delete_cascade_removes_the_whole_lineage(cli):
    newest = _store_versions(cli, 3)
    assert cli.json("delete", newest, "--cascade")["deleted"] == 3
    assert cli.json("search", "auth", "--project", "api") == []


def test_stats_reports_pending(cli, tmp_path):
    from keepclue.adapters.embedding.hash_embedder import HashEmbedder
    from keepclue.adapters.store.sqlite_vec_repository import SqliteRepositoryImpl
    from keepclue.domain.memory import Memory

    cli.text("store", "embedded note", "--project", "api")
    repo = SqliteRepositoryImpl.open(path=str(tmp_path / "memory.db"), dim=HashEmbedder().dim)
    repo.add(Memory.create("not embedded yet", project="api"))  # no vector → pending

    stats = cli.json("stats")
    assert (stats["total"], stats["pending"]) == (2, 1)


def test_recall_returns_the_query_relevant_memories_as_light_sources(cli):
    cli.text("store", "use jwt", "--type", "decision", "--project", "api")
    cli.text("store", "fixed a race", "--type", "learning", "--project", "api")
    cli.text("store", "other thing", "--type", "decision", "--project", "other")

    bundle = cli.json("recall", "api", "auth")
    assert (bundle["project"], bundle["query"]) == ("api", "auth")
    assert bundle["total"] == 2  # the 'other' project is excluded
    assert bundle["summary"] is None  # no generator configured → structured bundle only
    # sources are light references — id + type, never the memory content
    assert sorted(source["type"] for source in bundle["sources"]) == ["decision", "learning"]
    assert all("content" not in source for source in bundle["sources"])
    assert "sections" not in bundle


def test_recall_reports_a_broken_required_runtime_without_a_traceback(new_cli, monkeypatch):
    # A broken/incomplete install is still possible even though the generator runtime
    # is required metadata; the CLI must surface the actionable message cleanly.
    class _Boom:
        def execute(self, **_kwargs):
            raise RuntimeError(
                "llama-cpp-python is a required keepclue dependency but is not importable — "
                "reinstall keepclue"
            )

    # The guarded recall path reads these before recall runs; a None dimension means a
    # fresh store, so the dimension guard is a no-op and the broken generator is what surfaces.
    class _Queue:
        def current_dim(self):
            return None

    class _Embedder:
        dim = 1024

    class _Container:
        recall = _Boom()
        embedding_queue = _Queue()
        embedder = _Embedder()

    monkeypatch.setattr(cli_app, "build_container", lambda *a, **k: _Container())

    assert "llama-cpp-python" in new_cli.fails("recall", "api", "auth")


def test_search_fails_fast_on_a_dimension_mismatch(new_cli, tmp_path):
    # The guard must turn the mismatch into a clean message, not a deep CHECK / sqlite-vec failure.
    open_store(tmp_path, dim=7)  # the hash embedder makes 256
    told = new_cli.fails("search", "anything", "--scope", "all")
    assert "dimension mismatch" in told
    assert "7" in told and "256" in told  # both dimensions surfaced


def test_get_by_topic_key(cli):
    _store_versions(cli, 2)
    memory = cli.json("get", "--topic-key", "auth/model", "--project", "api")
    assert memory["content"] == "auth v2" and memory["status"] == "active"
    assert memory["chain_total"] == 2
    assert [e["status"] for e in memory["chain"]] == ["active", "superseded"]


def test_create_project_then_store(cli):
    created = cli.json("create-project", "newproj", "--description", "a new one")
    assert created["slug"] == "newproj"
    cli.text("store", "note in newproj", "--project", "newproj")


def test_delete_project_cascades(cli):
    cli.text("store", "doomed note", "--project", "api")
    kept = cli.json("store", "another note", "--project", "other")["id"]

    assert cli.json("delete-project", "api")["slug"] == "api"

    assert [hit["id"] for hit in cli.json("search", "doomed", "--scope", "all")] == [kept]


def test_update_and_list_projects(cli):
    assert cli.json("update-project", "api", "the API service")["description"] == "the API service"
    listed = {p["slug"]: p["description"] for p in cli.json("list-projects")}
    assert listed == {"api": "the API service", "other": None}


def test_without_json_the_answers_are_text_for_a_person(cli):
    assert cli.text("search", "anything", "--project", "api").strip() == "No memories found."
    stored = cli.text(
        "store", "JWT refresh rotation in httpOnly cookies", "--type", "decision",
        "--project", "api", "--topic-key", "auth/jwt",
    )
    assert stored.startswith("created — ")

    found = cli.text("search", "jwt rotation", "--project", "api")
    assert "1 hit" in found
    assert "[decision] auth/jwt" in found  # the type and the name to ask for it by
    assert "JWT refresh rotation" in found

    stats = cli.text("stats")
    assert "memories: 1" in stats and "decision" in stats
    projects = cli.text("list-projects")
    assert projects.startswith("2 projects:") and "api" in projects and "other" in projects


def test_get_shows_the_content_and_the_chain(cli):
    _store_versions(cli, 2)
    shown = cli.text("get", "--topic-key", "auth/model", "--project", "api")
    assert "auth v2" in shown        # untruncated content of the active head
    assert "id: " in shown           # full id is the actionable handle here
    assert "chain (2 of 2):" in shown


def test_recall_shows_what_it_was_asked_and_its_sources(cli):
    cli.text("store", "use jwt", "--type", "decision", "--project", "api")
    shown = cli.text("recall", "api", "auth")
    assert "recall: api" in shown and 'query "auth"' in shown
    assert "no generated summary" in shown  # generator is off in tests
    assert "sources:" in shown
