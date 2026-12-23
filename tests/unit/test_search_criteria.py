"""SearchCriteria invariants — a project-scoped search must name its project."""
import pytest

from keepclue.application.search_criteria import SearchCriteria


def test_project_scope_without_a_project_is_rejected():
    with pytest.raises(ValueError) as exc:
        SearchCriteria(scope="project")  # project defaults to None
    message = str(exc.value)
    assert "scope='project'" in message  # names the offending scope
    assert "global" in message and "all" in message  # points at the alternatives


@pytest.mark.parametrize("scope", ["global", "all"])
def test_project_is_rejected_with_global_or_all_scope(scope):
    # scope is authoritative for these — a project would be silently dropped, so the
    # contradiction is rejected rather than ignored.
    with pytest.raises(ValueError) as exc:
        SearchCriteria(scope=scope, project="api")
    message = str(exc.value)
    assert f"scope='{scope}'" in message and "project" in message


@pytest.mark.parametrize("given, bound", [
    ("2026-06-01", "2026-06-01T00:00:00+00:00"),
    ("2026-06-19T12:00:00", "2026-06-19T12:00:00+00:00"),  # without a zone, it is UTC
    ("2026-06-19T12:00:00Z", "2026-06-19T12:00:00+00:00"),
    ("2026-06-19T12:00:00+03:00", "2026-06-19T09:00:00+00:00"),
])
def test_created_after_is_turned_into_utc(given, bound):
    # The store compares it as text with created_at, which is always UTC.
    assert SearchCriteria(scope="all", created_after=given).created_after == bound


def test_created_after_rejects_non_iso():
    with pytest.raises(ValueError, match="ISO-8601"):
        SearchCriteria(scope="all", created_after="last tuesday")
