"""parse_selection turns a user's list pick into chosen 0-based indices."""
import pytest

from keepclue.adapters.setup.selection import parse_selection


@pytest.mark.parametrize("typed, chosen", [
    ("all", [0, 1, 2]),
    ("*", [0, 1, 2]),
    ("none", []),
    ("", []),
    ("1,3", [0, 2]),
    ("3 3 9 2", [1, 2]),  # spaces, a repeat, a number that is not on the list
    ("x, 2 ,y", [1]),
])
def test_a_pick_from_a_list_of_three(typed, chosen):
    assert parse_selection(typed, 3) == chosen
