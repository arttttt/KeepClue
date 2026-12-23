import pytest

from keepclue.domain.project import Project


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "My Project",   # spaces, uppercase
        "foo_bar",      # underscore
        "-leading",
        "trailing-",
        "double--hyphen",
        "weird!",       # punctuation
        "../escape",    # path-ish
        "__global__",   # the reserved sentinel is not a user-creatable slug
    ],
)
def test_create_rejects_non_kebab_slug(bad):
    with pytest.raises(ValueError):
        Project.create(bad)


@pytest.mark.parametrize("good", ["checkout-api", "p", "x1", "a-b-c"])
def test_create_accepts_kebab_slug(good):
    assert Project.create(good).slug == good
