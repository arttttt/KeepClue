import pytest

from tools.build_bundle import target


@pytest.mark.parametrize(
    "system, machine, expected",
    [
        ("Darwin", "arm64", "macos-arm64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Linux", "x86_64", "linux-x86_64"),
    ],
)
def test_native_archive_name(system, machine, expected):
    assert target(system, machine) == expected


@pytest.mark.parametrize("system, machine", [("Darwin", "x86_64"), ("Linux", "i686")])
def test_unsupported_platform_does_not_fall_back_to_an_incompatible_binary(system, machine):
    with pytest.raises(ValueError, match="Unsupported platform"):
        target(system, machine)
