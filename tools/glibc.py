"""Which glibc the packaged Linux programs and libraries need."""

import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path


Version = tuple[int, ...]

# The glibc of the pinned build image, Ubuntu 24.04. A limit for the build, not a promise to
# support a distribution.
CEILING: Version = (2, 39)


def as_text(version: Version) -> str:
    return ".".join(map(str, version))


def needed_by(version_info: str) -> Version | None:
    """The newest glibc that ``readelf --version-info`` lists as needed, if any."""
    needed: list[Version] = []
    in_needs = False
    for line in version_info.splitlines():
        if line.startswith("Version "):
            in_needs = line.startswith("Version needs section ")
        name = re.search(r"\bName: +GLIBC_(\S+)", line)
        # The loader only warns when a weak version is missing.
        if not in_needs or not name or re.search(r"\bFlags:[^:]*\bWEAK\b", line):
            continue
        if name[1] == "ABI_DT_RELR":  # a named requirement that came with 2.36
            needed.append((2, 36))
        elif re.fullmatch(r"\d+(\.\d+)+", name[1]):
            needed.append(tuple(map(int, name[1].split("."))))
        else:
            raise ValueError(f"Unknown glibc requirement: GLIBC_{name[1]}")
    return max(needed, default=None)


def minimum(roots: Iterable[Path]) -> Version:
    """The oldest glibc that everything under ``roots`` runs with."""
    needs = {}
    for path in _elf_files(roots):
        version_info = subprocess.check_output(
            ["readelf", "--wide", "--version-info", path],
            env={**os.environ, "LC_ALL": "C"}, text=True,
        )
        if version := needed_by(version_info):
            needs[path] = version
    if not needs:
        raise SystemExit("Found nothing that needs glibc; was the right folder scanned?")
    path = max(needs, key=needs.__getitem__)
    print(f"{len(needs)} files need glibc; the newest, {as_text(needs[path])}, is for {path.name}")
    if needs[path] > CEILING:
        raise SystemExit(f"{path} needs glibc {as_text(needs[path])}, over {as_text(CEILING)}")
    return needs[path]


def _elf_files(roots: Iterable[Path]) -> Iterator[Path]:
    for root in roots:
        for path in [root] if root.is_file() else root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as file:
                    if file.read(4) == b"\x7fELF":
                        yield path
