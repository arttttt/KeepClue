"""Validate the build, migrate storage and switch both sets of entry points together."""

import fcntl
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from keepclue.infrastructure.home_migration import migrate_home
from keepclue.infrastructure.paths import path_override


# TODO(KeepClue): retire the legacy commands after two transition releases.
COMMANDS = ("keepclue", "keepclue-mcp", "keepclue-service", "mnemo", "mnemo-mcp", "mnemo-service")
MARKER = ".mnemo-sha256"
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){2,3}(?:\.dev[0-9]+)?")


def check_glibc(bundle: Path) -> None:
    """Refuse a system too old for the native libraries: they load only when a model is
    needed, so the installation would look fine and fail later."""
    needed = bundle / "glibc"
    if not needed.is_file():  # not a Linux build
        return
    system = os.confstr("CS_GNU_LIBC_VERSION").split()[1]  # "glibc 2.39"
    if [int(part) for part in system.split(".")] < [int(p) for p in needed.read_text().split(".")]:
        raise SystemExit(
            f"KeepClue needs glibc {needed.read_text()} or newer, and this system has {system}. "
            "Nothing was changed."
        )


def verify(bundle: Path) -> str:
    for name in COMMANDS:
        if not os.access(bundle / "bin" / name, os.X_OK):
            raise SystemExit(f"Missing executable: {name}")
    cli = bundle / "bin/keepclue"
    version = subprocess.check_output([cli, "version"], text=True).strip()
    if not VERSION.fullmatch(version):
        raise SystemExit(f"Unexpected KeepClue version: {version!r}")
    with tempfile.TemporaryDirectory() as temporary:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("KEEPCLUE_", "MNEMO_"))}
        env.update(
            KEEPCLUE_EMBEDDER="hash",
            KEEPCLUE_GENERATOR="off",
            KEEPCLUE_RERANKER="off",
            # One level down: the runtime files go beside the data folder.
            KEEPCLUE_DATA_DIR=str(Path(temporary) / "data"),
            KEEPCLUE_MODELS_DIR=str(Path(temporary) / "models"),
            KEEPCLUE_SQLITE_PATH=str(Path(temporary) / "data/memory.db"),
        )
        subprocess.run([cli, "stats"], env=env, stdout=subprocess.DEVNULL, check=True)
        connector = [bundle / "bin/keepclue-mcp", "--version"]
        reported = subprocess.check_output(connector, env=env, text=True).strip()
        if reported != version:
            raise SystemExit(f"Unexpected connector version: {reported!r}")
    return version


def clean_versions(versions: Path, active: Path) -> None:
    for old in versions.iterdir():
        if old == active or old.is_symlink() or not VERSION.fullmatch(old.name):
            continue
        marker = old / MARKER
        if not marker.is_file() or not re.fullmatch(r"[a-f0-9]{64}", marker.read_text().strip()):
            continue
        try:
            with (old / "python/bin/python3.13").open("rb") as runtime:
                fcntl.flock(runtime, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(old)
        except BlockingIOError:
            print(
                f"KeepClue {old.name} is still running; the next update removes it.",
                file=sys.stderr,
            )
        except OSError as error:  # the new version is already in use, so the update succeeded
            print(f"Cannot remove KeepClue {old.name}: {error}", file=sys.stderr)


def check_storage(root: Path, *, updating: bool) -> None:
    # A standalone test install can use a separate prefix and data directory.
    # Never infer a real home from the system account for a headless installer.
    if not os.environ.get("HOME"):
        return
    home = Path.home()
    data = path_override("DATA_DIR")
    database = path_override("SQLITE_PATH")
    path_override("MODELS_DIR")
    if root.parents[1] != (home / ".local").resolve():
        if not updating:
            return
        # A custom prefix can still be using the default Mnemo store.
        if data or database:
            store = Path(database) if database else Path(data) / "memory.db"
            if not any(store.is_relative_to(home / name) for name in (".mnemo", ".keepclue")):
                return
    migrate_home(home, root)


def activate(bundle: Path, digest: str) -> None:
    check_glibc(bundle)
    version = verify(bundle)
    root = bundle.parent.parent
    versions = root / "versions"
    current = root / "current"
    bin_dir = root.parents[1] / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    versions.mkdir(exist_ok=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current.exists() and not current.is_symlink():
            raise SystemExit(f"Cannot replace existing directory: {current}")
        links = {bin_dir / name: current / "bin" / name for name in COMMANDS}
        for link, target in links.items():
            if link.is_symlink() and link.readlink() == target:
                continue
            if link.is_symlink() or link.exists():
                raise SystemExit(f"Another installation owns {link}. Move it aside and retry.")

        destination = versions / version
        if destination.exists() or destination.is_symlink():
            marker = destination / MARKER
            if destination.is_symlink() or not marker.is_file() or marker.read_text() != digest:
                raise SystemExit(f"Conflicting installation at {destination}")
            if verify(destination) != version:
                raise SystemExit(f"Version mismatch at {destination}")

        # Also check on same-version updates. Run before moving this interpreter,
        # while its SQLite extension and Python modules still have their original paths.
        try:
            check_storage(root, updating=current.is_symlink())
        except (OSError, ValueError, sqlite3.Error) as error:
            raise SystemExit(f"Cannot migrate KeepClue storage: {error}") from error

        if not destination.exists():
            (bundle / MARKER).write_text(digest)
            bundle.rename(destination)

        created = []
        try:
            for link, target in links.items():
                if not link.is_symlink():
                    link.symlink_to(target)
                    created.append(link)
            pending = bundle.parent / "current"
            pending.symlink_to(destination)
            pending.replace(current)
        except OSError:
            for link in created:
                link.unlink(missing_ok=True)
            raise
        clean_versions(versions, destination)

    print(f"Installed KeepClue {version} in {bin_dir}")
    if not any(Path(path).resolve() == bin_dir for path in os.get_exec_path()):
        print(f"Add {bin_dir} to PATH in your shell profile.")
    print("Reconnect MCP clients after the old service exits. Run keepclue setup for new clients.")


if __name__ == "__main__":
    # Installers up to 2026.12.23 may add --clean, which is now what always happens.
    activate(Path(__file__).resolve().parent, sys.argv[1])
