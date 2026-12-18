"""Verify the extracted build, then switch all three entry points together."""

import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


COMMANDS = ("mnemo", "mnemo-mcp", "mnemo-service")
MARKER = ".mnemo-sha256"
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){2,3}(?:\.dev[0-9]+)?")


def verify(bundle: Path) -> str:
    for name in COMMANDS:
        if not os.access(bundle / "bin" / name, os.X_OK):
            raise SystemExit(f"Missing executable: {name}")
    cli = bundle / "bin/mnemo"
    version = subprocess.check_output([cli, "version"], text=True).strip()
    if not VERSION.fullmatch(version):
        raise SystemExit(f"Unexpected mnemo version: {version!r}")
    with tempfile.TemporaryDirectory() as temporary:
        env = dict(
            os.environ,
            MNEMO_EMBEDDER="hash",
            MNEMO_GENERATOR="off",
            MNEMO_RERANKER="off",
            MNEMO_DATA_DIR=temporary,
            MNEMO_SQLITE_PATH=str(Path(temporary) / "memory.db"),
        )
        subprocess.run([cli, "stats"], env=env, stdout=subprocess.DEVNULL, check=True)
    return version


def clean_versions(versions: Path, active: Path) -> None:
    for old in versions.iterdir():
        if old == active or old.is_symlink() or not VERSION.fullmatch(old.name):
            continue
        marker = old / MARKER
        if not marker.is_file() or not re.fullmatch(r"[a-f0-9]{64}", marker.read_text().strip()):
            continue
        with (old / "python/bin/python3.13").open("rb") as runtime:
            try:
                fcntl.flock(runtime, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Keeping mnemo {old.name} while it is running.", file=sys.stderr)
                continue
            shutil.rmtree(old)


def activate(bundle: Path, digest: str, clean: bool) -> None:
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
        else:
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
        if clean:
            clean_versions(versions, destination)

    print(f"Installed mnemo {version} in {bin_dir}")
    if not any(Path(path).resolve() == bin_dir for path in os.get_exec_path()):
        print(f"Add {bin_dir} to PATH in your shell profile.")
    print("Reconnect MCP clients after the old service exits. Run mnemo setup for new clients.")


if __name__ == "__main__":
    activate(Path(__file__).resolve().parent, sys.argv[1], "--clean" in sys.argv[2:])
