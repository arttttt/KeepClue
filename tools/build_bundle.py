"""Bundle a uv-managed interpreter and a locked, non-editable KeepClue installation."""

import io
import json
import platform
import subprocess
import sys
import sysconfig
import tarfile
from collections.abc import Iterator
from importlib.metadata import distribution
from pathlib import Path

from tools import glibc


ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "connector"


def target(system: str, machine: str) -> str:
    if system == "Darwin" and machine == "arm64":
        return "macos-arm64"
    if system == "Linux" and machine in ("aarch64", "arm64"):
        return "linux-arm64"
    if system == "Linux" and machine == "x86_64":
        return "linux-x86_64"
    raise ValueError(f"Unsupported platform: {system} {machine}")


def include_file(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    path = Path(info.name)
    if "__pycache__" in path.parts or path.name in ("_virtualenv.pth", "_virtualenv.py"):
        return None
    if info.issym() and Path(info.linkname).is_absolute():
        raise ValueError(f"Non-relocatable link: {info.name}")
    return info


def connector_licenses() -> Iterator[Path]:
    """The licence texts of the libraries compiled into the connector."""
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version=1"], cwd=CONNECTOR
    )
    for package in json.loads(metadata)["packages"]:
        if package["source"]:  # a library, not the connector itself
            yield from sorted(Path(package["manifest_path"]).parent.glob("LICENSE*"))


def build() -> None:
    runtime = Path(sys.base_prefix)
    packages = Path(sysconfig.get_path("purelib"))
    if sys.version_info[:2] != (3, 13) or sys.prefix == sys.base_prefix:
        raise SystemExit("Build in a uv-managed Python 3.13 virtual environment")
    if not (packages / "keepclue/adapters/cli/app.py").is_file():
        raise SystemExit("Run uv sync --locked --no-editable before packaging")
    # Always asked for, and in this place whatever cargo's own settings say: a program left
    # from an earlier build would go unnoticed.
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target-dir=target"],
        cwd=CONNECTOR, check=True,
    )
    connector = CONNECTOR / "target/release/keepclue-mcp"

    name = target(platform.system(), platform.machine())
    # The archive and its top folder keep the old name: installed updaters look for it.
    output = ROOT / "dist" / f"mnemo-{name}.tar.gz"
    output.parent.mkdir(exist_ok=True)
    library = Path("lib/python3.13")
    with tarfile.open(output, "w:gz", compresslevel=5) as archive:
        def add(source: Path, destination: Path) -> None:
            archive.add(source, arcname=str(Path("mnemo") / destination), filter=include_file)

        add(runtime / "bin/python3.13", Path("python/bin/python3.13"))
        for item in (runtime / "lib").iterdir():
            if item.name.startswith("libpython"):
                add(item, Path("python/lib") / item.name)
        for item in (runtime / library).iterdir():
            if item.name != "site-packages":
                add(item, Path("python") / library / item.name)
        add(packages, Path("python") / library / "site-packages")
        add(ROOT / "tools/bundle/sitecustomize.py", Path("python") / library / "sitecustomize.py")
        add(ROOT / "tools/bundle/activate.py", Path("activate.py"))
        add(ROOT / "install.sh", Path("install.sh"))
        add(ROOT / "LICENSE", Path("LICENSE"))
        for entry in distribution("keepclue").entry_points:
            if entry.group == "console_scripts":
                add(ROOT / "tools/bundle/launch.sh", Path("bin") / entry.name)
        add(connector, Path("bin/keepclue-mcp"))
        # TODO(KeepClue): remove the legacy name after two transition releases.
        legacy = tarfile.TarInfo("mnemo/bin/mnemo-mcp")
        legacy.type = tarfile.SYMTYPE
        legacy.linkname = "keepclue-mcp"
        archive.addfile(legacy)
        for text in connector_licenses():
            add(text, Path("licenses") / text.parent.name / text.name)
        if platform.system() == "Linux":  # the installer refuses an older system
            needed = glibc.as_text(glibc.minimum([runtime, packages, connector])).encode()
            info = tarfile.TarInfo("mnemo/glibc")
            info.size = len(needed)
            archive.addfile(info, io.BytesIO(needed))
    print(output)


if __name__ == "__main__":
    build()
