import fcntl
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from tools.build_bundle import target


INSTALLER = Path(__file__).resolve().parents[2] / "install.sh"


@pytest.fixture
def install_env(tmp_path, free_tcp_port):
    release = tmp_path / "assets"
    release.mkdir()
    prefix = tmp_path / "local tools"
    data = tmp_path / "personal" / "data"
    return {
        "PATH": f"{prefix}/bin:/usr/bin:/bin",
        "MNEMO_INSTALL_PREFIX": str(prefix),
        "MNEMO_RELEASE_URL": release.as_uri(),
        "MNEMO_DATA_DIR": str(data),
        "MNEMO_SQLITE_PATH": str(data / "memory.db"),
        "MNEMO_MODELS_DIR": str(data.parent / "models"),
        "MNEMO_EMBEDDER": "hash",
        "MNEMO_GENERATOR": "off",
        "MNEMO_PORT": str(free_tcp_port),
        "MNEMO_IDLE_GRACE_SECONDS": "0.2",
        "MNEMO_IDLE_CHECK_INTERVAL_SECONDS": "0.1",
    }


def test_bad_checksum_leaves_existing_installation_in_place(tmp_path, install_env):
    prefix = Path(install_env["MNEMO_INSTALL_PREFIX"])
    current = prefix / "share/mnemo/current"
    current.parent.mkdir(parents=True)
    current.symlink_to("versions/previous")
    assets = tmp_path / "assets"
    try:
        platform_name = target(platform.system(), platform.machine())
    except ValueError:
        pytest.skip("No release for this platform")
    archive = assets / f"mnemo-{platform_name}.tar.gz"
    archive.write_bytes(b"partial download")
    (assets / "SHA256SUMS").write_text(f"{'0' * 64}  {archive.name}\n")
    result = subprocess.run(["sh", INSTALLER, "--clean"], env=install_env, capture_output=True)
    assert result.returncode != 0
    assert b"FAILED" in result.stderr
    assert current.readlink() == Path("versions/previous")
    assert not list(current.parent.glob(".install.*"))


@pytest.mark.skipif("MNEMO_TEST_ARCHIVE" not in os.environ, reason="requires a packaged build")
def test_install_and_update_release_without_project_or_system_python(tmp_path, install_env):
    archive = Path(os.environ["MNEMO_TEST_ARCHIVE"]).resolve()
    assets = tmp_path / "assets"
    (assets / archive.name).symlink_to(archive)
    (assets / "SHA256SUMS").write_bytes((archive.parent / "SHA256SUMS").read_bytes())
    prefix = Path(install_env["MNEMO_INSTALL_PREFIX"])
    root = prefix / "share/mnemo"

    def run(*args, stdin=None, env=install_env):
        return subprocess.check_output(
            args, cwd=tmp_path, env=env, input=stdin, text=True, timeout=120
        ).strip()

    run("/bin/sh", stdin=INSTALLER.read_text())
    version = run("mnemo", "version")
    assert version == os.environ["MNEMO_TEST_VERSION"]
    active = (root / "current").resolve()
    assert active.name == version
    runtime = active / "python/bin/python3.13"
    run(runtime, "-I", "-c", "import llama_cpp, onnxruntime, sqlite_vec, mnemo.adapters.mcp.service")
    run("mnemo-mcp", stdin="")
    # The detached service can outlive the connector. Wait for its lease to end
    # before testing the separate, controlled lock held across the update below.
    deadline = time.monotonic() + 15
    with runtime.open("rb") as executable:
        while True:
            try:
                fcntl.flock(executable, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("The isolated MCP service did not exit after disconnect")
                time.sleep(0.1)
    run("mnemo", "create-project", "trial")
    run("mnemo", "store", "Keep this", "--project", "trial", "--topic-key", "original")
    models = Path(install_env["MNEMO_MODELS_DIR"])
    models.mkdir(exist_ok=True, parents=True)
    (models / "cached").write_bytes(b"model")
    settings = tmp_path / "client.json"
    settings.write_text(json.dumps({"command": str(prefix / "bin/mnemo-mcp")}))

    # Stand in for a previous version using the same functional runtime and installer.
    old = active.rename(root / "versions/2025.1.1")
    (root / "current").unlink()
    (root / "current").symlink_to(old)
    unmanaged = root / "versions/2025.1.2"
    unmanaged.mkdir()
    with (old / "python/bin/python3.13").open("rb") as running:
        fcntl.flock(running, fcntl.LOCK_SH)
        run("mnemo", "update", "--clean")
        assert (root / "current").resolve() == active
        assert old.exists()
    # The unzipped CI artifact installs offline, even from a different directory.
    shutil.copyfile(archive.parent / "install.sh", assets / "install.sh")
    offline = install_env.copy()
    del offline["MNEMO_RELEASE_URL"]
    run("/bin/sh", assets / "install.sh", "--clean", env=offline)
    assert not old.exists()
    assert unmanaged.exists()
    assert (models / "cached").read_bytes() == b"model"
    assert Path(json.loads(settings.read_text())["command"]).samefile(active / "bin/mnemo-mcp")
    result = run("mnemo", "get", "--project", "trial", "--topic-key", "original", "--json")
    assert json.loads(result)["content"] == "Keep this"
