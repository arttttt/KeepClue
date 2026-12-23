import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

from tests.support.stdio_agent import StdioAgent
from tools.build_bundle import target


INSTALLER = Path(__file__).resolve().parents[2] / "install.sh"


@pytest.fixture
def install_env(tmp_path, free_tcp_port):
    release = tmp_path / "assets"
    release.mkdir()
    prefix = tmp_path / "local tools"
    data = tmp_path / "personal" / "data"
    # The legacy names: the 2026.12.18 release knows no others, and this one must still
    # honour them.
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
    result = subprocess.run(["sh", INSTALLER], env=install_env, capture_output=True)
    assert result.returncode != 0
    assert b"FAILED" in result.stderr
    assert current.readlink() == Path("versions/previous")
    assert not list(current.parent.glob(".install.*"))


@pytest.mark.skipif("TEST_ARCHIVE" not in os.environ, reason="requires a packaged build")
def test_install_and_update_release_without_project_or_system_python(tmp_path, install_env):
    archive = Path(os.environ["TEST_ARCHIVE"]).resolve()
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
    assert version == os.environ["TEST_VERSION"]
    assert run("keepclue", "version") == version
    for suffix in ("-mcp", "-service"):
        assert os.access(prefix / "bin" / f"keepclue{suffix}", os.X_OK)
    active = (root / "current").resolve()
    assert active.name == version
    runtime = active / "python/bin/python3.13"
    run(runtime, "-I", "-c", "import huggingface_hub, llama_cpp, numpy, onnxruntime, sqlite_vec,"
                             " tokenizers, keepclue.adapters.mcp.service")
    assert run("keepclue-mcp", "--version") == version
    for command in ("keepclue-mcp", "mnemo-mcp"):
        with StdioAgent(install_env, command=str(prefix / "bin" / command), cwd=tmp_path) as agent:
            assert agent.shake_hands()["serverInfo"] == {"name": "keepclue", "version": version}
            # No update may delete its version, even before it has started the service.
            with runtime.open("rb") as executable, pytest.raises(BlockingIOError):
                fcntl.flock(executable, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert agent.request("tools/list")["result"]["tools"]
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
        run("mnemo", "update")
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


# Pin the released bytes independently of the server that supplies the archives.
PREVIOUS = {
    # Before the rename. Its updater carries its own shell script and expects the old layout.
    "2026.12.18": {
        "macos-arm64": "6554a76fdd75e224ffc8c1b06bf9778e8cfa64a9e3c0db87bfb1717aaa639352",
        "linux-arm64": "97658c390ff0278d1058f5a5048993ab195579c389eeca8870dd88640a1d947b",
        "linux-x86_64": "ad88d7d931a11c959210f02dba759ab11b4e0dac451244b7d945385f7c53f04d",
    },
    # Already KeepClue; the last one with the connector in Python.
    "2026.12.19": {
        "macos-arm64": "3e2e0d511ec29b0f5a2cb62a6e658e3e7e1c6b9f098931d8c334dc49e47e5a75",
        "linux-arm64": "eb5094010f9303579418e725cc385029936b30a5354e1316d9427a368c49f937",
        "linux-x86_64": "240440a376f01b009d0f59469fb12049df35a87585ffd7105241bc7b1de7438e",
    },
}


@pytest.mark.skipif("TEST_PREVIOUS_ARCHIVES" not in os.environ, reason="needs released archives")
@pytest.mark.parametrize("release", list(PREVIOUS))
def test_update_from_a_published_release(tmp_path, install_env, release):
    previous = Path(os.environ["TEST_PREVIOUS_ARCHIVES"]).resolve() / f"{release}.tar.gz"
    current = Path(os.environ["TEST_ARCHIVE"]).resolve()
    digest = PREVIOUS[release][target(platform.system(), platform.machine())]
    with previous.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    assets = tmp_path / "assets"
    (assets / current.name).symlink_to(previous)
    (assets / "SHA256SUMS").write_text(f"{digest}  {current.name}\n")
    # Only the child processes see this empty, disposable home.
    home = tmp_path / "test user"
    home.mkdir()
    env = {k: v for k, v in install_env.items() if not k.endswith(("_DIR", "_PATH", "_PREFIX"))}
    env.update(HOME=str(home), PATH=f"{home}/.local/bin:/usr/bin:/bin")

    def run(*args, stdin=None):
        return subprocess.check_output(
            args, cwd=tmp_path, env=env, input=stdin, text=True, timeout=120
        ).strip()

    with tarfile.open(previous) as archive:
        run("/bin/sh", stdin=archive.extractfile("mnemo/install.sh").read().decode())
    assert run("mnemo", "version") == release
    run("mnemo", "create-project", "trial")
    run("mnemo", "store", "before the update", "--project", "trial", "--topic-key", "test/key")
    query = ["get", "--project", "trial", "--topic-key", "test/key", "--json"]
    before = json.loads(run("mnemo", *query))
    legacy = home / ".mnemo"
    new = home / ".keepclue"
    renamed = release != "2026.12.18"
    assert new.is_dir() if renamed else legacy.is_dir() and not new.exists()
    env["MNEMO_RELEASE_URL"] = current.parent.as_uri()
    # Keep the release's own connector and service alive across the update.
    with StdioAgent(env, command=str(home / ".local/bin/mnemo-mcp"), cwd=tmp_path) as running:
        running.shake_hands()
        pid = ((new if renamed else legacy) / "run/service.pid").read_text()
        run("mnemo", "update")
        assert running.request("tools/list")["result"]["tools"]
        # An agent that starts now gets the new connector, but still the old service.
        with StdioAgent(env, command=str(home / ".local/bin/keepclue-mcp")) as agent:
            assert agent.shake_hands()["serverInfo"]["version"] == os.environ["TEST_VERSION"]
            assert agent.request("tools/list")["result"]["tools"]
            found = agent.request("tools/call", {
                "name": "get", "arguments": {"project": "trial", "topic_key": "test/key"},
            })
            assert found["result"]["structuredContent"]["content"] == "before the update"
        assert (new / "run/service.pid").read_text() == pid
    deadline = time.monotonic() + 15
    while (new / "run/service.pid").exists():
        if time.monotonic() >= deadline:
            pytest.fail("The old service did not exit after disconnect")
        time.sleep(0.1)
    assert run("mnemo", "version") == run("keepclue", "version") == os.environ["TEST_VERSION"]
    assert json.loads(run("keepclue", *query)) == before
    versions = home / ".local/share/mnemo/versions"
    assert (versions / release).exists()  # it was running during the update
    run("keepclue", "update", "--clean")  # as people are used to writing it
    assert [version.name for version in versions.iterdir()] == [os.environ["TEST_VERSION"]]
    if renamed:
        return
    assert legacy.is_symlink() and legacy.samefile(new)
    assert len(list(home.glob(".keepclue-backup-*/memory.db"))) == 1
    # Even on the same release, check the legacy path before switching or cleaning.
    legacy.unlink()
    legacy.mkdir()
    result = subprocess.run(["keepclue", "update"], cwd=tmp_path, env=env, capture_output=True)
    assert result.returncode != 0 and b"independent stores" in result.stderr
    assert not legacy.is_symlink() and (new / "data/memory.db").exists()
