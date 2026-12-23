"""`keepclue-launcher` as the connector runs it: a short process beside the connector."""
import json
import os
import signal
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from tests.support.mcp_wire import service_env

_LAUNCHER = str(Path(sysconfig.get_path("scripts")) / "keepclue-launcher")
_GENERATOR = "unsloth/gemma-4-E2B-it-qat-GGUF"


def _run(command: str, env: dict, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([_LAUNCHER, command], env=env, cwd=cwd, capture_output=True, text=True, timeout=60)


@pytest.fixture
def env(free_tcp_port, tmp_path):
    """Settings for a service of this test's own, which is stopped afterwards."""
    yield {
        **service_env("127.0.0.1", free_tcp_port, tmp_path / "data"),
        "KEEPCLUE_IDLE_GRACE_SECONDS": "30",
    }
    pid_file = tmp_path / "run" / "service.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_profile_describes_the_service_without_starting_it(env, tmp_path):
    from keepclue.adapters.mcp.instructions import SERVER_INSTRUCTIONS
    from keepclue.infrastructure.package_version import installed_version

    first, second = (_run("profile", env, tmp_path) for _ in range(2))
    profile = json.loads(first.stdout)
    session_id = profile.pop("session_id")
    assert profile == {
        "host": "127.0.0.1",
        "port": int(env["KEEPCLUE_PORT"]),
        "connectors_dir": str(tmp_path / "run" / "connectors"),
        "session_meta_key": "mnemo_session_id",
        "name": "keepclue",
        "version": installed_version(),
        "instructions": SERVER_INSTRUCTIONS,
    }
    assert session_id and session_id != json.loads(second.stdout)["session_id"]
    assert not (tmp_path / "run" / "service.pid").exists()
    for private in ("run", "run/connectors", "data"):
        assert (tmp_path / private).stat().st_mode & 0o777 == 0o700


def test_relative_paths_mean_the_directory_of_the_agent(env, tmp_path):
    """The service runs elsewhere, yet uses the same store the connector was pointed at."""
    env["KEEPCLUE_DATA_DIR"] = "data"
    profile = json.loads(_run("profile", env, tmp_path).stdout)
    assert profile["connectors_dir"] == str(tmp_path / "run" / "connectors")

    started = _run("start", env, tmp_path)
    assert started.returncode == 0, started.stderr
    assert not (tmp_path / "run" / "data").exists()
    for private in ("data/memory.db", "run/service.pid", "run/service.log", "run/service.lock"):
        assert (tmp_path / private).stat().st_mode & 0o777 == 0o600, private


@pytest.mark.parametrize("command", ["profile", "start"])
def test_a_failure_is_one_short_line(env, tmp_path, command):
    env["KEEPCLUE_PORT"] = "70000"
    failed = _run(command, env, tmp_path)
    assert failed.returncode == 1 and failed.stdout == ""
    assert failed.stderr.endswith("KEEPCLUE_PORT must be <= 65535, got 70000\n")
    assert failed.stderr.count("\n") == 1


def test_a_service_that_dies_is_reported_with_its_exit_code(env, tmp_path):
    env["KEEPCLUE_EMBEDDER"] = "no-such-embedder"
    failed = _run("start", env, tmp_path)
    assert failed.returncode == 1
    assert failed.stderr == "KeepClue service failed to start: exited with code 1, see service.log\n"
    assert not (tmp_path / "run" / "service.pid").exists()


def test_the_service_takes_nothing_from_the_directory_of_the_agent(env, tmp_path):
    """The agent works in a repository that carries a module named like ours and a file named
    like the default model. The service it starts must neither run the one nor load the other."""
    repository = tmp_path / "repository"
    planted_model = repository / _GENERATOR
    planted_model.parent.mkdir(parents=True)
    planted_model.write_bytes(b"not the model")
    ran = tmp_path / "planted-code-ran"
    (repository / "keepclue.py").write_text(f"open({str(ran)!r}, 'w')\n")

    env["KEEPCLUE_GENERATOR"] = _GENERATOR
    env["HF_HUB_OFFLINE"] = "1"  # the real model is not in this empty cache: no download
    env["KEEPCLUE_MODELS_DIR"] = str(tmp_path / "models")
    started = _run("start", env, repository)
    assert started.returncode == 0, started.stderr
    assert not ran.exists()

    from tests.support.mcp_wire import answer_text, over_http

    async def recall(session):
        await session.call_tool("create_project", {"name": "api"})
        await session.call_tool("remember", {"content": "jwt", "project": "api"})
        return await session.call_tool("recall", {"query": "jwt", "project": "api", "force": True})

    import anyio

    result = anyio.run(over_http, f"http://127.0.0.1:{env['KEEPCLUE_PORT']}/mcp", recall)
    assert result.is_error
    assert "Failed to load model from file" not in answer_text(result)
