"""`keepclue-launcher` as the connector runs it: a short process beside the connector."""
import json
import os
import signal
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("sqlite_vec")

from keepclue.adapters.mcp import launcher
from keepclue.infrastructure.config import Config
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


def test_profile_starts_nothing_and_gives_every_agent_a_session(env, tmp_path):
    first, second = (json.loads(_run("profile", env, tmp_path).stdout) for _ in range(2))
    assert first["session_id"] and first["session_id"] != second["session_id"]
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


def test_a_service_that_dies_is_reported_with_its_exit_code(env, tmp_path):
    env["KEEPCLUE_EMBEDDER"] = "no-such-embedder"
    failed = _run("start", env, tmp_path)
    assert failed.returncode == 1
    assert failed.stderr == "KeepClue service failed to start: exited with code 1, see service.log\n"
    assert not (tmp_path / "run" / "service.pid").exists()


def test_a_service_that_hangs_is_not_left_behind(tmp_path, monkeypatch):
    """It could take the port later, when another one has been started in its place."""
    config = Config(data_dir=str(tmp_path / "data"), embedder="hash", service_ready_timeout=0.5)
    hung = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(launcher, "_is_listening", lambda host, port: False)
    monkeypatch.setattr(launcher, "_spawn_service", lambda config: hung)
    try:
        with pytest.raises(TimeoutError):
            launcher.ensure_service_running(config)
        assert hung.poll() == -signal.SIGKILL
        assert not (tmp_path / "run" / "service.pid").exists()
    finally:
        hung.kill()
        hung.wait()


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
