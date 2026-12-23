"""stop_service — terminate the shared on-demand service by its pidfile."""
import fcntl
import os
import shlex
import subprocess
import sys
import threading
import time

from keepclue.adapters.mcp.run_paths import run_dir
from keepclue.adapters.mcp.service_control import stop_service
from keepclue.adapters.mcp.service_lock import service_lock
from keepclue.infrastructure.config import Config


def _config(tmp_path, monkeypatch) -> Config:
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KEEPCLUE_EMBEDDER", "hash")
    return Config.from_env()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _is_locked(path) -> bool:
    if not path.exists():
        return False
    with path.open() as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _spawn_detached_dummy(pid_file, *, ignore_sigterm: bool = False) -> int:
    # A process the test does NOT parent: a backgrounding shell reparents it to init, so
    # after we kill it the OS reaps it and it reads as gone — exactly like the real detached
    # service. It records its own pid in the pidfile and ignores SIGHUP so the shell exiting
    # can't take it down (only stop_service's SIGTERM/SIGKILL should).
    code = (
        "import os, signal, time;"
        "signal.signal(signal.SIGHUP, signal.SIG_IGN);"
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN);" if ignore_sigterm else "")
        + f"open({str(pid_file)!r}, 'w').write(str(os.getpid()));"
        "time.sleep(30)"
    )
    subprocess.run(
        f"{shlex.quote(sys.executable)} -c {shlex.quote(code)} &", shell=True, check=True
    )
    for _ in range(200):  # up to ~4s for the child to record its pid
        text = pid_file.read_text().strip() if pid_file.exists() else ""
        if text:
            return int(text)
        time.sleep(0.02)
    raise RuntimeError("dummy service did not start")


def test_stops_a_running_service_and_clears_the_pidfile(tmp_path, monkeypatch):
    config = _config(tmp_path, monkeypatch)
    run_dir(config).mkdir(parents=True, exist_ok=True)
    pid_file = run_dir(config) / "service.pid"
    pid = _spawn_detached_dummy(pid_file)
    assert _alive(pid)

    assert stop_service(config) is True

    deadline = time.time() + 3
    while _alive(pid) and time.time() < deadline:
        time.sleep(0.02)
    assert not _alive(pid)
    assert not pid_file.exists()


def test_a_start_waits_for_the_stop_and_keeps_its_own_pidfile(tmp_path, monkeypatch):
    """`keepclue reindex` stops a service that is slow to leave while an agent asks for one."""
    config = _config(tmp_path, monkeypatch)
    run_dir(config).mkdir(parents=True, exist_ok=True)
    pid_file = run_dir(config) / "service.pid"
    old = _spawn_detached_dummy(pid_file, ignore_sigterm=True)

    stopping = threading.Thread(target=stop_service, args=(config,), kwargs={"timeout": 1.0})
    stopping.start()
    while not _is_locked(run_dir(config) / "service.lock"):
        assert stopping.is_alive()
        time.sleep(0.01)
    with service_lock(run_dir(config)):  # what a start does before it spawns
        assert not _alive(old) and not pid_file.exists()
        pid_file.write_text("4242")
    stopping.join(timeout=5)
    assert pid_file.read_text() == "4242"


def test_stale_pidfile_is_cleared(tmp_path, monkeypatch):
    config = _config(tmp_path, monkeypatch)
    run_dir(config).mkdir(parents=True, exist_ok=True)
    pid_file = run_dir(config) / "service.pid"
    pid_file.write_text("999999")  # a pid that is not running

    assert stop_service(config) is False
    assert not pid_file.exists()
