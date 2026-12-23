"""Bring the shared service up on demand (used by the per-agent connector).

There is no resident daemon, so the connector starts the service itself when it
is not already running. A file lock makes a burst of connectors spawn exactly
one service: the winner holds the lock while it waits for the service to accept
connections, so latecomers take the lock only after it is already up and skip
the spawn. The service is detached, so it outlives the connector and shuts
itself down on idle (a later step). A pidfile records the process.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time

from keepclue.adapters.mcp.run_paths import run_dir as _run_dir
from keepclue.adapters.mcp.service_lock import service_lock
from keepclue.adapters.private_files import private_directory, private_file
from keepclue.infrastructure.config import Config
from keepclue.infrastructure.paths import child_environment


def ensure_service_running(config: Config) -> None:
    if _is_listening(config.host, config.port):
        return
    run_dir = _run_dir(config)
    private_directory(run_dir)
    with service_lock(run_dir):
        if _is_listening(config.host, config.port):
            return  # another connector brought it up while we waited for the lock
        pid_file = run_dir / "service.pid"
        private_file(pid_file)
        proc = _spawn_service(config)
        pid_file.write_text(str(proc.pid))
        # Hold the lock until the service binds the port, so a burst spawns exactly one
        # (latecomers take the lock only once it is already listening, and skip the spawn).
        # With the default ONNX embedder the model loads lazily in a worker after the port
        # is up, so binding is fast; the generous, configurable cap covers the slower cases
        # (an embedder that loads eagerly at startup, a cold download) and guards against a
        # process that comes up alive but never binds (a hang).
        try:
            _wait_until_listening(
                proc, config.host, config.port, config.service_ready_timeout
            )
        except BaseException:
            # Could not confirm the spawn bound the port (it timed out still alive, or it
            # died). Tear it down while we still hold the lock and drop its now-stale
            # pidfile: a lingering orphan that binds later would make the next connector —
            # which sees nothing listening, takes the freed lock, and spawns again — race a
            # second service onto the port and crash on bind().
            _terminate(proc)
            pid_file.unlink(missing_ok=True)
            raise


def _is_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _spawn_service(config: Config) -> subprocess.Popen:
    """Start the service apart from the agent that happened to need it first. That agent may
    be working in a repository nobody has reviewed, so nothing may be picked up from its
    directory: ``-I`` keeps it off the import path, and the service runs elsewhere."""
    run_dir = _run_dir(config)
    log_file = run_dir / "service.log"
    private_file(log_file)
    log = open(log_file, "a")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", "from keepclue.adapters.mcp.service import main; main()"],
            env=child_environment({
                "DATA_DIR": config.data_dir,
                "MODELS_DIR": config.models_dir,
                "SQLITE_PATH": config.sqlite_path,
            }),
            cwd=run_dir,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,  # detach: the service outlives this connector
        )
    finally:
        log.close()  # the child keeps its own dup of the fd
    return proc


def _wait_until_listening(
    proc: subprocess.Popen, host: str, port: int, timeout: float
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _is_listening(host, port):
            return
        if proc.poll() is not None:
            # The service died before it ever listened — fail fast (and release the lock)
            # so the next connector can respawn, rather than waiting out the whole timeout.
            raise RuntimeError(f"exited with code {proc.returncode}, see service.log")
        time.sleep(0.1)
    raise TimeoutError(f"not listening on {host}:{port} after {timeout:g} s, see service.log")


def _terminate(proc: subprocess.Popen) -> None:
    """Force-kill a spawned service we could not confirm as ready. It never bound the port
    or served anything, so there is nothing to shut down gracefully — SIGKILL guarantees it
    dies (even if it hung) so the port frees for the next attempt. No-op if it already exited."""
    if proc.poll() is not None:
        return  # already gone (e.g. it crashed before listening)
    proc.kill()
    proc.wait()
