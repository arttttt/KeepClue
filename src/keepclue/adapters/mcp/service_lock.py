"""The lock under which the shared service is started and stopped."""
from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def service_lock(run_dir: Path) -> Iterator[None]:
    """Wait for, then hold, the lock in ``run_dir`` (which must exist)."""
    with open(run_dir / "service.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
