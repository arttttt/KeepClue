"""Keep the user's memories readable by that user only.

New files and directories are created private; ones left by earlier releases, which
followed the umask, are narrowed when they are next used.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

_log = logging.getLogger("keepclue.files")


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _close_to_others(path)


def private_file(path: Path) -> None:
    # Never open an existing file here: closing it would drop the locks SQLite holds on a
    # database this process already has open.
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        _close_to_others(path)


def _close_to_others(path: Path) -> None:
    mode = path.stat().st_mode & 0o777
    if mode & 0o077 == 0:
        return
    try:
        path.chmod(mode & 0o700)
    except OSError as error:  # another owner, or a volume without permissions
        _log.warning("cannot restrict access to %s: %s", path, error)
