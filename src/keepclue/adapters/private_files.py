"""Keep the user's memories readable by that user only.

New files and directories are created private. What earlier releases left follows the umask
and is closed when it is next used, but only what is certainly KeepClue's own.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

_log = logging.getLogger("keepclue.files")


def private_directory(path: Path) -> None:
    """Create ``path`` for this user only. An existing one keeps its access: the settings may
    name a directory that serves others too, such as a volume, a project or /run."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)


def private_file(path: Path) -> None:
    # Never open an existing file here: closing it would drop the locks SQLite holds on a
    # database this process already has open.
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        close_file_to_others(path)


def close_file_to_others(path: Path) -> None:
    """Close ``path`` if there is such a file."""
    # A link leads to something the user keeps elsewhere: a shared log, /dev/null.
    if path.is_file() and not path.is_symlink():
        close_to_others(path)


def close_to_others(path: Path) -> None:
    try:
        mode = path.stat().st_mode & 0o777
        if mode & 0o077:
            path.chmod(mode & 0o700)
    except OSError as error:  # another owner, or a volume without permissions
        _log.warning("cannot restrict access to %s: %s", path, error)
