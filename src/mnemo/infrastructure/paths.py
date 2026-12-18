"""Resolve storage before creating directories. Only the installer moves user data."""
from __future__ import annotations

import os
from pathlib import Path


def setting_name(suffix: str) -> str:
    # TODO(KeepClue): remove MNEMO_* aliases after two transition releases.
    name = f"KEEPCLUE_{suffix}"
    legacy = f"MNEMO_{suffix}"
    return legacy if name not in os.environ and legacy in os.environ else name


def setting(suffix: str, default: str = "") -> str:
    return os.environ.get(setting_name(suffix), default)


def path_override(suffix: str) -> str:
    value = os.path.expanduser(os.environ.get(f"KEEPCLUE_{suffix}", ""))
    legacy = os.path.expanduser(os.environ.get(f"MNEMO_{suffix}", ""))
    if legacy and value and Path(value).resolve() != Path(legacy).resolve():
        raise ValueError(f"Conflicting KEEPCLUE_{suffix} and MNEMO_{suffix}")
    return value or legacy


def storage_root(home: Path) -> Path:
    """A checkout can still be started before the first KeepClue update."""
    old, new = home / ".mnemo", home / ".keepclue"
    if old.is_symlink() and not new.is_symlink() and new.is_dir() and old.is_dir() and old.samefile(new):
        return new
    for path in (old, new):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Unexpected storage path {path}. Check the path and rerun the installer.")
    if old.exists():
        if new.exists():
            raise ValueError(f"Both {old} and {new} exist. Refusing to combine independent stores.")
        return old
    return new
