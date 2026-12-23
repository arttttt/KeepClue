"""Where a GGUF model's file is: a path the caller gave, or a Hugging Face snapshot."""
from __future__ import annotations

import os
from pathlib import Path


def is_local_model(model: str) -> bool:
    """Only an absolute path names a local file. A relative one looks just like a Hugging
    Face name, so a file planted in the current directory could pass for the real model."""
    return os.path.isabs(model)


def resolve_gguf(
    model: str, filename: str, *, revision: str | None, cache_dir: str | None
) -> str:
    if is_local_model(model):
        return model
    from llmkit.runtime.hf_cache import resolve_snapshot

    local = resolve_snapshot(
        model, revision=revision, cache_dir=cache_dir, allow_patterns=[filename]
    )
    matches = sorted(Path(local).glob(filename))
    if not matches:
        raise RuntimeError(f"no file matching {filename!r} in {model}")
    return str(matches[0])
