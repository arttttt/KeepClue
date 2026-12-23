"""Configuration (composition-root concern). Reads KEEPCLUE_* environment variables."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from keepclue.adapters.private_files import close_to_others, private_directory
from keepclue.infrastructure.paths import path_override, setting, setting_name, storage_root

_Num = TypeVar("_Num", int, float)

DEFAULT_GENERATOR = "unsloth/gemma-4-E2B-it-qat-GGUF"
# Immutable Hugging Face commit selected and validated by the generator benchmark.
DEFAULT_GENERATOR_REVISION = "db01ae3ceeca98487bf3569814f832f5023cd48c"

RERANKER_OFF = "off"  # the default: no cross-encoder rerank stage (set KEEPCLUE_RERANKER to opt in)
# The RECOMMENDED reranker when opting in: bge-reranker-v2-m3 (XLM-R cross-encoder), Q8 GGUF on
# llama.cpp/Metal — the LoCoMo + MIRACL A/B winner (bench/reranker-selection). NOT on by default:
# on project-fact banks (strong retrieval) it is net-mixed and its gate is not calibratable
# (bench/rerank-calibration-result), and dense-favored weighted-RRF fusion covers multi-hop better.
# It IS a big win on weak-retrieval / conversational data — hence kept as an opt-in capability.
DEFAULT_RERANKER = "gpustack/bge-reranker-v2-m3-GGUF"
DEFAULT_RERANKER_FILE = "*Q8_0.gguf"  # GGUF glob in the repo
# Immutable Hugging Face commit so switching weights is a deliberate, pinned change.
DEFAULT_RERANKER_REVISION = "3093af03b1a635e67b084b1d8c03c5f5e020fd05"

def _int_env(name: str, default: str, *, minimum: int, maximum: int | None = None) -> int:
    """Parse a KEEPCLUE_* integer at the config boundary, failing fast with a named, range-checked
    error — so a typo or out-of-range value surfaces at startup instead of an opaque later crash
    (a raw traceback in the CLI, or the service's "exited before listening")."""
    raw = setting(name, default)
    name = setting_name(name)
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    return _in_range(name, value, minimum, maximum, exclusive_min=False)


def _float_env(
    name: str, default: str, *, minimum: float, maximum: float | None = None,
    exclusive_min: bool = False,
) -> float:
    """Parse a KEEPCLUE_* float at the config boundary, with the same fail-fast, named, range-checked
    contract as _int_env. exclusive_min rejects the bound itself (e.g. an idle-check interval must
    be strictly > 0 — a 0 would busy-loop)."""
    raw = setting(name, default)
    name = setting_name(name)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value):  # nan/inf parse but slip every range check (nan compares False)
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    return _in_range(name, value, minimum, maximum, exclusive_min=exclusive_min)


def _in_range(
    name: str, value: _Num, minimum: float, maximum: float | None, *, exclusive_min: bool
) -> _Num:
    too_low = value <= minimum if exclusive_min else value < minimum
    if too_low:
        rel = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {rel} {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


@dataclass(frozen=True)
class Config:
    data_dir: str
    embedder: str
    models_dir: str = ""            # where local models are cached (default ~/.keepclue/models)
    embed_max_tokens: int = 2048    # the embedder's operational window cap (pplx)
    sqlite_path: str = ""
    host: str = "127.0.0.1"   # the shared service binds localhost-only
    port: int = 8765
    idle_grace_seconds: float = 300.0         # exit this long after the last connector leaves
    idle_check_interval_seconds: float = 5.0  # how often the service sweeps for live connectors
    service_ready_timeout: float = 120.0      # how long a spawn waits for the service to listen
    #                                           (covers a cold model download+load)
    # Deferred embedding (the service's async worker pool; docs/03-architecture.md).
    embed_workers: int = 1                     # worker threads = embedder pool size (N independent instances) = max parallel encodes; the RAM knob (default 1 = safe)
    embed_queue_max: int = 256                 # backlog cap; above it a write embeds synchronously
    embed_max_retries: int = 3                 # retries before a memory is left lexical-only
    embed_drain_timeout: float = 30.0          # how long idle-exit waits for the queue to drain
    # Recall pipeline models (benchmark-selected). Set any to "off" to drop that stage.
    # Reranker: OFF by default — the cross-encoder is net-mixed on project facts and un-gateable
    # (see DEFAULT_RERANKER). Set KEEPCLUE_RERANKER to a repo/path (e.g. DEFAULT_RERANKER) to opt in;
    # it then loads Transient (gated, load-on-call) — see composition._build_reranker.
    reranker: str = RERANKER_OFF                                  # KEEPCLUE_RERANKER: GGUF cross-encoder repo / absolute path / "off" (default)
    reranker_file: str = DEFAULT_RERANKER_FILE                    # KEEPCLUE_RERANKER_FILE: GGUF glob in the repo
    reranker_revision: str | None = None                          # KEEPCLUE_RERANKER_REVISION: defaults to the pin for DEFAULT_RERANKER
    # Generator: Gemma 4 E2B-it, official QAT GGUF (near-lossless Q4) — best faithful synthesis
    # per the bench, at the lightest RAM; driven through its chat template (see _build_generator).
    generator: str = DEFAULT_GENERATOR                            # KEEPCLUE_GENERATOR: HF GGUF repo / absolute path / "off"
    generator_revision: str | None = None                         # KEEPCLUE_GENERATOR_REVISION: defaults to the pin for DEFAULT_GENERATOR
    generator_file: str = "*UD-Q4_K_XL.gguf"                     # KEEPCLUE_GENERATOR_FILE: GGUF glob in the repo
    generator_context: int = 65536                              # KEEPCLUE_GENERATOR_CONTEXT: n_ctx window (holds the recall bundle + answer); KV-cache RAM knob
    rerank_top_k: int = 20                                       # how many candidates the reranker keeps
    generator_max_tokens: int = 2048                            # synthesis output token cap

    @staticmethod
    def from_env() -> "Config":
        data_dir = path_override("DATA_DIR")
        models_dir = path_override("MODELS_DIR")
        sqlite_path = path_override("SQLITE_PATH")
        if not data_dir or not models_dir:
            root = storage_root(Path.home())
            data_dir = data_dir or str(root / "data")
            models_dir = models_dir or str(root / "models")
        private_directory(Path(data_dir))
        parent = os.path.dirname(data_dir)
        if parent in (os.path.expanduser("~/.keepclue"), os.path.expanduser("~/.mnemo")):
            close_to_others(Path(parent))  # holds nothing but data, models and runtime files
        return Config(
            data_dir=data_dir,
            embedder=setting("EMBEDDER", "pplx"),
            models_dir=models_dir,
            embed_max_tokens=_int_env("EMBED_MAX_TOKENS", "2048", minimum=1),
            sqlite_path=sqlite_path or str(Path(data_dir) / "memory.db"),
            host=setting("HOST", "127.0.0.1"),
            port=_int_env("PORT", "8765", minimum=1, maximum=65535),
            idle_grace_seconds=_float_env("IDLE_GRACE_SECONDS", "300", minimum=0),
            idle_check_interval_seconds=_float_env(
                "IDLE_CHECK_INTERVAL_SECONDS", "5", minimum=0, exclusive_min=True
            ),
            service_ready_timeout=_float_env(
                "SERVICE_READY_TIMEOUT", "120", minimum=0, exclusive_min=True
            ),
            embed_workers=_int_env("EMBED_WORKERS", "1", minimum=1),
            embed_queue_max=_int_env("EMBED_QUEUE_MAX", "256", minimum=1),
            embed_max_retries=_int_env("EMBED_MAX_RETRIES", "3", minimum=0),
            embed_drain_timeout=_float_env("EMBED_DRAIN_TIMEOUT", "30", minimum=0),
            reranker=setting("RERANKER", RERANKER_OFF),
            reranker_file=setting("RERANKER_FILE", DEFAULT_RERANKER_FILE),
            reranker_revision=setting("RERANKER_REVISION") or None,
            generator=setting("GENERATOR", DEFAULT_GENERATOR),
            generator_revision=setting("GENERATOR_REVISION") or None,
            generator_file=setting("GENERATOR_FILE", "*UD-Q4_K_XL.gguf"),
            generator_context=_int_env("GENERATOR_CONTEXT", "65536", minimum=1),
            rerank_top_k=_int_env("RERANK_TOP_K", "20", minimum=1),
            generator_max_tokens=_int_env("GENERATOR_MAX_TOKENS", "2048", minimum=1),
        )
