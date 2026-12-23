"""The shared KeepClue service: one process serving all agents over MCP.

It owns the single embedder and store and exposes the tools over streamable-http,
bound to localhost. The thin per-agent connector (`keepclue-mcp`) forwards into it,
so the heavy parts load once regardless of how many agents are connected.

The service also idle-exits: a background monitor watches the connector presence
markers and shuts the process down once none remain (see IdleMonitor), so nothing
is resident when no agent is connected.
"""
from __future__ import annotations

import logging
import os
import threading

from keepclue.adapters.embedding.async_embedding_scheduler import AsyncEmbeddingScheduler
from keepclue.adapters.mcp.connector_liveness import ConnectorLiveness
from keepclue.adapters.mcp.idle_monitor import IdleMonitor
from keepclue.adapters.mcp.run_paths import connectors_dir, run_dir
from keepclue.adapters.mcp.server import build_mcp
from keepclue.adapters.session.meta_session_provider import MetaSessionProvider
from keepclue.application.ports.embedder import TextEmbedder
from keepclue.application.project_gate import ProjectGate
from keepclue.application.use_cases.remember_memory import RememberMemoryUseCaseImpl
from keepclue.infrastructure.composition import build_container
from keepclue.infrastructure.config import Config
from keepclue.infrastructure.dimension_guard import verify_store_dimension
from keepclue.infrastructure.logging_config import configure_logging

_log = logging.getLogger("keepclue.service")


def main() -> None:
    configure_logging()
    config = Config.from_env()
    # The session id is owned by each agent's connector and arrives as request
    # metadata; the service just reads it (see MetaSessionProvider).
    session_provider = MetaSessionProvider()
    container = build_container(config, session_provider=session_provider)
    # Fail fast if the configured embedder's dimension disagrees with the store's baked one
    # (e.g. KEEPCLUE_EMBEDDER switched without a reindex) — otherwise the mismatch surfaces only
    # deep, as a CHECK violation on write or a sqlite-vec error on query.
    verify_store_dimension(container.embedding_queue, container.embedder.dim)
    # The service is long-running, so it embeds OFF the hot path: swap the inline
    # scheduler for the async worker pool and rewire the write use case to it. Recovery
    # is automatic — the workers drain the DB's pending rows on start.
    scheduler = AsyncEmbeddingScheduler(
        container.embedder,
        container.embedding_queue,
        workers=config.embed_workers,
        queue_max=config.embed_queue_max,
        max_retries=config.embed_max_retries,
    )
    container.scheduler = scheduler
    container.remember = RememberMemoryUseCaseImpl(
        container.repository, scheduler, container.embedder, session_provider,
        ProjectGate(container.projects),
    )
    scheduler.start()
    _log.info(
        "service up: embedder=%s dim=%d workers=%d on %s:%d (encode runs on the embed worker, off the write path)",
        config.embedder, container.embedder.dim, config.embed_workers, config.host, config.port,
    )
    mcp = build_mcp(container)
    _start_idle_monitor(config, scheduler, container.embedder)
    mcp.run(transport="streamable-http", host=config.host, port=config.port)


def _start_idle_monitor(
    config: Config, scheduler: AsyncEmbeddingScheduler, embedder: TextEmbedder
) -> None:
    monitor = IdleMonitor(
        ConnectorLiveness(connectors_dir(config)),
        on_idle=lambda: _shutdown(config, scheduler, embedder),
        grace_seconds=config.idle_grace_seconds,
        interval_seconds=config.idle_check_interval_seconds,
    )
    threading.Thread(target=monitor.run, name="keepclue-idle-monitor", daemon=True).start()


def _shutdown(
    config: Config, scheduler: AsyncEmbeddingScheduler, embedder: TextEmbedder
) -> None:
    # Fires only when no connector is alive → no in-flight requests and no new writes.
    # Finish embedding whatever is still pending (bounded by a timeout; the rest is
    # recovered on the next start). Committed data is durable in the SQLite WAL.
    scheduler.drain(config.embed_drain_timeout)
    scheduler.stop()
    # Workers were asked to stop; unload the idle pool. A straggler still mid-encode keeps
    # its leased slot (it self-unloads on return), and any session still loaded dies with
    # the os._exit below — so this never double-unloads.
    _close_embedder(embedder)
    try:
        (run_dir(config) / "service.pid").unlink()
    except FileNotFoundError:
        pass
    os._exit(0)


def _close_embedder(embedder: TextEmbedder) -> None:
    """Free the embedder's pooled instances on shutdown. The pool lives in the ONNX
    embedder capability (its close()); the hash embedder has nothing to free."""
    close = getattr(embedder, "close", None)
    if callable(close):
        close()
