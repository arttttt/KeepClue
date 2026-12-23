"""`keepclue-launcher`: what the connector asks of Python, one short process at a time.

The connector is not written in Python and stays for as long as its agent, so it keeps no
copy of anything this package already knows. ``profile`` tells it where the service is and
how to introduce itself; ``start`` brings the service up. An internal command: the connector
next to it is its only user, so the output may change with any release.
"""
from __future__ import annotations

import json
import sys

from keepclue.adapters.mcp.instructions import SERVER_INSTRUCTIONS, SERVER_NAME
from keepclue.adapters.mcp.launcher import ensure_service_running
from keepclue.adapters.mcp.run_paths import connectors_dir, run_dir
from keepclue.adapters.session.in_process_session_provider import InProcessSessionProvider
from keepclue.adapters.session.meta_session_provider import SESSION_META_KEY
from keepclue.infrastructure.config import Config
from keepclue.infrastructure.package_version import installed_version
from keepclue.infrastructure.private_files import private_directory

_MAX_REASON = 300  # characters; an agent reads this line


def _profile() -> dict:
    config = Config.from_env()
    private_directory(run_dir(config))
    private_directory(connectors_dir(config))
    return {
        "host": config.host,
        "port": config.port,
        "connectors_dir": str(connectors_dir(config)),
        "session_id": InProcessSessionProvider().current_session_id(),
        "session_meta_key": SESSION_META_KEY,
        "name": SERVER_NAME,
        "version": installed_version(),
        "instructions": SERVER_INSTRUCTIONS,
    }


def _one_line(error: Exception) -> str:
    text = " ".join(str(error).split()) or type(error).__name__
    return text if len(text) <= _MAX_REASON else text[: _MAX_REASON - 1] + "…"


def main() -> None:
    command = sys.argv[1:]
    if command == ["profile"]:
        try:
            print(json.dumps(_profile()))
        except Exception as error:  # noqa: BLE001 — the connector shows this line as it is
            sys.exit(f"KeepClue cannot start: {_one_line(error)}")
    elif command == ["start"]:
        try:
            ensure_service_running(Config.from_env())
        except Exception as error:  # noqa: BLE001 — the agent reads this line as it is
            sys.exit(f"KeepClue service failed to start: {_one_line(error)}")
    else:
        sys.exit("usage: keepclue-launcher profile|start")
