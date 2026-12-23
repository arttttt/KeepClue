"""The per-client installers at the real boundary.

The CLI-based installers (claude-code/codex) shell out to the client's own binary, so
they are exercised with a fake runner that records the argv. The file-based installers
(kimi-code/cursor/windsurf/opencode) write to a temp home and are checked for an
idempotent, non-destructive upsert.
"""
import json

import pytest

from keepclue.adapters.setup.client_registry import build_installers
from keepclue.adapters.setup.mcp_servers_json_installer import McpServersJsonInstaller
from keepclue.adapters.setup.opencode_installer import OpencodeInstaller

_ARGV = ["/opt/bin/keepclue-mcp"]


class _FakeRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.code = 0

    def run(self, argv: list[str]) -> int:
        self.calls.append(argv)
        return self.code


def _registered(name, runner, home, env):
    installers = build_installers(connector_argv=_ARGV, runner=runner, home=home, env=env)
    return next(installer for installer in installers if installer.name == name)


@pytest.mark.parametrize("client, command", [
    ("claude-code", "claude mcp add --transport stdio --scope user mnemo -- /opt/bin/keepclue-mcp"),
    ("codex", "codex mcp add mnemo -- /opt/bin/keepclue-mcp"),
])
def test_a_client_with_its_own_command_is_wired_with_it(tmp_path, client, command):
    runner = _FakeRunner()
    installer = _registered(client, runner, tmp_path, env={})

    assert installer.install().status == "ok"
    assert runner.calls == [command.split()]

    runner.code = 3
    failed = installer.install()
    assert failed.status == "failed" and "3" in failed.message


def test_windsurf_is_wired_in_the_file_it_reads(tmp_path):
    _registered("windsurf", _FakeRunner(), tmp_path, env={}).install()

    config = tmp_path / ".codeium" / "windsurf" / "mcp_config.json"
    assert "mnemo" in json.loads(config.read_text())["mcpServers"]


def test_subprocess_runner_returns_nonzero_for_a_missing_binary():
    # The named `keepclue setup <client>` path runs the client's binary without detect(),
    # so a missing binary must surface as a non-zero code, not a raised OSError/traceback.
    from keepclue.adapters.setup.command_runner import SubprocessCommandRunner

    code = SubprocessCommandRunner().run(["mnemo-no-such-client-binary-zzqqx"])
    assert code != 0


def test_mcp_servers_json_creates_and_preserves_other_servers(tmp_path):
    config = tmp_path / ".cursor" / "mcp.json"
    installer = McpServersJsonInstaller("cursor", config, "mnemo", ["/opt/bin/keepclue-mcp", "--x"])

    installer.install()
    data = json.loads(config.read_text())
    assert data["mcpServers"]["mnemo"] == {"command": "/opt/bin/keepclue-mcp", "args": ["--x"]}

    # A pre-existing, unrelated server must survive a (re-)install.
    config.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    installer.install()
    data = json.loads(config.read_text())
    assert "other" in data["mcpServers"] and "mnemo" in data["mcpServers"]


def test_opencode_installer_uses_local_schema_and_preserves_keys(tmp_path):
    config = tmp_path / ".config" / "opencode" / "opencode.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"$schema": "https://opencode.ai/config.json"}))

    OpencodeInstaller("opencode", config, "mnemo", ["/opt/bin/keepclue-mcp"]).install()
    data = json.loads(config.read_text())
    assert data["$schema"] == "https://opencode.ai/config.json"  # preserved
    assert data["mcp"]["mnemo"] == {
        "type": "local",
        "command": ["/opt/bin/keepclue-mcp"],
        "enabled": True,
    }


def test_opencode_installer_follows_a_file_in_opencode_2_shape(tmp_path):
    # OpenCode 2 keeps servers under mcp.servers; a version-1 entry of the same name
    # would conflict with the new one, so it goes.
    config = tmp_path / "opencode.json"
    remote = {"type": "remote", "url": "https://example.com/mcp"}
    config.write_text(json.dumps({"mcp": {
        "mnemo": {"type": "local", "command": ["uv", "run", "keepclue-mcp"], "enabled": True},
        "servers": {"other": remote},
    }}))

    OpencodeInstaller("opencode", config, "mnemo", ["/opt/bin/keepclue-mcp"]).install()

    assert json.loads(config.read_text())["mcp"] == {"servers": {
        "other": remote,
        "mnemo": {"type": "local", "command": ["/opt/bin/keepclue-mcp"]},
    }}
