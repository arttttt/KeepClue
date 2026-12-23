"""Permission rules written into each client's own config, against a temp home.

Every adapter must add mnemo's rules, keep the rest of the file, leave the file
untouched when the rules are already there, and write nothing to a file it cannot
safely change.
"""
import json

import pytest

from keepclue.adapters.setup.claude_permission_rules import ClaudePermissionRules
from keepclue.adapters.setup.client_registry import build_installers
from keepclue.adapters.setup.install_result import InstallResult
from keepclue.adapters.setup.opencode_permission_rules import ALREADY_ALLOWED, OpencodePermissionRules
from keepclue.adapters.setup.permission_rules import ADDED, PRESENT, RulesNotWritten
from keepclue.adapters.setup.with_permission_rules import WithPermissionRules


def _snapshot(path):
    return path.read_bytes(), path.stat().st_mtime_ns


# --- Claude Code: ~/.claude/settings.json -------------------------------------------


def test_claude_rules_allow_every_tool_and_ask_before_deletes(tmp_path):
    settings = tmp_path / ".claude" / "settings.json"

    note = ClaudePermissionRules(settings, "mnemo").apply()

    assert note == ADDED
    assert json.loads(settings.read_text()) == {"permissions": {
        "allow": ["mcp__mnemo__*"],
        "ask": ["mcp__mnemo__delete*"],
    }}


def test_claude_rules_keep_the_other_settings_and_rules(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "model": "opus",
        "permissions": {"allow": ["Bash(git status)"], "deny": ["Read(./.env)"]},
    }))

    ClaudePermissionRules(settings, "mnemo").apply()

    assert json.loads(settings.read_text()) == {
        "model": "opus",
        "permissions": {
            "allow": ["Bash(git status)", "mcp__mnemo__*"],
            "deny": ["Read(./.env)"],
            "ask": ["mcp__mnemo__delete*"],
        },
    }


def test_claude_rules_already_in_place_leave_the_file_untouched(tmp_path):
    settings = tmp_path / "settings.json"
    rules = ClaudePermissionRules(settings, "mnemo")
    rules.apply()
    before = _snapshot(settings)

    assert rules.apply() == PRESENT
    assert _snapshot(settings) == before


def test_claude_rules_add_only_the_missing_one(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"permissions": {"allow": ["mcp__mnemo__*"]}}))

    assert ClaudePermissionRules(settings, "mnemo").apply() == ADDED
    assert json.loads(settings.read_text())["permissions"] == {
        "allow": ["mcp__mnemo__*"],
        "ask": ["mcp__mnemo__delete*"],
    }


@pytest.mark.parametrize("content", [
    "{not json",
    "[]",
    json.dumps({"permissions": ["mcp__mnemo__*"]}),
    json.dumps({"permissions": {"ask": "mcp__mnemo__delete*"}}),
])
def test_claude_rules_refuse_settings_they_cannot_change_safely(tmp_path, content):
    settings = tmp_path / "settings.json"
    settings.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        ClaudePermissionRules(settings, "mnemo").apply()

    assert settings.read_text() == content
    assert json.loads(refused.value.snippet) == {"permissions": {
        "allow": ["mcp__mnemo__*"],
        "ask": ["mcp__mnemo__delete*"],
    }}


def test_claude_settings_follow_claude_config_dir(tmp_path):
    custom = tmp_path / "claude-config"
    claude = next(
        installer
        for installer in build_installers(
            connector_argv=["/opt/bin/keepclue-mcp"], runner=_Runner(0), home=tmp_path,
            env={"CLAUDE_CONFIG_DIR": str(custom)},
        )
        if installer.name == "claude-code"
    )

    claude.install()

    assert (custom / "settings.json").exists()
    assert not (tmp_path / ".claude").exists()


# --- OpenCode: opencode.json -----------------------------------------------------------

_OPENCODE_KEYS = [("mnemo_*", "allow"), ("mnemo_delete*", "ask")]


def test_opencode_rules_allow_every_tool_and_ask_before_deletes(tmp_path):
    config = tmp_path / "opencode.json"

    note = OpencodePermissionRules(config, "mnemo").apply()

    assert note == ADDED
    assert list(json.loads(config.read_text())["permission"].items()) == _OPENCODE_KEYS


def test_opencode_rules_go_last_and_keep_everything_else(tmp_path):
    # OpenCode applies the last matching key, so mnemo's keys must follow a broader one
    # such as "*", and the ask rule for deletes must follow the allow rule.
    config = tmp_path / "opencode.json"
    config.write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "mcp": {"mnemo": {"type": "local", "command": ["keepclue-mcp"], "enabled": True}},
        "permission": {"mnemo_delete*": "ask", "edit": "ask", "*": "ask", "mnemo_*": "allow"},
    }))

    assert OpencodePermissionRules(config, "mnemo").apply() == ADDED

    data = json.loads(config.read_text())
    assert data["$schema"] == "https://opencode.ai/config.json"
    assert data["mcp"] == {"mnemo": {"type": "local", "command": ["keepclue-mcp"], "enabled": True}}
    assert list(data["permission"].items()) == [("edit", "ask"), ("*", "ask"), *_OPENCODE_KEYS]


@pytest.mark.parametrize("word", ["ask", "deny"])
def test_opencode_rules_spell_out_a_one_word_permission(tmp_path, word):
    # OpenCode reads `"permission": "ask"` as `{"*": "ask"}`.
    config = tmp_path / "opencode.json"
    config.write_text(json.dumps({"permission": word}))

    OpencodePermissionRules(config, "mnemo").apply()

    assert list(json.loads(config.read_text())["permission"].items()) == [
        ("*", word), *_OPENCODE_KEYS
    ]


@pytest.mark.parametrize("own", [
    {"mnemo_*": "deny"},
    {"mnemo_*": "ask"},
    {"mnemo_*": {"*": "ask"}},
    {"mnemo_delete*": "allow"},
])
def test_opencode_rules_leave_a_rule_the_user_set_for_the_same_tools(tmp_path, own):
    # Moving mnemo's allow after the user's deny would lift it, since the last match wins.
    config = tmp_path / "opencode.json"
    content = json.dumps({"permission": {"edit": "ask", **own}})
    config.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        OpencodePermissionRules(config, "mnemo").apply()

    assert config.read_text() == content
    assert next(iter(own)) in refused.value.reason


def test_opencode_rules_leave_a_permission_that_allows_everything(tmp_path):
    config = tmp_path / "opencode.json"
    config.write_text(json.dumps({"permission": "allow"}))
    before = _snapshot(config)

    assert OpencodePermissionRules(config, "mnemo").apply() == ALREADY_ALLOWED
    assert _snapshot(config) == before


def test_opencode_rules_already_in_place_leave_the_file_untouched(tmp_path):
    config = tmp_path / "opencode.json"
    rules = OpencodePermissionRules(config, "mnemo")
    rules.apply()
    before = _snapshot(config)

    assert rules.apply() == PRESENT
    assert _snapshot(config) == before


@pytest.mark.parametrize("content", [
    "{not json",
    json.dumps({"permission": ["mnemo_*"]}),
    json.dumps({"permission": "sometimes"}),
])
def test_opencode_rules_refuse_a_config_they_cannot_change_safely(tmp_path, content):
    config = tmp_path / "opencode.json"
    config.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        OpencodePermissionRules(config, "mnemo").apply()

    assert config.read_text() == content
    assert list(json.loads(refused.value.snippet)["permission"].items()) == _OPENCODE_KEYS


_OPENCODE_2_RULES = [
    {"action": "mnemo_*", "resource": "*", "effect": "allow"},
    {"action": "mnemo_delete*", "resource": "*", "effect": "ask"},
]


def test_opencode_2_rules_go_last_in_its_permissions_list(tmp_path):
    # OpenCode 2 places its own `permissions` list after the converted version-1
    # `permission` keys, so a broader rule in the list would override mnemo's keys there.
    config = tmp_path / "opencode.json"
    ask_everything = {"action": "*", "resource": "*", "effect": "ask"}
    config.write_text(json.dumps({
        "permission": {"edit": "ask"},
        "permissions": [_OPENCODE_2_RULES[0], ask_everything],
    }))

    assert OpencodePermissionRules(config, "mnemo").apply() == ADDED

    data = json.loads(config.read_text())
    assert data["permissions"] == [ask_everything, *_OPENCODE_2_RULES]
    assert data["permission"] == {"edit": "ask"}


def test_opencode_2_rules_leave_a_rule_the_user_set_for_the_same_tools(tmp_path):
    config = tmp_path / "opencode.json"
    content = json.dumps({"permissions": [{"action": "mnemo_*", "resource": "*", "effect": "deny"}]})
    config.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        OpencodePermissionRules(config, "mnemo").apply()

    assert config.read_text() == content
    assert '"effect": "deny"' in refused.value.reason


def test_opencode_2_rules_leave_a_version_1_rule_the_user_set_in_the_same_file(tmp_path):
    # Someone moving to OpenCode 2 may keep the old `permission` beside the new list;
    # OpenCode 2 places the list after it, so a list rule would override their deny.
    config = tmp_path / "opencode.json"
    content = json.dumps({"permission": {"mnemo_*": "deny"}, "permissions": []})
    config.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        OpencodePermissionRules(config, "mnemo").apply()

    assert config.read_text() == content
    assert "mnemo_*" in refused.value.reason


def test_opencode_2_rules_already_in_place_leave_the_file_untouched(tmp_path):
    config = tmp_path / "opencode.json"
    config.write_text(json.dumps({"permissions": _OPENCODE_2_RULES}))
    before = _snapshot(config)

    assert OpencodePermissionRules(config, "mnemo").apply() == PRESENT
    assert _snapshot(config) == before


def test_opencode_2_rules_refuse_a_permissions_value_that_is_not_a_list(tmp_path):
    config = tmp_path / "opencode.json"
    content = json.dumps({"permissions": {"mnemo_*": "allow"}})
    config.write_text(content)

    with pytest.raises(RulesNotWritten) as refused:
        OpencodePermissionRules(config, "mnemo").apply()

    assert config.read_text() == content
    assert json.loads(refused.value.snippet) == {"permissions": _OPENCODE_2_RULES}


def test_opencode_setup_wires_the_server_and_its_rules_in_one_file(tmp_path):
    opencode = next(
        installer
        for installer in build_installers(
            connector_argv=["/opt/bin/keepclue-mcp"], runner=_Runner(0), home=tmp_path, env={},
        )
        if installer.name == "opencode"
    )

    result = opencode.install()

    config = tmp_path / ".config" / "opencode" / "opencode.json"
    assert result.status == "ok" and result.message == ADDED
    data = json.loads(config.read_text())
    assert data["mcp"]["mnemo"]["command"] == ["/opt/bin/keepclue-mcp"]
    assert list(data["permission"].items()) == _OPENCODE_KEYS


# --- Wiring a server and writing its rules together ----------------------------------


class _Runner:
    def __init__(self, code):
        self.code = code

    def run(self, argv):
        return self.code


class _Installer:
    def __init__(self, status, message="", installed=True, target="claude mcp add mnemo"):
        self._result = InstallResult("claude-code", status, target, message)
        self._installed = installed

    name = "claude-code"

    def detect(self):
        return self._installed

    def describe(self):
        return "run `claude mcp add mnemo`"

    def install(self):
        return self._result


def test_rules_are_written_even_when_wiring_the_server_fails(tmp_path):
    # `claude mcp add` refuses a server that is already there; a re-run still adds the rules.
    settings = tmp_path / "settings.json"
    installer = WithPermissionRules(
        _Installer("failed", "`claude` exited with 1"), ClaudePermissionRules(settings, "mnemo")
    )

    result = installer.install()

    assert result.status == "failed"
    assert result.target == f"claude mcp add mnemo; {settings}"
    assert result.message == f"`claude` exited with 1; {ADDED}"
    assert "mcp__mnemo__*" in json.loads(settings.read_text())["permissions"]["allow"]


def test_a_file_that_holds_the_server_and_the_rules_is_named_once(tmp_path):
    # OpenCode keeps its servers and its permission rules in one opencode.json.
    config = tmp_path / "opencode.json"
    wired = _Installer("ok", target=str(config))

    result = WithPermissionRules(wired, OpencodePermissionRules(config, "mnemo")).install()

    assert result.target == str(config)


def test_a_client_that_is_not_installed_gets_no_config_created(tmp_path):
    # `keepclue setup claude-code` on a machine without Claude Code: the `claude` binary is
    # missing, and ~/.claude/settings.json must not be created for it.
    settings = tmp_path / ".claude" / "settings.json"
    missing = _Installer("failed", "`claude` exited with 127", installed=False)

    result = WithPermissionRules(missing, ClaudePermissionRules(settings, "mnemo")).install()

    assert result == missing.install()
    assert not settings.parent.exists()


def test_a_config_that_cannot_be_read_fails_this_client_without_raising(tmp_path):
    settings = tmp_path / "settings.json"
    settings.mkdir()  # a directory where the file should be

    result = WithPermissionRules(_Installer("ok"), ClaudePermissionRules(settings, "mnemo")).install()

    assert result.status == "failed"
    assert result.message.startswith("permission rules not written: ")


def test_rules_that_cannot_be_written_fail_the_install_and_say_what_to_add(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{not json")
    installer = WithPermissionRules(_Installer("ok"), ClaudePermissionRules(settings, "mnemo"))

    result = installer.install()

    assert result.status == "failed"
    assert str(settings) in result.message and "mcp__mnemo__delete*" in result.message
    assert settings.read_text() == "{not json"


def test_the_plan_names_the_server_command_and_the_rules(tmp_path):
    settings = tmp_path / "settings.json"
    installer = WithPermissionRules(_Installer("ok"), ClaudePermissionRules(settings, "mnemo"))

    plan = installer.describe()

    assert plan.startswith("run `claude mcp add mnemo`; ")
    assert "allow mcp__mnemo__*" in plan and "ask mcp__mnemo__delete*" in plan
    assert not settings.exists()
