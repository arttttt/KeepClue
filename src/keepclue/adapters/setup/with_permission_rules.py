"""A client installer that also writes KeepClue's permission rules for that client.

Wraps any ClientInstaller: wiring the server is the wrapped installer's job, and the
rules come after it. They are written even when the wiring fails, as long as the client
is installed: `claude mcp add` refuses a server that is already there, and a re-run of
setup on a machine that has KeepClue wired is how the rules get added. A client that is
not installed gets no config file created for it. The result is "failed" when either
step is, and a file the rules cannot go into fails this client only. Its target names
what was run or written, a file once even when the server and the rules share it.
"""
from __future__ import annotations

from keepclue.adapters.setup.client_installer import ClientInstaller
from keepclue.adapters.setup.install_result import InstallResult
from keepclue.adapters.setup.permission_rules import PermissionRules, RulesNotWritten


class WithPermissionRules:
    def __init__(self, installer: ClientInstaller, rules: PermissionRules) -> None:
        self._installer = installer
        self._rules = rules

    @property
    def name(self) -> str:
        return self._installer.name

    def detect(self) -> bool:
        return self._installer.detect()

    def describe(self) -> str:
        return f"{self._installer.describe()}; {self._rules.describe()}"

    def install(self) -> InstallResult:
        wired = self._installer.install()
        if wired.status != "ok" and not self._installer.detect():
            return wired
        status = wired.status
        try:
            note = self._rules.apply()
        except RulesNotWritten as refused:
            status = "failed"
            note = (
                f"permission rules not written: {refused.reason}. "
                f"The rules, to add to {self._rules.target} by hand:\n{refused.snippet}"
            )
        except (OSError, ValueError) as error:
            status = "failed"
            note = f"permission rules not written: {error}"
        message = "; ".join(part for part in (wired.message, note) if part)
        targets = dict.fromkeys((wired.target, str(self._rules.target)))
        return InstallResult(wired.client, status, "; ".join(targets), message)
