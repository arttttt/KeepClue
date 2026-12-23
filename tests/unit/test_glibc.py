import os

import pytest

from tools.bundle.activate import check_glibc
from tools.glibc import needed_by


def test_only_what_the_file_cannot_do_without_counts():
    """What it defines itself, other libraries and weak versions do not raise the need."""
    assert needed_by("""
Version definition section '.gnu.version_d' contains 1 entry:
  0x0010: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: GLIBC_2.99

Version needs section '.gnu.version_r' contains 2 entries:
  0x0000: Version: 1  File: libc.so.6  Cnt: 3
  0x0010:   Name: GLIBC_2.9  Flags: none  Version: 4
  0x0020:   Name: GLIBC_2.38  Flags: none  Version: 3
  0x0030:   Name: GLIBC_2.39  Flags: WEAK  Version: 2
  0x0040: Version: 1  File: libstdc++.so.6  Cnt: 1
  0x0050:   Name: GLIBCXX_3.4.30  Flags: none  Version: 5
""") == (2, 38)


@pytest.mark.parametrize("system, refused", [("2.9", True), ("2.35", True), ("2.38", False)])
def test_a_system_too_old_for_the_libraries_is_refused(tmp_path, monkeypatch, system, refused):
    monkeypatch.setattr(os, "confstr", lambda name: f"glibc {system}")
    (tmp_path / "glibc").write_text("2.38")
    if refused:
        with pytest.raises(SystemExit, match=f"needs glibc 2.38 or newer.*{system}"):
            check_glibc(tmp_path)
    else:
        check_glibc(tmp_path)
