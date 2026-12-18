import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def test_tag_pipeline_uses_utc_and_emits_only_the_version(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools" / "release_version.py"
    today = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        input=f"0.4.0\n{today}\n{today}.2\n",
        capture_output=True,
        text=True,
        check=True,
    )
    after = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    expected = {f"{today}.3\n"}
    if after != today:  # The subprocess may have crossed midnight UTC.
        expected.add(after + "\n")
    assert result.stdout in expected
