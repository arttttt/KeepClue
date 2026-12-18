"""Print the next UTC release tag, reading existing Git tags one per line."""

import re
import sys
from collections.abc import Iterable
from datetime import date, datetime, timezone


def next_tag(day: date, tags: Iterable[str]) -> str:
    base = day.strftime("%Y.%m.%d")
    pattern = re.compile(rf"{re.escape(base)}(?:\.([0-9]+))?")
    highest = -1
    for tag in tags:
        match = pattern.fullmatch(tag.strip())
        if match:
            highest = max(highest, int(match.group(1) or 0))
    return base if highest == -1 else f"{base}.{highest + 1}"


if __name__ == "__main__":
    print(next_tag(datetime.now(timezone.utc).date(), sys.stdin))
