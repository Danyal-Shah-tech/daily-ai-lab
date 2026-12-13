"""Check that the README index matches the learning log and links to real files.

Usage::

    python -m tools.check_index          # exits 1 and lists problems if any

Checks:

1. Every dated entry in ``log/LEARNING_LOG.md`` (``## YYYY-MM-DD (Day): ...``)
   has a row in the README "Index" table, and vice versa.
2. Every relative link in the index points to an existing file.
3. The folder column matches the first path segment of the link.

The test suite runs this against the real repository, so CI fails when an
entry is added without updating the index.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROW = re.compile(
    r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|(.+?)\|\s*([\w-]+)\s*\|\s*\[[^\]]*\]\(([^)]+)\)\s*\|$"
)
LOG_HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2}) \(\w+\): (.+)$")


@dataclass(frozen=True)
class IndexRow:
    date: str
    topic: str
    folder: str
    link: str


def parse_index(readme: str) -> list[IndexRow]:
    """Return the rows of the table under the ``## Index`` heading."""
    section = readme.split("## Index", 1)[-1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if m := ROW.match(line.strip()):
            rows.append(IndexRow(m[1], m[2].strip(), m[3], m[4]))
    return rows


def log_dates(log: str) -> set[str]:
    """Dates of the dated entries in the learning log."""
    return {m[1] for line in log.splitlines() if (m := LOG_HEADING.match(line))}


def find_problems(root: Path) -> list[str]:
    """List every inconsistency between README, log and files under ``root``."""
    rows = parse_index((root / "README.md").read_text(encoding="utf-8"))
    logged = log_dates((root / "log" / "LEARNING_LOG.md").read_text(encoding="utf-8"))
    indexed = {r.date for r in rows}
    problems = [f"{d}: in learning log but not in README index" for d in sorted(logged - indexed)]
    problems += [f"{d}: in README index but not in learning log" for d in sorted(indexed - logged)]
    for r in rows:
        if r.link.startswith(("http://", "https://")):
            continue
        if not (root / r.link).is_file():
            problems.append(f"{r.date}: link target {r.link} does not exist")
        if r.link.split("/", 1)[0] != r.folder:
            problems.append(f"{r.date}: folder '{r.folder}' does not match link {r.link}")
    return problems


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    problems = find_problems(root)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print("README index is consistent with the learning log.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
