"""Check that the README index matches the learning log and links to real files.

Usage::

    python -m tools.check_index          # exits 1 and lists problems if any
    python -m tools.check_index --write  # regenerate the "By folder" section

Checks:

1. Every dated entry in ``log/LEARNING_LOG.md`` (``## YYYY-MM-DD (Day): ...``)
   has a row in the README "Index" table, and vice versa.
2. Every relative link in every Markdown file of the repository (README, learning
   log, paper notes) points to an existing file or folder. Code blocks and inline
   code are ignored, and web links are not fetched.
3. The folder column matches the first path segment of the link.
4. The generated "By folder" section (between ``<!-- by-folder:start -->`` and
   ``<!-- by-folder:end -->``) matches the index. Regenerate it with ``--write``.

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
LINK = re.compile(r"\]\(([^)\s]+)\)")  # the target of [text](target), also when nested in a badge
INLINE_CODE = re.compile(r"`[^`]*`")
SKIP_DIRS = {"venv", "env", "node_modules"}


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


START, END = "<!-- by-folder:start -->", "<!-- by-folder:end -->"
FOLDER_ORDER = ("nlp", "ml", "dsa", "papers", "tools")


def render_by_folder(rows: list[IndexRow]) -> str:
    """Markdown list of entries grouped by folder, oldest first within each group.

    Entries that revisit the same file are listed once, under their first date.
    """
    groups: dict[str, list[IndexRow]] = {}
    seen: set[str] = set()
    for r in sorted(rows, key=lambda r: r.date):
        if r.link not in seen:
            seen.add(r.link)
            groups.setdefault(r.folder, []).append(r)
    order = [f for f in FOLDER_ORDER if f in groups] + sorted(set(groups) - set(FOLDER_ORDER))
    lines = [START]
    for folder in order:
        lines.append(f"**{folder}/**")
        lines += [f"- [{Path(r.link).name}]({r.link}): {r.topic}" for r in groups[folder]]
        lines.append("")
    lines.append(END)
    return "\n".join(lines)


def current_by_folder(readme: str) -> str | None:
    """The existing generated section, markers included, or None if absent."""
    if START not in readme or END not in readme:
        return None
    return readme[readme.index(START) : readme.index(END) + len(END)]


def broken_links(root: Path) -> list[str]:
    """Relative links in the repository's Markdown files whose target is missing."""
    problems = []
    for md in sorted(root.rglob("*.md")):
        parts = md.relative_to(root).parts
        if any(part.startswith(".") or part in SKIP_DIRS for part in parts):
            continue
        in_code_block = False
        for number, line in enumerate(md.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("```"):
                in_code_block = not in_code_block
            if in_code_block:
                continue
            for target in LINK.findall(INLINE_CODE.sub("", line)):
                path = target.split("#", 1)[0]
                if not path or "://" in path or path.startswith("mailto:"):
                    continue
                if not (md.parent / path).exists():
                    problems.append(f"{'/'.join(parts)}:{number}: broken link {target}")
    return problems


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
        if r.link.split("/", 1)[0] != r.folder:
            problems.append(f"{r.date}: folder '{r.folder}' does not match link {r.link}")
    readme = (root / "README.md").read_text(encoding="utf-8")
    if current_by_folder(readme) != render_by_folder(rows):
        problems.append("'By folder' section is missing or stale; run with --write")
    return problems + broken_links(root)


def write_by_folder(root: Path) -> None:
    """Insert or refresh the generated section, just before '## Run locally'."""
    path = root / "README.md"
    readme = path.read_text(encoding="utf-8")
    block = render_by_folder(parse_index(readme))
    if (old := current_by_folder(readme)) is not None:
        readme = readme.replace(old, block)
    else:
        readme = readme.replace("## Run locally", f"## By folder\n\n{block}\n\n## Run locally", 1)
    path.write_text(readme, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = list(argv or [])
    write = "--write" in args
    paths = [a for a in args if a != "--write"]
    root = Path(paths[0]) if paths else Path(__file__).resolve().parent.parent
    if write:
        write_by_folder(root)
    problems = find_problems(root)
    for p in problems:
        print(p, file=sys.stderr)
    if not problems:
        print("README index matches the learning log, and all relative links work.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
