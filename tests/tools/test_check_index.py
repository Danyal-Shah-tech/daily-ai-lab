from pathlib import Path

from tools.check_index import (
    broken_links,
    current_by_folder,
    find_problems,
    log_dates,
    main,
    parse_index,
    render_by_folder,
)

REPO = Path(__file__).resolve().parents[2]

README = """# x

## Index

| Date | Topic | Folder | Link |
|---|---|---|---|
| 2026-01-02 | Thing two | ml | [b.py](ml/b.py) |
| 2026-01-01 | Thing one | dsa | [a.py](ml/a.py) |

## Run locally
"""

LOG = """# Learning Log

## Notes without a date
## 2026-01-03 (Sat): Something new
## 2026-01-02 (Fri): Thing two
## 2026-01-01 (Thu): Thing one
"""


def make_repo(tmp_path: Path) -> Path:
    (tmp_path / "log").mkdir()
    (tmp_path / "ml").mkdir()
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    (tmp_path / "log" / "LEARNING_LOG.md").write_text(LOG, encoding="utf-8")
    (tmp_path / "ml" / "b.py").write_text("", encoding="utf-8")
    return tmp_path


def test_parsing() -> None:
    rows = parse_index(README)
    assert [r.date for r in rows] == ["2026-01-02", "2026-01-01"]
    assert rows[0].folder == "ml" and rows[0].link == "ml/b.py"
    assert log_dates(LOG) == {"2026-01-01", "2026-01-02", "2026-01-03"}


def test_finds_missing_row_broken_link_and_folder_mismatch(tmp_path: Path) -> None:
    problems = find_problems(make_repo(tmp_path))
    assert problems == [
        "2026-01-03: in learning log but not in README index",
        "2026-01-01: folder 'dsa' does not match link ml/a.py",
        "'By folder' section is missing or stale; run with --write",
        "README.md:8: broken link ml/a.py",
    ]
    assert main([str(tmp_path)]) == 1


def test_real_repository_is_consistent() -> None:
    assert find_problems(REPO) == []


def test_render_groups_by_folder_dedupes_files_and_orders_by_date() -> None:
    rows = parse_index(
        README.replace(
            "|---|---|---|---|\n",
            "|---|---|---|---|\n| 2026-01-05 | Revisit of b | ml | [b.py](ml/b.py) |\n",
        )
    )
    block = render_by_folder(rows)
    assert block.count("](ml/b.py)") == 1  # file listed once
    assert "Revisit of b" not in block  # first appearance wins
    assert block.index("**ml/**") < block.index("**dsa/**")  # nlp, ml, dsa, papers, tools


def test_write_inserts_then_check_passes(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    (root / "log" / "LEARNING_LOG.md").write_text(
        "## 2026-01-02 (Fri): Thing two\n## 2026-01-01 (Thu): Thing one\n", encoding="utf-8"
    )
    readme = (root / "README.md").read_text(encoding="utf-8").replace("ml/a.py", "ml/b.py")
    (root / "README.md").write_text(readme.replace("| dsa |", "| ml |"), encoding="utf-8")
    assert current_by_folder(readme) is None
    assert main([str(root), "--write"]) == 0
    assert "## By folder" in (root / "README.md").read_text(encoding="utf-8")
    assert find_problems(root) == []


def test_broken_links_resolve_relative_to_each_file(tmp_path: Path) -> None:
    (tmp_path / "papers").mkdir()
    (tmp_path / "ml").mkdir()
    (tmp_path / "ml" / "b.py").write_text("", encoding="utf-8")
    (tmp_path / "papers" / "note.md").write_text(
        "[up](../ml/b.py) and [folder](../ml/)\n[wrong base](ml/b.py) [gone](gone.md#part)\n",
        encoding="utf-8",
    )
    assert broken_links(tmp_path) == [
        "papers/note.md:2: broken link ml/b.py",
        "papers/note.md:2: broken link gone.md#part",
    ]


def test_broken_links_ignores_code_web_links_anchors_and_hidden_folders(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "x.md").write_text("[a](missing.md)", encoding="utf-8")
    text = """[![badge](https://img.example/x.svg)](LICENSE)
[site](https://example.com) [mail](mailto:a@example.com) [here](#index)
Write `[text](target)` for a link.
```
[in a block](nowhere.md)
```
"""
    (tmp_path / "README.md").write_text(text, encoding="utf-8")
    assert broken_links(tmp_path) == []
    (tmp_path / "LICENSE").unlink()
    assert broken_links(tmp_path) == ["README.md:1: broken link LICENSE"]
