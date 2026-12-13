from pathlib import Path

from tools.check_index import find_problems, log_dates, main, parse_index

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
        "2026-01-01: link target ml/a.py does not exist",
        "2026-01-01: folder 'dsa' does not match link ml/a.py",
    ]
    assert main([str(tmp_path)]) == 1


def test_real_repository_is_consistent() -> None:
    assert find_problems(REPO) == []
