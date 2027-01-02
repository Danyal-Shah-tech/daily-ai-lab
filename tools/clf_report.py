"""Classification report from a predictions CSV: per-class P/R/F1, averages, confusion matrix.

Usage::

    python -m tools.clf_report preds.csv                       # columns: y_true,y_pred
    python -m tools.clf_report preds.csv --true label --pred prediction
    python -m tools.clf_report preds.csv --json

Labels are treated as strings, so it works for text classes ("spam", "ham") and
integer ids alike. Written from scratch with the standard library only; the
tests check every number against scikit-learn.

Averages:

- **macro**: unweighted mean over classes (every class counts equally);
- **weighted**: mean weighted by each class's support;
- **micro**: computed from pooled TP/FP/FN; for single-label data it equals accuracy.

A class with no predictions has precision 0 (scikit-learn's ``zero_division=0``).

A row with an empty or missing cell, or with more cells than the header, is an error and not
a class of its own. Scoring such rows would give a believable but wrong report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClassScore:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def report(y_true: list[str], y_pred: list[str]) -> dict:
    """Compute per-class scores, macro/weighted/micro averages, accuracy and confusion."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("need equal-length, non-empty label lists")
    labels = sorted(set(y_true) | set(y_pred))
    pairs = Counter(zip(y_true, y_pred, strict=True))
    support = Counter(y_true)
    predicted = Counter(y_pred)
    classes = []
    for lab in labels:
        tp = pairs[(lab, lab)]
        p, r, f = _prf(tp, predicted[lab] - tp, support[lab] - tp)
        classes.append(ClassScore(lab, p, r, f, support[lab]))
    n = len(y_true)
    correct = sum(pairs[(lab, lab)] for lab in labels)
    macro = {
        k: sum(getattr(c, k) for c in classes) / len(classes) for k in ("precision", "recall", "f1")
    }
    weighted = {
        k: sum(getattr(c, k) * c.support for c in classes) / n
        for k in ("precision", "recall", "f1")
    }
    micro_p, micro_r, micro_f = _prf(correct, n - correct, n - correct)
    return {
        "labels": labels,
        "classes": classes,
        "accuracy": correct / n,
        "macro": macro,
        "weighted": weighted,
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f},
        "confusion": [[pairs[(t, p)] for p in labels] for t in labels],
    }


def read_columns(path: Path, names: list[str]) -> list[list[str]]:
    """The named columns of a CSV with a header. Errors say which line is at fault."""
    columns: list[list[str]] = [[] for _ in names]
    with path.open(newline="", encoding="utf-8-sig") as fh:  # Excel writes a byte-order mark
        reader = csv.DictReader(fh)
        if missing := [name for name in names if name not in (reader.fieldnames or [])]:
            raise ValueError(f"no column named {', '.join(missing)} in {path.name}")
        for row in reader:
            if None in row:  # an unquoted comma in a text cell moves all later cells along
                raise ValueError(f"line {reader.line_num}: more cells than the header")
            for column, name in zip(columns, names, strict=True):
                if not (value := (row[name] or "").strip()):
                    raise ValueError(f"line {reader.line_num}: no value for {name}")
                column.append(value)
    return columns


def format_text(rep: dict) -> str:
    width = max(8, *(len(lab) for lab in rep["labels"]))
    lines = [f"{'class':<{width}} {'prec':>6} {'rec':>6} {'f1':>6} {'n':>6}"]
    for c in rep["classes"]:
        lines.append(
            f"{c.label:<{width}} {c.precision:6.3f} {c.recall:6.3f} {c.f1:6.3f} {c.support:6d}"
        )
    for name in ("macro", "weighted", "micro"):
        a = rep[name]
        lines.append(f"{name:<{width}} {a['precision']:6.3f} {a['recall']:6.3f} {a['f1']:6.3f}")
    lines.append(f"accuracy: {rep['accuracy']:.3f}")
    lines.append("confusion (rows = true, cols = predicted): " + " ".join(rep["labels"]))
    lines += ["  " + " ".join(f"{v:>4d}" for v in row) for row in rep["confusion"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classification report from a predictions CSV.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--true", default="y_true", help="column with gold labels")
    parser.add_argument("--pred", default="y_pred", help="column with predicted labels")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        y_true, y_pred = read_columns(args.csv, [args.true, args.pred])
        rep = report(y_true, y_pred)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if args.json:
        rep = rep | {"classes": [asdict(c) for c in rep["classes"]]}
        print(json.dumps(rep, indent=2))
    else:
        print(format_text(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
