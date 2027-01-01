"""Is model B better than model A, or was it luck? Compare two sets of predictions.

Usage::

    python -m tools.compare_preds preds.csv                    # columns: y_true,model_a,model_b
    python -m tools.compare_preds preds.csv --a old --b new [--true label]
    python -m tools.compare_preds preds.csv --json

Both models must have been run on the same rows. That makes the comparison paired, and
rows where both are right or both are wrong say nothing about which is better. The tool
reports two things:

- **McNemar's exact test** on the rows where only one model is right. If the models were
  equally good, each of those rows would be a fair coin flip, so the p-value is the chance
  of a split at least this uneven (McNemar, 1947; the exact form uses the binomial).
- **Paired bootstrap intervals** for the difference in accuracy and macro F1: draw the
  same number of rows with replacement many times, always keeping a row's two predictions
  together, and take the middle 95% of the differences.

A high p-value does not show that the models are equally good. It can also mean that the
test set is too small to tell. Per-class scores for one model: ``tools.clf_report``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Counts = NDArray[np.int64]


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value, given the rows that only A or only B got right.

    >>> mcnemar_p(1, 9)
    0.021484375
    """
    n = only_a + only_b
    ways = tail = 1  # the number of ways to choose k of n, here for k = 0, and their sum
    for k in range(min(only_a, only_b)):
        ways = ways * (n - k) // (k + 1)  # from k to k + 1, much faster than math.comb each time
        tail += ways
    return min(1.0, 2 * tail / 2**n)


def _accuracy_and_f1(counts: Counts, true: Counts, pred: Counts, k: int) -> NDArray[np.float64]:
    """Accuracy and macro F1 for each row of ``counts``, as an array of shape (2, samples).

    ``counts[s, j]`` says how often sample ``s`` holds the cell ``(true[j], pred[j])``. As in
    ``clf_report``, a class counts if it occurs in the truth or the predictions of the sample.
    """
    weights = counts.astype(float)  # NumPy multiplies float matrices much faster than integers
    is_true, is_pred = np.eye(k)[true], np.eye(k)[pred]
    support, predicted = weights @ is_true, weights @ is_pred
    hits = weights @ (is_true * is_pred)
    size = support + predicted
    f1 = 2 * hits / np.maximum(size, 1)
    return np.array([hits.sum(axis=1) / support.sum(axis=1), f1.sum(axis=1) / (size > 0).sum(1)])


def compare(
    y_true: list[str], a: list[str], b: list[str], samples: int = 10_000, seed: int = 0
) -> dict:
    """Scores of both models, B minus A with 95% intervals, and McNemar's p-value."""
    if not len(y_true) == len(a) == len(b) or not y_true:
        raise ValueError("need three equal-length, non-empty label lists")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    labels = sorted({*y_true, *a, *b})
    index = {label: i for i, label in enumerate(labels)}
    # Rows with the same (true, a, b) are interchangeable, so resample their counts at once.
    cells = Counter(zip(y_true, a, b, strict=True))
    true, pred_a, pred_b = np.array([[index[label] for label in cell] for cell in cells]).T
    seen = np.array([list(cells.values())])
    drawn = np.random.default_rng(seed).multinomial(len(y_true), seen[0] / len(y_true), samples)

    def scores(counts: Counts) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        k = len(labels)
        return _accuracy_and_f1(counts, true, pred_a, k), _accuracy_and_f1(counts, true, pred_b, k)

    (now_a, now_b), (boot_a, boot_b) = scores(seen), scores(drawn)
    low, high = np.quantile(boot_b - boot_a, [0.025, 0.975], axis=1)
    only_a = sum(n for (t, p, q), n in cells.items() if p == t != q)
    only_b = sum(n for (t, p, q), n in cells.items() if q == t != p)
    metrics = {
        name: {
            "a": float(now_a[i, 0]),
            "b": float(now_b[i, 0]),
            "diff": float(now_b[i, 0] - now_a[i, 0]),
            "low": float(low[i]),
            "high": float(high[i]),
        }
        for i, name in enumerate(("accuracy", "macro_f1"))
    }
    p = mcnemar_p(only_a, only_b)
    return {"rows": len(y_true), "only_a": only_a, "only_b": only_b, "p_value": p, **metrics}


def read_columns(path: Path, names: list[str]) -> list[list[str]]:
    """The named CSV columns. Missing columns and empty cells are errors, with the line."""
    columns: list[list[str]] = [[] for _ in names]
    with path.open(newline="", encoding="utf-8-sig") as fh:  # Excel writes a byte-order mark
        reader = csv.DictReader(fh)
        if missing := [name for name in names if name not in (reader.fieldnames or [])]:
            raise ValueError(f"no column named {', '.join(missing)} in {path.name}")
        for row in reader:
            for column, name in zip(columns, names, strict=True):
                if not (value := (row[name] or "").strip()):
                    raise ValueError(f"line {reader.line_num}: no value for {name}")
                column.append(value)
    return columns


def format_text(result: dict, a: str, b: str) -> str:
    """A short report that ends with the conclusion in plain words."""
    lines = [f"{result['rows']} rows, A = {a}, B = {b}", ""]
    lines.append(f"{'':<10}{'A':>8}{'B':>8}{'B - A':>9}   95% interval")
    for name in ("accuracy", "macro_f1"):
        m = result[name]
        lines.append(
            f"{name:<10}{m['a']:8.3f}{m['b']:8.3f}{m['diff']:+9.3f}"
            f"   {m['low']:+.3f} to {m['high']:+.3f}"
        )
    lines += ["", f"only A right: {result['only_a']}, only B right: {result['only_b']}"]
    if result["p_value"] < 0.05:
        better = "B" if result["only_b"] > result["only_a"] else "A"
        verdict = f"{better} is more accurate, and luck is an unlikely explanation"
    else:
        verdict = "these rows can't show which one is more accurate"
    lines.append(f"McNemar p = {result['p_value']:.4f}: {verdict}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two models on the same test rows.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--true", default="y_true", help="column with the right labels")
    parser.add_argument("--a", default="model_a", help="column with model A's predictions")
    parser.add_argument("--b", default="model_b", help="column with model B's predictions")
    parser.add_argument("--samples", type=int, default=10_000, help="bootstrap samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        columns = read_columns(args.csv, [args.true, args.a, args.b])
        result = compare(*columns, samples=args.samples, seed=args.seed)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else format_text(result, args.a, args.b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
