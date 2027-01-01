import json
import random
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from tools.clf_report import report
from tools.compare_preds import _accuracy_and_f1, compare, main, mcnemar_p


def noisy(y: list[str], accuracy: float, rng: random.Random) -> list[str]:
    """Predictions that are right with the given probability, else a random label."""
    return [t if rng.random() < accuracy else rng.choice("abcd") for t in y]


def test_p_value_matches_scipy() -> None:
    for only_a, only_b in [
        (0, 0),
        (0, 1),
        (5, 5),
        (3, 14),
        (40, 22),
        (900, 1100),
        (17_900, 18_000),
    ]:
        n = only_a + only_b
        expected = binomtest(only_a, n).pvalue if n else 1.0
        assert mcnemar_p(only_a, only_b) == pytest.approx(expected, rel=1e-9)


def test_scores_match_clf_report() -> None:
    rng = random.Random(1)
    y = rng.choices("abcd", weights=[6, 3, 2, 1], k=300)
    a, b = noisy(y, 0.6, rng), noisy(y, 0.8, rng)
    result = compare(y, a, b, samples=10)
    for key, pred in (("a", a), ("b", b)):
        rep = report(y, pred)
        assert result["accuracy"][key] == pytest.approx(rep["accuracy"])
        assert result["macro_f1"][key] == pytest.approx(rep["macro"]["f1"])


def test_resampled_scores_equal_scoring_the_resampled_rows() -> None:
    # Counting cells must give what you get by writing out every drawn row. Class c is
    # missing from the second sample, so it also checks that absent classes are left out.
    true, pred = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 0])
    counts = np.array([[3, 2, 4, 1], [5, 1, 4, 0]])
    got = _accuracy_and_f1(counts, true, pred, 3)
    for s, row in enumerate(counts):
        rep = report(
            ["abc"[t] for t, n in zip(true, row, strict=True) for _ in range(n)],
            ["abc"[p] for p, n in zip(pred, row, strict=True) for _ in range(n)],
        )
        assert got[:, s] == pytest.approx([rep["accuracy"], rep["macro"]["f1"]])


def test_interval_agrees_with_the_paired_formula() -> None:
    rng = random.Random(2)
    y = rng.choices("abcd", k=2_000)
    a, b = noisy(y, 0.70, rng), noisy(y, 0.75, rng)
    result = compare(y, a, b)
    gain = [(q == t) - (p == t) for t, p, q in zip(y, a, b, strict=True)]
    half = 1.96 * np.std(gain) / np.sqrt(len(y))
    diff = result["accuracy"]["diff"]
    assert diff == pytest.approx(np.mean(gain))
    assert result["accuracy"]["low"] == pytest.approx(diff - half, abs=0.002)
    assert result["accuracy"]["high"] == pytest.approx(diff + half, abs=0.002)


def test_equal_models_are_rarely_called_different() -> None:
    rng = random.Random(3)
    false_alarms = 0
    for _ in range(400):
        y = rng.choices("abcd", k=200)
        a, b = noisy(y, 0.8, rng), noisy(y, 0.8, rng)
        only_a = sum(p == t != q for t, p, q in zip(y, a, b, strict=True))
        only_b = sum(q == t != p for t, p, q in zip(y, a, b, strict=True))
        false_alarms += mcnemar_p(only_a, only_b) < 0.05
    assert false_alarms / 400 < 0.07


def test_identical_and_swapped_models() -> None:
    y = list("aabbcc")
    same = compare(y, y, y, samples=50)
    assert same["p_value"] == 1.0
    assert same["accuracy"] == {"a": 1.0, "b": 1.0, "diff": 0.0, "low": 0.0, "high": 0.0}
    one, other = compare(y, list("aabbca"), y), compare(y, y, list("aabbca"))
    assert one["p_value"] == other["p_value"]
    assert one["macro_f1"]["diff"] == pytest.approx(-other["macro_f1"]["diff"])


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "preds.csv"
    rows = ["label,old,new"] + ["x,y,x"] * 12 + ["y,y,y"] * 8
    path.write_text("\n".join(rows), encoding="utf-8-sig")
    args = [str(path), "--true", "label", "--a", "old", "--b", "new"]
    assert main(args) == 0
    assert "B is more accurate" in capsys.readouterr().out
    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["only_b"] == 12


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("y_true,model_a\nx,x\n", "no column named model_b"),
        ("y_true,model_a,model_b\nx,x,x\nx,x\n", "line 3: no value for model_b"),
        ("y_true,model_a,model_b\n", "non-empty"),
        ("", "no column named"),
    ],
)
def test_cli_explains_bad_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    assert main([str(path)]) == 2
    assert message in capsys.readouterr().err
    assert main([str(tmp_path / "missing.csv")]) == 2
