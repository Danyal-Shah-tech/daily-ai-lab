import json
import random
from pathlib import Path

import pytest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from tools.clf_report import main, report


def test_matches_sklearn_on_random_labels() -> None:
    rng = random.Random(0)
    for trial in range(20):
        classes = ["spam", "ham", "promo", "x"][: 2 + trial % 3]
        y_true = rng.choices(classes, k=60)
        y_pred = rng.choices(classes + ["unseen"], k=60)  # includes a never-true class
        rep = report(y_true, y_pred)
        labels = rep["labels"]
        p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        for i, c in enumerate(rep["classes"]):
            assert (c.precision, c.recall, c.f1, c.support) == pytest.approx(
                (p[i], r[i], f[i], s[i])
            )
        for avg in ("macro", "weighted", "micro"):
            sp, sr, sf, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=labels, average=avg, zero_division=0
            )
            assert (rep[avg]["precision"], rep[avg]["recall"], rep[avg]["f1"]) == pytest.approx(
                (sp, sr, sf)
            )
        assert rep["confusion"] == confusion_matrix(y_true, y_pred, labels=labels).tolist()


def test_micro_f1_equals_accuracy_for_single_label() -> None:
    rep = report(list("aabbc"), list("abbbc"))
    assert rep["micro"]["f1"] == pytest.approx(rep["accuracy"]) == pytest.approx(0.8)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        report([], [])
    with pytest.raises(ValueError):
        report(["a"], ["a", "b"])


def test_cli_json_and_missing_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "p.csv"
    f.write_text("label,pred\nspam,spam\nham,spam\nham,ham\n", encoding="utf-8")
    assert main([str(f), "--true", "label", "--pred", "pred", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert out["confusion"] == [[1, 1], [0, 1]]  # labels sorted: ham, spam
    assert main([str(f)]) == 2  # default y_true/y_pred columns are absent


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("a,a\nb\n", "line 3: no value for y_pred"),
        ("a,a\nb,\n", "line 3: no value for y_pred"),
        ("a,a\nbad, very bad,bad\n", "line 3: more cells than the header"),
        ("", "non-empty"),
    ],
)
def test_rows_that_cannot_be_scored_are_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rows: str, message: str
) -> None:
    f = tmp_path / "p.csv"
    f.write_text("y_true,y_pred\n" + rows, encoding="utf-8")
    assert main([str(f)]) == 2
    assert message in capsys.readouterr().err


def test_reads_excel_files_and_reports_a_missing_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "excel.csv"
    f.write_text("y_true,y_pred\na,a\n", encoding="utf-8-sig")
    assert main([str(f)]) == 0
    assert "accuracy: 1.000" in capsys.readouterr().out
    assert main([str(tmp_path / "missing.csv")]) == 2
    assert "missing.csv" in capsys.readouterr().err
