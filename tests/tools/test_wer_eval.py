import json
from pathlib import Path

import pytest

from tools.wer_eval import corpus_rate, main, normalize, score_lines


def test_corpus_rate_weights_by_reference_length() -> None:
    refs = ["one", "a b c d e f g h i j"]
    hyps = ["two", "a b c d e f g h i j"]
    scores = score_lines(refs, hyps)
    assert [s.rate for s in scores] == [1.0, 0.0]
    assert corpus_rate(scores) == pytest.approx(1 / 11)  # not the line mean of 0.5


def test_normalization_and_cer() -> None:
    assert normalize("  Hello,   World! ") == "hello world"
    [s] = score_lines(["Hello, world."], ["hello world"])
    assert s.edits == 0
    [c] = score_lines(["kitten"], ["sitting"], cer=True)
    assert (c.edits, c.ref_len) == (3, 6)


def test_mismatched_line_counts_raise() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        score_lines(["a", "b"], ["a"])


def test_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("the cat sat\nhello there\n", encoding="utf-8")
    hyp.write_text("the bat sat\nhello there\n", encoding="utf-8")
    assert main([str(ref), str(hyp), "--json", "--worst", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metric"] == "WER"
    assert out["corpus"] == pytest.approx(1 / 5)
    assert out["worst"][0]["line"] == 1


def test_cli_reports_error_exit_code(tmp_path: Path) -> None:
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\nb\n", encoding="utf-8")
    hyp.write_text("a\n", encoding="utf-8")
    assert main([str(ref), str(hyp)]) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("it’s done.", "its done"),  # curly apostrophe matches ASCII one
        ("it's done", "its done"),
        ("“Quoted” — text…", "quoted text"),
        ("state-of-the-art", "state of the art"),
        ("Straße STRASSE", "strasse strasse"),
        ("ＦＵＬＬ width", "full width"),  # NFKC folds full-width letters
        ("Привет, мир!", "привет мир"),  # non-Latin letters are kept
    ],
)
def test_unicode_normalization(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_curly_vs_straight_punctuation_is_not_an_error() -> None:
    [s] = score_lines(["“It’s fine,” she said."], ['"It\'s fine," she said'])
    assert s.edits == 0
    [raw] = score_lines(["it’s"], ["it's"], norm=False)
    assert raw.edits == 1  # --no-normalize still sees the difference


def test_cli_ignores_a_byte_order_mark_and_reports_a_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref, hyp = tmp_path / "ref.txt", tmp_path / "hyp.txt"
    ref.write_text("hello world\ngood day\n", encoding="utf-8-sig")  # as Notepad can save it
    hyp.write_text("hello world\ngood day\n", encoding="utf-8")
    assert main([str(ref), str(hyp)]) == 0
    assert "WER: 0.00%" in capsys.readouterr().out
    assert main([str(ref), str(tmp_path / "missing.txt")]) == 2
    assert "missing.txt" in capsys.readouterr().err
