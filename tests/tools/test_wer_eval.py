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
