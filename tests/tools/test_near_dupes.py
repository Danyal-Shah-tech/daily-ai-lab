import json
import random
from pathlib import Path

import numpy as np
import pytest

from tools.near_dupes import (
    MinHasher,
    candidate_probability,
    find_duplicates,
    jaccard,
    main,
    shingles,
)

WORDS = [
    "model",
    "data",
    "train",
    "test",
    "loss",
    "token",
    "layer",
    "batch",
    "epoch",
    "score",
    "text",
    "label",
    "graph",
    "node",
]


def noisy_corpus(seed: int, n: int = 150) -> list[str]:
    """Random sentences, about half of them lightly edited copies of earlier ones."""
    rng = random.Random(seed)
    lines: list[str] = []
    for _ in range(n):
        if lines and rng.random() < 0.5:
            words = rng.choice(lines).split()
            for _ in range(rng.randint(0, 3)):
                words[rng.randrange(len(words))] = rng.choice(WORDS)
        else:
            words = rng.choices(WORDS, k=rng.randint(8, 14))
        lines.append(" ".join(words))
    return lines


def brute_force(lines: list[str], threshold: float) -> list[int]:
    """Same greedy rule, but comparing with every kept line instead of using LSH."""
    kept: list[frozenset[str]] = []
    dropped = []
    for i, line in enumerate(lines, start=1):
        s = shingles(line)
        if any(jaccard(s, t) >= threshold for t in kept):
            dropped.append(i)
        else:
            kept.append(s)
    return dropped


@pytest.mark.parametrize("threshold", [0.7, 0.8, 0.95])
def test_matches_brute_force(threshold: float) -> None:
    for seed in range(3):
        lines = noisy_corpus(seed)
        dropped = [d.line for d in find_duplicates(lines, threshold)]
        assert dropped == brute_force(lines, threshold)
        assert dropped  # the corpus really contains near-duplicates


def test_every_dropped_line_is_close_to_a_line_that_stays() -> None:
    lines = noisy_corpus(7)
    dupes = find_duplicates(lines, 0.8)
    dropped = {d.line for d in dupes}
    for d in dupes:
        assert d.of not in dropped and d.of < d.line
        exact = jaccard(shingles(lines[d.line - 1]), shingles(lines[d.of - 1]))
        assert d.similarity == pytest.approx(exact) and exact >= 0.8


def test_minhash_agreement_estimates_jaccard() -> None:
    a = frozenset(str(i) for i in range(0, 300))
    b = frozenset(str(i) for i in range(100, 400))  # overlap 200 of 400
    h = MinHasher(4000)
    assert np.mean(h.signature(a) == h.signature(b)) == pytest.approx(0.5, abs=0.04)


def test_candidate_probability_is_a_steep_s_curve() -> None:
    assert candidate_probability(0.8, 32, 4) > 0.9999
    assert candidate_probability(0.2, 32, 4) < 0.06


def test_case_punctuation_blank_lines_and_validation() -> None:
    lines = ["Hello, world!", "", "hello world", "", "ok", "OK."]
    assert [(d.line, d.of) for d in find_duplicates(lines, 1.0)] == [(3, 1), (6, 5)]
    with pytest.raises(ValueError):
        find_duplicates(lines, 0.0)


def test_cli_writes_clean_file_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("The cat sat on the mat\nsomething else\nthe cat sat on the mat.\n", "utf-8")
    assert main([str(src), "--out", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["duplicates"] == [{"line": 3, "of": 1, "similarity": 1.0}]
    assert out.read_text("utf-8") == "The cat sat on the mat\nsomething else\n"
    assert main([str(tmp_path / "missing.txt")]) == 2


def test_cli_warns_when_threshold_is_too_low_for_the_banding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "in.txt"
    src.write_text("a line of text\n", "utf-8")
    assert main([str(src), "--threshold", "0.4"]) == 0
    assert "44% of borderline pairs" in capsys.readouterr().err
    assert main([str(src)]) == 0
    assert capsys.readouterr().err == ""


def test_cli_drops_a_byte_order_mark(tmp_path: Path) -> None:
    src, out = tmp_path / "excel.txt", tmp_path / "clean.txt"
    src.write_text("how are you today\nhow are you today\nsomething else\n", encoding="utf-8-sig")
    assert main([str(src), "--threshold", "1.0", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "how are you today\nsomething else\n"
