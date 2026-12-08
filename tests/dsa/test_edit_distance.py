import random
from functools import cache

import pytest

from dsa.edit_distance import Edit, align, edit_distance, word_error_rate


def naive_distance(a: str, b: str) -> int:
    """Plain recursive definition, used as an independent oracle."""

    @cache
    def go(i: int, j: int) -> int:
        if i == 0:
            return j
        if j == 0:
            return i
        return min(
            go(i - 1, j) + 1,
            go(i, j - 1) + 1,
            go(i - 1, j - 1) + (a[i - 1] != b[j - 1]),
        )

    return go(len(a), len(b))


def apply_edits(edits: list[Edit[str]]) -> str:
    """Rebuild the target sequence from an alignment."""
    return "".join(e.target for e in edits if e.op != "del" and e.target is not None)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("intention", "execution", 5),
        ("", "abc", 3),
        ("abc", "", 3),
        ("", "", 0),
        ("same", "same", 0),
    ],
)
def test_known_distances(a: str, b: str, expected: int) -> None:
    assert edit_distance(a, b) == expected
    assert align(a, b)[0] == expected


def test_matches_naive_oracle_and_is_symmetric() -> None:
    rng = random.Random(0)
    for _ in range(300):
        a = "".join(rng.choices("abc", k=rng.randint(0, 7)))
        b = "".join(rng.choices("abc", k=rng.randint(0, 7)))
        d = edit_distance(a, b)
        assert d == naive_distance(a, b)
        assert d == edit_distance(b, a)


def test_alignment_reconstructs_target_with_optimal_cost() -> None:
    rng = random.Random(1)
    for _ in range(200):
        a = "".join(rng.choices("xyz", k=rng.randint(0, 8)))
        b = "".join(rng.choices("xyz", k=rng.randint(0, 8)))
        dist, edits = align(a, b)
        assert apply_edits(edits) == b
        assert "".join(e.source for e in edits if e.source is not None) == a
        assert sum(e.op != "match" for e in edits) == dist


def test_works_on_token_sequences() -> None:
    dist, edits = align(["the", "cat", "sat"], ["the", "bat", "sat", "down"])
    assert dist == 2
    assert [e.op for e in edits] == ["match", "sub", "match", "ins"]


def test_word_error_rate() -> None:
    assert word_error_rate("the cat sat on the mat", "the cat sat on the mat") == 0.0
    assert word_error_rate("the cat sat on the mat", "the bat sat on mat") == pytest.approx(2 / 6)
    assert word_error_rate("hi", "oh hi there") == 2.0  # WER can exceed 1
    with pytest.raises(ValueError):
        word_error_rate("   ", "anything")
