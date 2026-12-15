import random
from collections import Counter

import pytest

from dsa.trie_autocomplete import Trie


def brute_force(counts: Counter[str], prefix: str, k: int) -> list[tuple[str, int]]:
    hits = [(w, c) for w, c in counts.items() if w.startswith(prefix)]
    return sorted(hits, key=lambda wc: (-wc[1], wc[0]))[:k]


def test_matches_brute_force_on_random_corpus() -> None:
    rng = random.Random(0)
    words = ["".join(rng.choices("abc", k=rng.randint(1, 5))) for _ in range(400)]
    counts = Counter(words)
    trie = Trie(words)
    assert len(trie) == len(counts)
    for prefix in ["", "a", "ab", "ba", "cc", "abc", "zzz"]:
        for k in (1, 3, 10, 1000):
            assert trie.complete(prefix, k) == brute_force(counts, prefix, k)


def test_ties_broken_alphabetically_and_counts_accumulate() -> None:
    trie = Trie()
    for w in ["car", "cat", "cab"]:
        trie.add(w, 2)
    trie.add("cat")
    assert trie.complete("ca", 3) == [("cat", 3), ("cab", 2), ("car", 2)]
    assert trie.count("cat") == 3 and "ca" not in trie and "cab" in trie


def test_prefix_that_is_itself_a_word_is_included() -> None:
    trie = Trie(["go", "go", "goal", "gopher"])
    assert trie.complete("go", 2) == [("go", 2), ("goal", 1)]


def test_edge_cases() -> None:
    trie = Trie(["x"])
    assert trie.complete("x", 0) == []
    assert trie.complete("y") == []
    with pytest.raises(ValueError):
        trie.add("")
    with pytest.raises(ValueError):
        trie.add("x", 0)
