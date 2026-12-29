import random
import re

import pytest

from dsa.aho_corasick import AhoCorasick, Match


def brute_force(patterns: list[str], text: str) -> list[Match]:
    """Check every pattern at every position."""
    found = {
        Match(start, start + len(pattern), pattern)
        for pattern in patterns
        for start in range(len(text) - len(pattern) + 1)
        if text.startswith(pattern, start)
    }
    return sorted(found, key=lambda m: (m.end, m.start))


def test_overlapping_and_nested_patterns_are_all_found():
    found = list(AhoCorasick(["he", "she", "his", "hers"]).finditer("ushers"))
    assert found == [Match(1, 4, "she"), Match(2, 4, "he"), Match(2, 6, "hers")]


def test_a_regex_of_alternatives_misses_overlaps():
    words = ["she", "he", "hers"]
    assert re.findall("|".join(words), "ushers") == ["she"]
    assert len(list(AhoCorasick(words).finditer("ushers"))) == 3


def test_exit_link_skips_nodes_where_no_pattern_ends():
    # After "abcd" the fail chain is "bcd", "cd", "d". Only "d" is a pattern.
    found = list(AhoCorasick(["abcde", "bcdx", "cdy", "d"]).finditer("abcd"))
    assert found == [Match(3, 4, "d")]


@pytest.mark.parametrize("alphabet", ["ab", "abc", "کتاب"])
def test_matches_brute_force_on_random_input(alphabet: str):
    rng = random.Random(29)
    for _ in range(200):
        patterns = ["".join(rng.choices(alphabet, k=rng.randint(1, 5))) for _ in range(12)]
        text = "".join(rng.choices(alphabet, k=60))
        assert list(AhoCorasick(patterns).finditer(text)) == brute_force(patterns, text)


def test_steps_grow_with_the_text_and_not_with_failed_starts():
    # A plain search for "aaa...ab" compares about 200 letters at each position here.
    class Counting(AhoCorasick):
        lookups = 0

        def _step(self, node: int, char: str) -> int:
            while node and char not in self._next[node]:
                self.lookups += 1
                node = self._fail[node]
            self.lookups += 1
            return self._next[node].get(char, 0)

    matcher = Counting(["a" * 200 + "b"])
    matcher.lookups = 0
    text = "a" * 5_000
    assert list(matcher.finditer(text)) == []
    assert matcher.lookups <= 2 * len(text)


def test_repeats_and_empty_inputs():
    assert list(AhoCorasick(["a", "a"]).finditer("a")) == [Match(0, 1, "a")]
    assert list(AhoCorasick([]).finditer("text")) == []
    assert list(AhoCorasick(["a"]).finditer("")) == []
    with pytest.raises(ValueError, match="empty"):
        AhoCorasick(["a", ""])
