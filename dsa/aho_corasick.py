"""Aho-Corasick: find every occurrence of many words in one pass over a text.

Problem
-------
Given a list of patterns and a text, report every place where any pattern occurs,
including overlaps: "she" also contains "he". Typical uses are block lists, name
lists and dictionary lookup over a large text.

Idea
----
Searching for each pattern on its own reads the text once per pattern. Instead, put
the patterns in a trie and walk it along the text. When the next letter does not fit,
do not start again: follow a *fail link* to the longest suffix of what was just read
that is also the start of some pattern. The text position never moves back.

A pattern can end inside another one, so each node also has an *exit link* to the
nearest node on its chain of fail links where a pattern ends. Every step along exit
links reports a match, so no time is spent on links that lead nowhere.

Complexity
----------
With ``m`` letters in all patterns together, ``n`` letters of text and ``z`` matches:

- build: O(m) time. Fail links are found breadth-first, and along one pattern the depth
  of the fail link grows by at most 1 per letter, so it can't fall more than that.
- search: O(n + z) time, by the same argument. It does not depend on the number of
  patterns, which is the whole point.
- space: O(m).

The bounds are for expected time, because child nodes are kept in dictionaries.

Reference: A. Aho and M. Corasick, "Efficient string matching: an aid to bibliographic
search", Communications of the ACM 18(6), 1975.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from typing import NamedTuple


class Match(NamedTuple):
    """``text[start:end] == pattern``."""

    start: int
    end: int
    pattern: str


class AhoCorasick:
    """An automaton for a fixed set of non-empty patterns. Repeats are ignored.

    >>> [m.pattern for m in AhoCorasick(["he", "she", "his", "hers"]).finditer("ushers")]
    ['she', 'he', 'hers']
    """

    def __init__(self, patterns: Iterable[str]) -> None:
        self._next: list[dict[str, int]] = [{}]
        self._fail = [0]
        self._exit = [0]  # nearest pattern end on the fail chain; 0 means none
        self._word: list[str | None] = [None]  # the pattern that ends at this node
        for pattern in patterns:
            self._add(pattern)
        self._link()

    def _add(self, pattern: str) -> None:
        if not pattern:
            raise ValueError("patterns must not be empty")
        node = 0
        for char in pattern:
            if char not in self._next[node]:
                self._next[node][char] = len(self._next)
                self._next.append({})
                self._fail.append(0)
                self._exit.append(0)
                self._word.append(None)
            node = self._next[node][char]
        self._word[node] = pattern

    def _link(self) -> None:
        """Set fail and exit links, shortest prefixes first."""
        queue = deque(self._next[0].values())  # depth 1 fails to the root
        while queue:
            node = queue.popleft()
            for char, child in self._next[node].items():
                fail = self._step(self._fail[node], char)
                self._fail[child] = fail
                self._exit[child] = fail if self._word[fail] is not None else self._exit[fail]
                queue.append(child)

    def _step(self, node: int, char: str) -> int:
        """The node for the longest suffix that is still the start of a pattern."""
        while node and char not in self._next[node]:
            node = self._fail[node]
        return self._next[node].get(char, 0)

    def finditer(self, text: str) -> Iterator[Match]:
        """Yield all matches by end position, and the longest first at each end."""
        node = 0
        for end, char in enumerate(text, start=1):
            node = self._step(node, char)
            hit = node if self._word[node] is not None else self._exit[node]
            while hit:
                word = self._word[hit]
                assert word is not None  # exit links only lead to pattern ends
                yield Match(end - len(word), end, word)
                hit = self._exit[hit]
