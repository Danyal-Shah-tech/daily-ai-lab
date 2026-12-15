"""Prefix trie with frequency-ranked top-k autocomplete.

Problem
-------
Given a stream of words (e.g. a query log), support:

- ``add(word, count)``: record ``count`` more occurrences of ``word``;
- ``complete(prefix, k)``: the ``k`` most frequent stored words that start with
  ``prefix``, ties broken alphabetically;
- ``count(word)`` and ``__contains__``.

Approach
--------
A character trie. ``complete`` walks to the prefix node, then does a DFS over its
subtree while keeping a size-``k`` min-heap keyed by ``(count, reversed order)``,
so only the best ``k`` candidates are ever held.

Complexity (L = word/prefix length, m = words under the prefix)
---------------------------------------------------------------
- ``add``: O(L) time; total space O(total characters stored).
- ``count`` / ``in``: O(L).
- ``complete``: O(L + S + m log k) time, where S is the number of trie nodes in
  the prefix's subtree; O(k + depth) extra space.

Real autocomplete systems cache top-k lists at each node to answer in O(L), at
the cost of updates becoming O(L * k); this version keeps updates cheap.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    count: int = 0


class _Rank:
    """Heap key: higher count is better; for equal counts, the alphabetically earlier word."""

    __slots__ = ("count", "word")

    def __init__(self, count: int, word: str) -> None:
        self.count, self.word = count, word

    def __lt__(self, other: _Rank) -> bool:  # "worse than": smallest sits at heap top
        if self.count != other.count:
            return self.count < other.count
        return self.word > other.word


class Trie:
    """Word-frequency trie.

    >>> t = Trie(["tea", "ten", "ten", "to", "tea", "tea"])
    >>> t.complete("te", 2)
    [('tea', 3), ('ten', 2)]
    """

    def __init__(self, words: Iterable[str] = ()) -> None:
        self._root = _Node()
        self._size = 0
        for w in words:
            self.add(w)

    def add(self, word: str, count: int = 1) -> None:
        if not word:
            raise ValueError("cannot add an empty word")
        if count < 1:
            raise ValueError("count must be positive")
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if node.count == 0:
            self._size += 1
        node.count += count

    def _find(self, prefix: str) -> _Node | None:
        node = self._root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def count(self, word: str) -> int:
        node = self._find(word)
        return node.count if node else 0

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and self.count(word) > 0

    def __len__(self) -> int:
        return self._size

    def _walk(self, node: _Node, prefix: str) -> Iterator[tuple[str, int]]:
        stack = [(node, prefix)]
        while stack:
            cur, text = stack.pop()
            if cur.count:
                yield text, cur.count
            stack.extend((child, text + ch) for ch, child in cur.children.items())

    def complete(self, prefix: str, k: int = 5) -> list[tuple[str, int]]:
        """Top-``k`` ``(word, count)`` pairs under ``prefix``, best first."""
        if k < 1:
            return []
        start = self._find(prefix)
        if start is None:
            return []
        heap: list[_Rank] = []
        for word, cnt in self._walk(start, prefix):
            item = _Rank(cnt, word)
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif heap[0] < item:
                heapq.heapreplace(heap, item)
        best = sorted(heap, reverse=True)
        return [(r.word, r.count) for r in best]
