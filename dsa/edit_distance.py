"""Levenshtein edit distance with alignment recovery and word error rate.

Problem
-------
Given two sequences ``a`` and ``b`` (characters of a string, or tokens of a
sentence), find the minimum number of single-element insertions, deletions and
substitutions that turn ``a`` into ``b``, and recover one optimal list of edits.

This dynamic program underlies spell-correction candidate ranking, fuzzy string
matching, and word error rate (WER), the standard speech-recognition metric.

Recurrence
----------
Let ``D[i][j]`` be the distance between the prefixes ``a[:i]`` and ``b[:j]``::

    D[i][0] = i,  D[0][j] = j
    D[i][j] = min(D[i-1][j] + 1,                       # delete a[i-1]
                  D[i][j-1] + 1,                       # insert b[j-1]
                  D[i-1][j-1] + (a[i-1] != b[j-1]))    # match / substitute

Complexity (n = len(a), m = len(b))
-----------------------------------
- :func:`edit_distance`: O(n*m) time, O(min(n, m)) space (two rolling rows).
- :func:`align`: O(n*m) time, O(n*m) space (the full table is kept for backtracking).
- :func:`word_error_rate`: O(n*m) time over tokens, O(min(n, m)) space.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Op = Literal["match", "sub", "ins", "del"]


@dataclass(frozen=True)
class Edit[T]:
    """One step of an alignment. ``source`` is None for an insert, ``target`` for a delete."""

    op: Op
    source: T | None
    target: T | None


def edit_distance[T](a: Sequence[T], b: Sequence[T]) -> int:
    """Return the Levenshtein distance between ``a`` and ``b``.

    Only two rows of the DP table are kept, and the shorter sequence indexes the
    columns, so memory is O(min(n, m)).

    >>> edit_distance("kitten", "sitting")
    3
    """
    if len(a) < len(b):
        a, b = b, a  # distance is symmetric; keep the row short
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def align[T](a: Sequence[T], b: Sequence[T]) -> tuple[int, list[Edit[T]]]:
    """Return ``(distance, edits)`` where ``edits`` turns ``a`` into ``b`` optimally.

    Fills the full table, then walks back from ``D[n][m]`` to ``D[0][0]``,
    preferring a diagonal step (match/substitute) when it is consistent with the
    table. Ties are broken deterministically: diagonal, then delete, then insert.

    >>> d, ops = align("ab", "b")
    >>> d, [e.op for e in ops]
    (1, ['del', 'match'])
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    edits: list[Edit[T]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            op: Op = "match" if a[i - 1] == b[j - 1] else "sub"
            edits.append(Edit(op, a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            edits.append(Edit("del", a[i - 1], None))
            i -= 1
        else:
            edits.append(Edit("ins", None, b[j - 1]))
            j -= 1
    edits.reverse()
    return dp[n][m], edits


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return WER = (substitutions + deletions + insertions) / words in ``reference``.

    Tokens are whitespace-separated words. WER can exceed 1.0 when the hypothesis
    contains many insertions.

    >>> word_error_rate("the cat sat", "the cat sat down")
    0.3333333333333333
    """
    ref = reference.split()
    if not ref:
        raise ValueError("reference must contain at least one word")
    return edit_distance(ref, hypothesis.split()) / len(ref)
