"""Union-find (disjoint set union) and Kruskal's minimum spanning forest.

Problem
-------
Maintain a partition of ``n`` items under two operations, ``union(a, b)`` (merge
their groups) and ``find(a)`` (name of a's group). Then use it to build a minimum
spanning forest of a weighted undirected graph.

Union-find
----------
Each group is a tree; ``find`` follows parent pointers to the root. Two
heuristics keep the trees flat:

- **union by size**: hang the smaller tree under the larger root;
- **path halving**: while walking up, point each node at its grandparent.

Together they give O(alpha(n)) amortised time per operation, where alpha is the
inverse Ackermann function (at most 4 for any practical n). Space is O(n).

Kruskal
-------
Sort edges by weight and keep an edge whenever its endpoints are still in
different groups. Time O(E log E) for the sort plus O(E alpha(V)); space O(V + E).
On a disconnected graph the result is a minimum spanning *forest*.
"""

from __future__ import annotations

from collections.abc import Iterable


class UnionFind:
    """Disjoint sets over the integers ``0..n-1``.

    >>> uf = UnionFind(4)
    >>> uf.union(0, 1), uf.union(1, 0)
    (True, False)
    >>> uf.connected(0, 1), uf.components
    (True, 3)
    """

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Merge the groups of ``a`` and ``b``; return False if already together."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def group_size(self, x: int) -> int:
        return self.size[self.find(x)]


Edge = tuple[float, int, int]  # (weight, u, v)


def kruskal(n: int, edges: Iterable[Edge]) -> tuple[float, list[Edge]]:
    """Minimum spanning forest of an undirected graph on ``n`` vertices.

    Returns ``(total_weight, chosen_edges)``; the forest has ``n - components``
    edges. Ties in weight are broken by ``(u, v)`` so the result is deterministic.
    """
    uf = UnionFind(n)
    chosen: list[Edge] = []
    for w, u, v in sorted(edges):
        if uf.union(u, v):
            chosen.append((w, u, v))
            if len(chosen) == n - 1:
                break
    return sum(w for w, _, _ in chosen), chosen
