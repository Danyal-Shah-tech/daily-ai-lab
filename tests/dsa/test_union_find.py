import random

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from dsa.union_find import UnionFind, kruskal


def random_graph(rng: random.Random, n: int, m: int) -> list[tuple[float, int, int]]:
    edges = []
    for _ in range(m):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            edges.append((float(rng.randint(1, 50)), u, v))
    return edges


def scipy_matrix(n: int, edges: list[tuple[float, int, int]]) -> coo_matrix:
    # keep the lightest edge per pair: scipy sums duplicates when building the matrix
    best: dict[tuple[int, int], float] = {}
    for w, u, v in edges:
        key = (min(u, v), max(u, v))
        best[key] = min(w, best.get(key, np.inf))
    rows, cols, data = zip(*[(u, v, w) for (u, v), w in best.items()], strict=True)
    return coo_matrix((data, (rows, cols)), shape=(n, n))


def test_components_match_scipy() -> None:
    rng = random.Random(0)
    for _ in range(50):
        n = rng.randint(2, 30)
        edges = random_graph(rng, n, rng.randint(1, 40))
        uf = UnionFind(n)
        for _, u, v in edges:
            uf.union(u, v)
        n_comp, labels = connected_components(scipy_matrix(n, edges), directed=False)
        assert uf.components == n_comp
        for a in range(n):
            for b in range(n):
                assert uf.connected(a, b) == (labels[a] == labels[b])


def test_kruskal_weight_matches_scipy_and_forest_shape() -> None:
    rng = random.Random(1)
    for _ in range(50):
        n = rng.randint(2, 25)
        edges = random_graph(rng, n, rng.randint(1, 60))
        total, chosen = kruskal(n, edges)
        expected = minimum_spanning_tree(scipy_matrix(n, edges)).sum()
        assert total == pytest.approx(expected)
        n_comp, _ = connected_components(scipy_matrix(n, edges), directed=False)
        assert len(chosen) == n - n_comp  # a spanning forest has V - C edges


def test_group_sizes_and_trees_stay_shallow() -> None:
    uf = UnionFind(1024)
    for i in range(1, 1024):
        uf.union(0, i)
    assert uf.group_size(777) == 1024 and uf.components == 1
    depth = max(_depth(uf, x) for x in range(1024))
    assert depth <= 2  # union by size hangs every singleton under the big root


def _depth(uf: UnionFind, x: int) -> int:
    d = 0
    while uf.parent[x] != x:
        x, d = uf.parent[x], d + 1
    return d


def test_kruskal_small_example_and_validation() -> None:
    edges = [(1.0, 0, 1), (4.0, 0, 2), (2.0, 1, 2), (7.0, 2, 3)]
    total, chosen = kruskal(4, edges)
    assert total == 10.0 and [e[0] for e in chosen] == [1.0, 2.0, 7.0]
    with pytest.raises(ValueError):
        UnionFind(-1)
