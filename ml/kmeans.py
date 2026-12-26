"""K-means clustering from scratch with k-means++ initialisation.

Lloyd's algorithm alternates two steps until the assignments stop changing:

1. assign each point to its nearest centroid;
2. move each centroid to the mean of its assigned points.

Each step can only lower the inertia (sum of squared distances to the assigned
centroid), so the loop converges, but only to a local optimum that depends on
the starting centroids. k-means++ (Arthur & Vassilvitskii, 2007) seeds them
far apart: each new centre is drawn with probability proportional to D(x)^2,
the squared distance to the nearest centre chosen so far.

Experiment (``python -m ml.kmeans``) runs on the scikit-learn iris dataset
(Fisher, 1936; UCI Machine Learning Repository). It compares random and
k-means++ seeding over 500 seeds (how often each lands in a worse
local optimum) and saves an elbow plot of inertia against k to
``ml/kmeans_elbow.png``.

Complexity: O(n * k * d) per iteration; k-means++ seeding is O(n * k * d).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sq_dists(X: Array, C: Array) -> Array:
    """Squared Euclidean distances, shape (n, k), without forming (n, k, d).

    Uses ``|x|^2 - 2 x.c + |c|^2``, which is fast but subtracts large, nearly equal
    numbers when the data lie far from the origin. Distances do not change when
    everything is shifted, so both inputs are centred first. The rounding error then
    scales with the spread of the data instead of its distance from zero.
    """
    mu = X.mean(axis=0)
    X, C = X - mu, C - mu
    d = (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0.0)


def kmeanspp_init(X: Array, k: int, rng: np.random.Generator) -> Array:
    """Pick k starting centroids with D^2 sampling."""
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = sq_dists(X, np.array(centers)).min(axis=1)
        total = d2.sum()
        idx = rng.integers(len(X)) if total == 0 else rng.choice(len(X), p=d2 / total)
        centers.append(X[idx])
    return np.array(centers)


def kmeans(
    X: Array, k: int, *, init: str = "k-means++", max_iter: int = 100, seed: int = 0
) -> tuple[Array, NDArray[np.int_], float]:
    """Cluster ``X`` into ``k`` groups. Returns ``(centroids, labels, inertia)``."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (n_samples, n_features), got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinity")
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and {len(X)}, got {k}")
    rng = np.random.default_rng(seed)
    if init == "k-means++":
        C = kmeanspp_init(X, k, rng)
    elif init == "random":
        C = X[rng.choice(len(X), size=k, replace=False)].copy()
    else:
        raise ValueError("init must be 'k-means++' or 'random'")
    labels = np.full(len(X), -1)
    for _ in range(max_iter):
        new_labels = sq_dists(X, C).argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = X[labels == j]
            if len(members):  # an empty cluster keeps its previous centroid
                C[j] = members.mean(axis=0)
    inertia = float(((X - C[labels]) ** 2).sum())  # direct formula: exact, and only O(n * d)
    return C, labels, inertia


def run_experiment(plot_path: str = "ml/kmeans_elbow.png", seeds: int = 500) -> dict[str, float]:
    """Compare seeding methods on iris and save the elbow plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_iris

    X = load_iris().data
    stats = {}
    for init in ("random", "k-means++"):
        runs = np.array([kmeans(X, 3, init=init, seed=s)[2] for s in range(seeds)])
        stats[f"{init}_best_inertia"] = float(runs.min())
        stats[f"{init}_bad_optimum_pct"] = float(100 * (runs > runs.min() + 1).mean())

    ks = range(1, 9)
    inertias = [min(kmeans(X, k, seed=s)[2] for s in range(5)) for k in ks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(list(ks), inertias, marker="o")
    ax.set(xlabel="k", ylabel="inertia (best of 5 seeds)", title="K-means elbow on iris")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    for name, value in run_experiment().items():
        print(f"{name}: {value:.2f}")
