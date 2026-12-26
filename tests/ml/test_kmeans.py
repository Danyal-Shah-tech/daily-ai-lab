import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

from ml.kmeans import kmeans, kmeanspp_init, sq_dists


def blobs(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    y = np.repeat(np.arange(3), 40)
    return centres[y] + rng.normal(scale=0.5, size=(120, 2)), y


def test_sq_dists_matches_direct_formula() -> None:
    rng = np.random.default_rng(0)
    X, C = rng.normal(size=(7, 3)), rng.normal(size=(4, 3))
    direct = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    assert np.allclose(sq_dists(X, C), direct)


def test_recovers_well_separated_clusters() -> None:
    X, y = blobs()
    _, labels, inertia = kmeans(X, 3, seed=1)
    # same partition up to label permutation: each true cluster maps to one label
    for cls in range(3):
        assert len(set(labels[y == cls])) == 1
    assert len(set(labels)) == 3
    assert inertia < 120 * 0.5**2 * 2 * 1.5  # near the noise floor (n * sigma^2 * d)


def test_kmeanspp_seeds_are_distinct_points_and_spread_out() -> None:
    X, _ = blobs()
    C = kmeanspp_init(X, 3, np.random.default_rng(2))
    assert all(any(np.allclose(c, x) for x in X) for c in C)
    assert sq_dists(C, C)[np.triu_indices(3, 1)].min() > 25  # one seed per blob


def test_inertia_never_increases_with_more_clusters_on_best_of_seeds() -> None:
    X, _ = blobs()
    best = [min(kmeans(X, k, seed=s)[2] for s in range(5)) for k in (1, 2, 3)]
    assert best[0] > best[1] > best[2]


def test_bad_arguments() -> None:
    X, _ = blobs()
    with pytest.raises(ValueError):
        kmeans(X, 0)
    with pytest.raises(ValueError):
        kmeans(X, 2, init="nope")


@pytest.mark.parametrize("offset", [0.0, 1e6, 1e8, 1.8e9])  # 1.8e9: size of a Unix timestamp
def test_shifting_the_data_does_not_change_the_clustering(offset: float) -> None:
    X = load_iris().data
    for seed in range(5):
        C, labels, inertia = kmeans(X, 3, seed=seed)
        C_far, labels_far, inertia_far = kmeans(X + offset, 3, seed=seed)
        assert np.array_equal(labels_far, labels)
        assert inertia_far == pytest.approx(inertia, rel=1e-5)
        assert np.allclose(C_far - offset, C, atol=1e-5)


@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_matches_sklearn_from_the_same_starting_centroids(offset: float) -> None:
    X = load_iris().data + offset
    for seed in range(5):
        start = kmeanspp_init(X, 3, np.random.default_rng(seed))
        ref = KMeans(3, init=start, n_init=1, tol=0, algorithm="lloyd").fit(X)
        _, labels, inertia = kmeans(X, 3, seed=seed)  # draws the same start from this seed
        assert np.array_equal(labels, ref.labels_)
        assert inertia == pytest.approx(ref.inertia_, rel=1e-5)


def test_sq_dists_is_accurate_far_from_the_origin() -> None:
    X = np.array([[1e8], [1e8 + 1], [1e8 + 10], [1e8 + 11]])
    assert np.allclose(sq_dists(X, X[:1])[:, 0], [0, 1, 100, 121])


@pytest.mark.parametrize(
    ("X", "message"),
    [
        (np.array([[1.0, np.nan], [2.0, 3.0]]), "NaN"),
        (np.array([[1.0, np.inf], [2.0, 3.0]]), "infinity"),
        (np.arange(4.0), "2-D"),
    ],
)
def test_rejects_unusable_input(X: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kmeans(X, 1)
