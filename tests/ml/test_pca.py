import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from ml.pca import PCA, components_for_variance


def data(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(200, 3)) * [5.0, 2.0, 0.5]
    return latent @ rng.normal(size=(3, 8)) + rng.normal(scale=0.05, size=(200, 8)) + 3.0


def test_matches_sklearn_up_to_sign() -> None:
    X = data()
    ours = PCA(3).fit(X)
    ref = SkPCA(3, svd_solver="full").fit(X)
    assert np.allclose(ours.explained_variance_, ref.explained_variance_)
    assert np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_)
    assert np.allclose(np.abs(ours.components_ @ ref.components_.T), np.eye(3), atol=1e-8)


def test_components_orthonormal_and_reconstruction() -> None:
    X = data(1)
    full = PCA(8).fit(X)
    assert np.allclose(full.components_ @ full.components_.T, np.eye(8), atol=1e-10)
    assert np.allclose(full.inverse_transform(full.transform(X)), X)  # lossless at k = d
    three = PCA(3).fit(X)
    err = np.mean((three.inverse_transform(three.transform(X)) - X) ** 2)
    assert err < 0.01  # data is ~3-dimensional plus tiny noise


def test_sign_convention_is_deterministic() -> None:
    X = data(2)
    a = PCA(3).fit(X).components_
    b = PCA(3).fit(X[::-1]).components_  # same data, rows reordered
    assert np.allclose(a, b)
    assert np.all(a[np.arange(3), np.abs(a).argmax(axis=1)] > 0)


def test_components_for_variance_and_validation() -> None:
    # variance per latent axis is 25 : 4 : 0.25, so 2 components pass 99%, 3 pass 99.99%
    assert components_for_variance(data(), 0.9) == 1
    assert components_for_variance(data(), 0.99) == 2
    assert components_for_variance(data(), 0.9999) == 3
    with pytest.raises(ValueError):
        PCA(0).fit(data())
    with pytest.raises(ValueError):
        PCA(9).fit(data())


@pytest.mark.parametrize("value", [0.0, 0.1, 1 / 3, 1e6 + 0.1])
def test_constant_data_has_no_variance(value: float) -> None:
    X = np.full((7, 3), value)
    pca = PCA(2).fit(X)
    assert pca.explained_variance_.tolist() == [0.0, 0.0]
    assert pca.explained_variance_ratio_.tolist() == [0.0, 0.0]
    assert np.allclose(pca.inverse_transform(pca.transform(X)), X)
    with pytest.raises(ValueError, match="constant"):
        components_for_variance(X, 0.9)


def test_constant_column_changes_nothing() -> None:
    X = data()
    wider = np.column_stack([X, np.full(len(X), 1e9 + 0.1)])
    assert np.allclose(
        PCA(8).fit(wider).explained_variance_ratio_, PCA(8).fit(X).explained_variance_ratio_
    )


def test_all_of_the_variance_never_needs_more_components_than_exist() -> None:
    for seed in range(50):
        X = np.random.default_rng(seed).normal(size=(40, 8))
        assert components_for_variance(X, 1.0) == 8
    flat = np.outer(np.arange(40.0), np.ones(8))
    assert components_for_variance(flat, 1.0) == 1  # every column is the same


def test_bad_data_and_targets_are_rejected() -> None:
    for bad, message in (
        (np.ones(4), "2-D"),
        (np.ones((1, 3)), "2 rows"),
        (np.array([[1.0, np.nan], [2.0, 3.0]]), "NaN"),
    ):
        with pytest.raises(ValueError, match=message):
            PCA(1).fit(bad)
    for target in (0.0, 1.5):
        with pytest.raises(ValueError, match="target"):
            components_for_variance(data(), target)
