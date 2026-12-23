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
