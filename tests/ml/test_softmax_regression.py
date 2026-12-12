import numpy as np
import pytest

from ml.softmax_regression import SoftmaxRegression, softmax


def test_softmax_rows_sum_to_one_and_are_shift_invariant() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 4))
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p, softmax(z + 123.0))


def test_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 3))
    y = rng.integers(0, 3, size=20)
    W = rng.normal(size=(3, 3))
    l2 = 0.1

    def loss(W_: np.ndarray) -> float:
        p = softmax(X @ W_)
        return float(-np.log(p[np.arange(20), y]).mean() + 0.5 * l2 * np.sum(W_**2))

    analytic = X.T @ ((softmax(X @ W) - np.eye(3)[y]) / 20) + l2 * W
    numeric = np.zeros_like(W)
    eps = 1e-6
    for i in range(3):
        for j in range(3):
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            numeric[i, j] = (loss(Wp) - loss(Wm)) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_learns_separable_blobs_and_loss_decreases() -> None:
    rng = np.random.default_rng(2)
    centers = np.array([[0.0, 4.0], [4.0, 0.0], [-4.0, -4.0]])
    y = np.repeat(np.arange(3), 50)
    X = centers[y] + rng.normal(scale=0.5, size=(150, 2))
    model = SoftmaxRegression(lr=0.5, epochs=200).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.97
    assert model.loss_history[-1] < model.loss_history[0]


def test_predict_before_fit_gives_clear_error() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        SoftmaxRegression().predict(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("X", "y", "message"),
    [
        (np.zeros((3, 2)), np.array([0, 1]), "1-D with 3 labels"),
        (np.zeros(3), np.array([0, 1, 1]), "2-D"),
        (np.zeros((3, 2)), np.array([0.5, 1.0, 0.0]), "integers"),
        (np.zeros((3, 2)), np.array([0, -1, 1]), "non-negative"),
    ],
)
def test_fit_rejects_bad_input(X: np.ndarray, y: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SoftmaxRegression(epochs=1).fit(X, y)


def test_n_classes_fixes_output_width_and_feature_check() -> None:
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    model = SoftmaxRegression(epochs=5, n_classes=4).fit(X, np.array([0, 1]))
    assert model.predict_proba(X).shape == (2, 4)
    assert 0.0 <= model.score(X, np.array([0, 1])) <= 1.0
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="out of range"):
        SoftmaxRegression(n_classes=2).fit(X, np.array([0, 2]))


def test_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError):
        SoftmaxRegression(lr=0)
