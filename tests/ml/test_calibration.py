import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from ml.calibration import ece, ece_floor, fit_temperature, nll, reliability
from ml.softmax_regression import softmax


def sampled(n: int, sharpen: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Labels drawn from softmax(z), and the logits ``sharpen * z`` that the model reports."""
    rng = np.random.default_rng(seed)
    z = rng.normal(scale=2.0, size=(n, 4))
    y = (z + rng.gumbel(size=z.shape)).argmax(axis=1)  # the Gumbel-max trick
    return sharpen * z, y


def test_reliability_and_ece_by_hand() -> None:
    top = np.array([0.55, 0.55, 0.95, 0.95])
    probs = np.column_stack([top, 1 - top])
    y = np.array([0, 1, 0, 0])  # one of two right at 0.55, both right at 0.95
    r = reliability(probs, y)
    assert np.allclose(r.confidence, [0.55, 0.95])
    assert np.allclose(r.accuracy, [0.5, 1.0])
    assert np.allclose(r.weight, [0.5, 0.5])
    assert ece(probs, y) == pytest.approx(0.05)


def test_recovers_a_known_temperature_and_fixes_the_error() -> None:
    logits, y = sampled(20_000, sharpen=3.0)
    t = fit_temperature(logits, y)
    assert t == pytest.approx(3.0, rel=0.05)
    assert ece(softmax(logits), y) > 0.1
    assert ece(softmax(logits / t), y) < 0.02


def test_matches_a_general_optimiser() -> None:
    logits, y = sampled(500, sharpen=0.4, seed=1)
    ref = minimize_scalar(lambda log_t: nll(logits, y, np.exp(log_t)), bounds=(-5, 5))
    assert fit_temperature(logits, y) == pytest.approx(np.exp(ref.x), rel=1e-3)


def test_matches_sklearn() -> None:
    X, y = load_digits(return_X_y=True)
    model = LogisticRegression(C=0.001, max_iter=500).fit(X[:600], y[:600])
    ref = CalibratedClassifierCV(FrozenEstimator(model), method="temperature")
    ref.fit(X[600:1200], y[600:1200])
    t = fit_temperature(model.decision_function(X[600:1200]), y[600:1200])
    ours = softmax(model.decision_function(X[1200:]) / t)
    assert np.allclose(ours, ref.predict_proba(X[1200:]), atol=1e-3)


def test_scaling_never_changes_the_prediction() -> None:
    logits, _ = sampled(1_000)
    for t in (0.05, 0.5, 20.0):
        assert np.array_equal(softmax(logits / t).argmax(axis=1), logits.argmax(axis=1))


def test_a_few_very_confident_mistakes_decide_the_temperature() -> None:
    logits, y = sampled(400, seed=2)
    bad = np.tile([0.0, 200.0, 0.0, 0.0], (4, 1))  # 1% of rows, sure of the wrong class
    spoiled = fit_temperature(np.vstack([logits, bad]), np.append(y, [0] * 4))
    assert fit_temperature(logits, y) < 1.3
    assert spoiled > 2.5


def test_floor_is_what_a_perfect_model_scores() -> None:
    logits, y = sampled(400)
    probs = softmax(logits)
    assert ece(probs, y) == pytest.approx(ece_floor(probs), abs=0.03)
    assert ece_floor(probs) > ece_floor(softmax(sampled(8_000)[0]), repeats=30) > 0


def test_bounds_and_bad_input() -> None:
    logits = np.array([[2.0, 0.0], [0.0, 1.0]])
    assert fit_temperature(logits, np.array([0, 1]), (0.1, 10)) == pytest.approx(0.1)
    assert fit_temperature(logits, np.array([1, 0]), (0.1, 10)) == pytest.approx(10)
    assert np.isfinite(nll(1e6 * logits, np.array([1, 0])))
    with pytest.raises(ValueError, match="NaN"):
        fit_temperature(np.array([[np.nan, 0.0]]), np.array([0]))
    with pytest.raises(ValueError, match="bounds"):
        fit_temperature(logits, np.array([0, 1]), (2.0, 1.0))
    with pytest.raises(ValueError, match="one label per row"):
        ece(softmax(logits), np.array([0]))
    with pytest.raises(ValueError, match="n_bins"):
        ece(softmax(logits), np.array([0, 1]), n_bins=0)
