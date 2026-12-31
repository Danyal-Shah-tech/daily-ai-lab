import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.linear_model import Ridge

from ml.calibration import ece, fit_temperature, nll
from ml.softmax_regression import softmax
from papers.loo_calibration import calibrate_ridge, fit_ridge


def digits(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(y))
    return X[order[:n]] / 16, y[order[:n]], X[order[n:]] / 16, y[order[n:]]


def test_scores_match_sklearn_ridge() -> None:
    X, y, X_new, _ = digits(150)
    ref = Ridge(alpha=0.7).fit(X, np.eye(10)[y])
    fit = fit_ridge(X, y, 0.7, 10)
    assert np.allclose(fit.scores(X_new), ref.predict(X_new))
    assert np.allclose(fit.in_sample, ref.predict(X))


@pytest.mark.parametrize("lam", [1e-3, 1.0, 100.0])
def test_loo_scores_equal_really_leaving_each_row_out(lam: float) -> None:
    X, y, _, _ = digits(80)
    fit = fit_ridge(X, y, lam, 10)
    for i in range(len(y)):
        rest = np.arange(len(y)) != i
        refit = fit_ridge(X[rest], y[rest], lam, 10)
        assert np.allclose(fit.loo[i], refit.scores(X[i : i + 1])[0], atol=1e-7)


def test_scaling_the_targets_only_scales_the_scores() -> None:
    # Why one factor is enough: fitting c * Y gives c * W, the same as T = 1 / c.
    X, y, X_new, _ = digits(120)
    base = Ridge(alpha=1.0).fit(X, np.eye(10)[y]).predict(X_new)
    scaled = Ridge(alpha=1.0).fit(X, 9.0 * np.eye(10)[y]).predict(X_new)
    assert np.allclose(scaled, 9.0 * base)


def test_loo_calibration_beats_raw_and_in_sample_scores_on_new_digits() -> None:
    X, y, X_new, y_new = digits(150, seed=3)
    fit = fit_ridge(X, y, 1.0, 10)
    z = fit.scores(X_new)
    t_loo, t_in = fit_temperature(fit.loo, y), fit_temperature(fit.in_sample, y)
    assert t_in < t_loo < 1  # raw scores are too unsure, training scores too flattering
    assert ece(softmax(z), y_new) > 0.6
    assert ece(softmax(z / t_loo), y_new) < 0.06
    assert nll(z, y_new, t_loo) < nll(z, y_new, t_in)


def test_calibrate_ridge_picks_the_lowest_loo_loss() -> None:
    X, y, _, _ = digits(150)
    lams = np.array([1e-2, 1.0, 1e3])
    fit, t, lam = calibrate_ridge(X, y, 10, lams)
    losses = [
        nll(f.loo, y, fit_temperature(f.loo, y)) for f in (fit_ridge(X, y, v, 10) for v in lams)
    ]
    assert lam == lams[int(np.argmin(losses))]
    assert nll(fit.loo, y, t) == pytest.approx(min(losses))


def test_bad_input() -> None:
    X, y, _, _ = digits(20)
    with pytest.raises(ValueError, match="positive"):
        fit_ridge(X, y, 0.0, 10)
    with pytest.raises(ValueError, match="2 rows"):
        fit_ridge(X[:1], y[:1], 1.0, 10)
    with pytest.raises(ValueError, match="empty"):
        calibrate_ridge(X, y, 10, np.array([]))
