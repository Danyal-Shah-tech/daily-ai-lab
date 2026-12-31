"""Minimal reproduction of leave-one-out temperature scaling for ridge classifiers.

Paper: Farhad Pourkamali-Anaraki, Nisar R. Ahmed, "Calibration Without a Calibration Set:
Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers", arXiv:2612.39656
(2026). https://arxiv.org/abs/2612.39656 . Notes: ``papers/loo_calibration.md``.

A ridge classifier fits one-hot targets by least squares, so its scores lie roughly
between 0 and 1. Softmax turns scores that small into very unsure probabilities, and one
factor on the scores repairs it. The factor must be fitted on predictions for unseen
rows. For ridge those come for free: if ``s_i`` is the score of training row ``i`` and
``h_i`` its leverage (how far the row pulls the fit towards itself), the score from a
model trained without that row is exactly

    (s_i - h_i * y_i) / (1 - h_i)

so one fit replaces n of them.

Experiment (``python -m papers.loo_calibration``): scikit-learn digits (UCI hand-written
digits) with small training sets. Builds on :mod:`ml.calibration`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from ml.calibration import ece, fit_temperature, nll
from ml.softmax_regression import softmax

Array = NDArray[np.float64]
Labels = NDArray[np.int_]


class RidgeFit(NamedTuple):
    """A fitted ridge classifier and its scores on the rows it was trained on."""

    W: Array  # (d, k)
    b: Array  # (k,), not penalised
    in_sample: Array  # scores of the training rows, (n, k)
    loo: Array  # scores of each training row from a fit without that row, (n, k)

    def scores(self, X: Array) -> Array:
        """Class scores for new rows."""
        return X @ self.W + self.b


def fit_ridge(X: Array, y: Labels, lam: float, n_classes: int) -> RidgeFit:
    """Least squares on one-hot targets with penalty ``lam * |W|^2``."""
    if lam <= 0:
        raise ValueError("lam must be positive")
    if X.ndim != 2 or len(X) != len(y) or len(y) < 2:
        raise ValueError(f"need at least 2 rows with one label each, got {X.shape}, {y.shape}")
    Y = np.eye(n_classes)[y]
    mean_x, mean_y = X.mean(axis=0), Y.mean(axis=0)
    Xc = X - mean_x
    chol = cho_factor(Xc.T @ Xc + lam * np.eye(X.shape[1]), lower=True)
    W = cho_solve(chol, Xc.T @ (Y - mean_y))
    b = mean_y - mean_x @ W
    # Only the diagonal of the hat matrix is needed. The 1/n comes from the intercept.
    root = solve_triangular(chol[0], Xc.T, lower=True)
    h = (1 / len(X) + (root**2).sum(axis=0))[:, None]
    fitted = X @ W + b
    return RidgeFit(W, b, fitted, (fitted - h * Y) / (1 - h))


def calibrate_ridge(
    X: Array, y: Labels, n_classes: int, lams: NDArray[np.float64]
) -> tuple[RidgeFit, float, float]:
    """Choose the penalty and the temperature together, by leave-one-out log-loss.

    Returns ``(fit, temperature, lam)``. No row is set aside.
    """
    best: tuple[float, RidgeFit, float, float] | None = None
    for lam in lams:
        fit = fit_ridge(X, y, float(lam), n_classes)
        t = fit_temperature(fit.loo, y)
        loss = nll(fit.loo, y, t)
        if best is None or loss < best[0]:
            best = (loss, fit, t, float(lam))
    if best is None:
        raise ValueError("lams is empty")
    return best[1:]


def run_experiment(
    sizes: tuple[int, ...] = (100, 200, 400, 1200), splits: int = 30, lam: float = 1.0
) -> dict[int, dict[str, tuple[float, float, float]]]:
    """Mean (accuracy, ECE, log-loss) on unseen digits, per training size and method.

    ``held out`` gives up a fifth of the training rows to fit the temperature.
    """
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    out: dict[int, dict[str, tuple[float, float, float]]] = {}
    for n in sizes:
        runs: dict[str, list[tuple[float, float, float]]] = {}
        for seed in range(splits):
            A, X_te, y_a, y_te = train_test_split(X, y, train_size=n, random_state=seed, stratify=y)
            cut = n - n // 5
            full, part = fit_ridge(A, y_a, lam, 10), fit_ridge(A[:cut], y_a[:cut], lam, 10)
            tuned, t_tuned, _ = calibrate_ridge(A, y_a, 10, np.logspace(-2, 2, 9))
            for name, fit, t in (
                ("no scaling", full, 1.0),
                ("in-sample", full, fit_temperature(full.in_sample, y_a)),
                ("held out", part, fit_temperature(part.scores(A[cut:]), y_a[cut:])),
                ("leave-one-out", full, fit_temperature(full.loo, y_a)),
                ("leave-one-out, tuned penalty", tuned, t_tuned),
            ):
                z = fit.scores(X_te)
                acc = float((z.argmax(axis=1) == y_te).mean())
                runs.setdefault(name, []).append((acc, ece(softmax(z / t), y_te), nll(z, y_te, t)))
        out[n] = {name: tuple(np.mean(r, axis=0).tolist()) for name, r in runs.items()}
    return out


if __name__ == "__main__":
    for size, methods in run_experiment().items():
        print(f"{size} training rows")
        for name, (acc, err, loss) in methods.items():
            print(f"  {name:29} accuracy {acc:.3f}  ECE {err:.3f}  log-loss {loss:.3f}")
