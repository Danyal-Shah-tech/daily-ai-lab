"""Probability calibration: reliability bins, calibration error, temperature scaling.

A classifier is calibrated when its confidence means what it says: of all the
predictions made with 90% confidence, about 90% should be right. Accuracy says
nothing about this. It matters as soon as a program acts on the confidence, for
example to pass the unsure cases to a person.

Measuring it
    Sort predictions into equal-width confidence bins and compare the mean confidence
    with the accuracy in each bin. The expected calibration error (ECE) is the average
    gap, weighted by bin size. ECE is above zero even for a perfect model, because a
    bin with few points has a noisy accuracy, so ``ece_floor`` estimates how much of
    it is only noise.

Fixing it
    Temperature scaling (Guo et al., "On Calibration of Modern Neural Networks", ICML
    2017) divides all logits by one number T, fitted on data the model was not trained
    on. T > 1 makes the model less sure. The order of the classes in each row stays the
    same, so the predictions and the accuracy can't change. The negative log-likelihood
    is convex in ``1 / T``, so its slope changes sign once and bisection finds the best T.

Experiment (``python -m ml.calibration``) calibrates Gaussian naive Bayes and this repo's
softmax regression on the scikit-learn digits dataset (UCI hand-written digits), and saves
reliability diagrams to ``ml/calibration_reliability.png``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ml.softmax_regression import SoftmaxRegression, softmax

Array = NDArray[np.float64]
Labels = NDArray[np.int_]


class Reliability(NamedTuple):
    """One entry per non-empty confidence bin."""

    confidence: Array  # mean confidence in the bin
    accuracy: Array  # share of correct predictions in the bin
    weight: Array  # share of all points that fall in the bin


def reliability(probs: Array, y: Labels, n_bins: int = 10) -> Reliability:
    """Compare confidence (the largest probability per row) with accuracy, bin by bin."""
    if probs.ndim != 2 or len(probs) != len(y) or len(y) == 0:
        raise ValueError(f"need one label per row, got {probs.shape} and {np.shape(y)}")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    conf = probs.max(axis=1)
    hit = probs.argmax(axis=1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # confidence 1.0 joins the last bin
    count = np.bincount(bins, minlength=n_bins)
    used = count > 0
    mean_conf = np.bincount(bins, conf, n_bins)[used] / count[used]
    accuracy = np.bincount(bins, hit, n_bins)[used] / count[used]
    return Reliability(mean_conf, accuracy, count[used] / len(y))


def ece(probs: Array, y: Labels, n_bins: int = 10) -> float:
    """Expected calibration error, between 0 and 1.

    >>> ece(np.array([[0.9, 0.1], [0.9, 0.1]]), np.array([0, 1])).__round__(3)
    0.4
    """
    r = reliability(probs, y, n_bins)
    return float((r.weight * np.abs(r.confidence - r.accuracy)).sum())


def ece_floor(probs: Array, n_bins: int = 10, repeats: int = 200, seed: int = 0) -> float:
    """Mean ECE if ``probs`` were exactly right, by drawing the labels from ``probs``."""
    rng = np.random.default_rng(seed)
    cumulative = probs.cumsum(axis=1)
    cumulative[:, -1] = 1.0  # rounding must not leave a gap at the top
    draws = [(rng.random((len(probs), 1)) > cumulative).sum(axis=1) for _ in range(repeats)]
    return float(np.mean([ece(probs, y, n_bins) for y in draws]))


def nll(logits: Array, y: Labels, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood of the true classes, computed without overflow."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    return float((np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]).mean())


def fit_temperature(logits: Array, y: Labels, bounds: tuple[float, float] = (1e-3, 1e3)) -> float:
    """The temperature with the lowest NLL on held-out ``logits`` (log-probabilities also work).

    If every prediction is right, the best T is 0, and if the logits are no better than
    guessing it is infinite. In those cases the nearest bound is returned.
    """
    low, high = bounds
    if not 0 < low < high:
        raise ValueError("bounds must satisfy 0 < low < high")
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity")
    true = logits[np.arange(len(y)), y]

    def slope(temperature: float) -> float:
        """d NLL / d(1/T): the mean logit the model expects, minus the one it got."""
        return float(((softmax(logits / temperature) * logits).sum(axis=1) - true).mean())

    for _ in range(100):
        mid = float(np.sqrt(low * high))  # halve the range on a log scale
        if slope(mid) > 0:  # too sure of itself, so T must go up
            low = mid
        else:
            high = mid
    return float(np.sqrt(low * high))


def _compare(z_cal: Array, y_cal: Labels, z: Array, y: Labels) -> dict[str, float]:
    """Fit T on the calibration set and score the test set before and after."""
    t = fit_temperature(z_cal, y_cal)
    # Fit again without the worst 1% of calibration rows, to see how much T depends on them.
    behind = z_cal.max(axis=1) - z_cal[np.arange(len(y_cal)), y_cal]
    keep = np.argsort(behind)[: -max(1, round(0.01 * len(y_cal)))]
    t_trimmed = fit_temperature(z_cal[keep], y_cal[keep])
    return {
        "accuracy": float((z.argmax(axis=1) == y).mean()),
        "temperature": t,
        "temperature_trimmed": t_trimmed,
        "nll_before": nll(z, y),
        "nll_after": nll(z, y, t),
        "ece_before": ece(softmax(z), y),
        "ece_after": ece(softmax(z / t), y),
        "ece_trimmed": ece(softmax(z / t_trimmed), y),
        "ece_floor": ece_floor(softmax(z / t)),
    }


def run_experiment(
    plot_path: str | None = "ml/calibration_reliability.png",
    splits: int = 20,
    var_smoothing: float = 1e-3,
) -> dict[str, dict[str, float]]:
    """Average over random splits: half to train, a quarter to calibrate, a quarter to test."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    runs: dict[str, list[dict[str, float]]] = {"naive Bayes": [], "softmax regression": []}
    points: dict[str, list[tuple[Array, Array, Labels]]] = {name: [] for name in runs}
    for seed in range(splits):
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            X, y, test_size=0.5, random_state=seed, stratify=y
        )
        X_cal, X_te, y_cal, y_te = train_test_split(
            X_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest
        )
        bayes = GaussianNB(var_smoothing=var_smoothing).fit(X_tr, y_tr)
        linear = SoftmaxRegression().fit(X_tr, y_tr)
        logits = {
            "naive Bayes": [bayes.predict_joint_log_proba(A) for A in (X_cal, X_te)],
            "softmax regression": [A @ linear.W + linear.b for A in (X_cal, X_te)],
        }
        for name, (z_cal, z) in logits.items():
            stats = _compare(z_cal, y_cal, z, y_te)
            runs[name].append(stats)
            points[name].append((softmax(z), softmax(z / stats["temperature"]), y_te))
    if plot_path:
        _plot(points, plot_path)
    return {
        name: {key: float(np.mean([run[key] for run in rows])) for key in rows[0]}
        for name, rows in runs.items()
    }


def _plot(points: dict[str, list[tuple[Array, Array, Labels]]], path: str) -> None:
    """One reliability diagram per model, over the test points of all splits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(points), figsize=(9, 5.7), sharey=True, layout="constrained")
    for ax, (name, parts) in zip(axes, points.items(), strict=True):
        y = np.concatenate([part[2] for part in parts])
        ax.plot([0, 1], [0, 1], color="#8a8a8a", lw=1.2, ls="--", label="perfectly calibrated")
        for i, (label, color, marker) in enumerate(
            (("before", "#f47230", "o"), ("after temperature scaling", "#257de0", "s"))
        ):
            r = reliability(np.concatenate([part[i] for part in parts]), y)
            shown = r.weight * len(y) >= 30  # the accuracy of a tiny bin is mostly noise
            style = {"color": color, "marker": marker, "lw": 2, "label": label}
            ax.plot(r.confidence[shown], r.accuracy[shown], **style)
        ax.set(xlabel="confidence", title=name, xlim=(0, 1.03), ylim=(0, 1.03), aspect="equal")
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of predictions that were right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=3)
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    for model, stats in run_experiment().items():
        print(model)
        for key, value in stats.items():
            print(f"  {key}: {value:.3f}")
