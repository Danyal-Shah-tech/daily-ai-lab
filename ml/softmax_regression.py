"""Multinomial logistic (softmax) regression trained with batch gradient descent.

Model: ``p(y = k | x) = softmax(x @ W + b)_k``. Training minimises the mean
cross-entropy plus an L2 penalty ``(l2 / 2) * ||W||^2``. Because the softmax and
cross-entropy fit together so neatly, the gradient of the loss w.r.t. the logits
is simply ``(probs - one_hot(y)) / n``.

Numerical stability: the max logit is subtracted from every row before
exponentiating, which leaves softmax unchanged but prevents overflow.

Experiment (``python -m ml.softmax_regression``) trains on the scikit-learn
"digits" dataset (8x8 handwritten digits, a copy of the UCI ML hand-written
digits test set) and saves the training-loss curve to ``ml/softmax_loss.png``.

Complexity per epoch: O(n * d * k) time, O(n * k + d * k) memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def softmax(logits: FloatArray) -> FloatArray:
    """Row-wise softmax, shifted by the row max for stability.

    >>> softmax(np.array([[1000.0, 1000.0]])).round(3).tolist()
    [[0.5, 0.5]]
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxRegression:
    """Softmax classifier with L2 regularisation, fitted by full-batch gradient descent."""

    lr: float = 0.5
    epochs: int = 300
    l2: float = 1e-3
    W: FloatArray = field(init=False, repr=False)
    b: FloatArray = field(init=False, repr=False)
    loss_history: list[float] = field(init=False, default_factory=list)

    def fit(self, X: FloatArray, y: NDArray[np.int_]) -> SoftmaxRegression:
        n, d = X.shape
        k = int(y.max()) + 1
        self.W = np.zeros((d, k))
        self.b = np.zeros(k)
        onehot = np.eye(k)[y]
        self.loss_history = []
        for _ in range(self.epochs):
            probs = softmax(X @ self.W + self.b)
            nll = -np.log(probs[np.arange(n), y] + 1e-12).mean()
            self.loss_history.append(float(nll + 0.5 * self.l2 * np.sum(self.W**2)))
            grad_logits = (probs - onehot) / n
            self.W -= self.lr * (X.T @ grad_logits + self.l2 * self.W)
            self.b -= self.lr * grad_logits.sum(axis=0)
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        return softmax(X @ self.W + self.b)

    def predict(self, X: FloatArray) -> NDArray[np.int_]:
        return self.predict_proba(X).argmax(axis=1)


def run_experiment(plot_path: str = "ml/softmax_loss.png") -> float:
    """Train on sklearn digits, save the loss curve, return test accuracy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model = SoftmaxRegression().fit(scaler.transform(X_tr), y_tr)
    acc = float((model.predict(scaler.transform(X_te)) == y_te).mean())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(model.loss_history)
    ax.set(
        xlabel="epoch",
        ylabel="regularised cross-entropy",
        title=f"Softmax regression on digits (test acc {acc:.3f})",
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return acc


if __name__ == "__main__":
    print(f"test accuracy: {run_experiment():.3f}")
