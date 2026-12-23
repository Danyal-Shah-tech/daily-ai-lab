"""Principal component analysis from scratch, via the SVD of the centred data.

For centred data ``Xc = X - mean`` with SVD ``Xc = U S V^T``:

- the principal directions are the rows of ``V^T`` (orthonormal);
- the variance along direction i is ``S_i^2 / (n - 1)``;
- projecting onto the first k directions, ``Xc @ V_k``, keeps the most variance
  any k-dimensional linear projection can keep (Eckart-Young).

Using the SVD instead of eigendecomposing the covariance ``Xc^T Xc / (n-1)``
avoids forming that matrix, which squares the condition number and loses
precision for small components.

Signs of singular vectors are arbitrary; we flip each component so its
largest-magnitude loading is positive, which makes results reproducible.

Experiment (``python -m ml.pca``) uses the scikit-learn digits dataset (UCI ML
hand-written digits) and saves the cumulative explained-variance curve to
``ml/pca_variance.png``.

Complexity: O(n d min(n, d)) time for the thin SVD, O(n d) memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class PCA:
    n_components: int
    mean_: Array = field(init=False, repr=False)
    components_: Array = field(init=False, repr=False)
    explained_variance_: Array = field(init=False, repr=False)
    explained_variance_ratio_: Array = field(init=False, repr=False)

    def fit(self, X: Array) -> PCA:
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        if not 1 <= self.n_components <= min(n, d):
            raise ValueError(f"n_components must be in [1, {min(n, d)}]")
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt *= signs[:, None]
        var = S**2 / (n - 1)
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X: Array) -> Array:
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: Array) -> Array:
        return Z @ self.components_ + self.mean_


def components_for_variance(X: Array, target: float) -> int:
    """Smallest k whose components explain at least ``target`` of the variance."""
    ratios = PCA(min(X.shape)).fit(X).explained_variance_ratio_
    return int(np.searchsorted(np.cumsum(ratios), target) + 1)


def run_experiment(plot_path: str = "ml/pca_variance.png") -> dict[str, int]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_digits

    X = load_digits().data
    cum = np.cumsum(PCA(X.shape[1]).fit(X).explained_variance_ratio_)
    needed = {f"{int(t * 100)}%": components_for_variance(X, t) for t in (0.5, 0.9, 0.95, 0.99)}

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(cum) + 1), cum)
    for t in (0.9, 0.95):
        ax.axhline(t, ls="--", lw=0.8, color="grey")
    ax.set(
        xlabel="number of components",
        ylabel="cumulative explained variance",
        title="PCA on digits (64 pixel features)",
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return needed


if __name__ == "__main__":
    for target, k in run_experiment().items():
        print(f"{target} of variance: {k} components")
