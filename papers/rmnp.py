"""Minimal reproduction of RMNP's core claim: row normalization approximates Muon.

Paper: Shenyang Deng, Zhuoli Ouyang, Tianyu Pang, Zihang Liu, Ruochen Jin,
Shuhua Yu, Yaoqing Yang, "RMNP: Row-Momentum Normalized Preconditioning for
Scalable Matrix-Based Optimization", arXiv:2603.20527 (2026).
https://arxiv.org/abs/2603.20527 . Notes: ``papers/rmnp.md``.

Muon replaces a momentum matrix ``V`` (m x n) by its orthogonal polar factor
``U V^T`` (from the SVD), approximated with Newton-Schulz iterations at
O(m n min(m, n)) cost. RMNP instead divides each row by its l2 norm, i.e.
``diag(V V^T)^(-1/2) V``, at O(m n) cost. The two coincide when ``V V^T`` is
diagonal; the paper argues Transformer momenta have diagonally dominant Gram
matrices, so the approximation is close.

This module measures that agreement directly on synthetic matrices whose row
correlation is controlled, reporting the Gram matrix's diagonal-dominance
ratio and the cosine similarity between the two update directions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def polar_factor(V: Array) -> Array:
    """Exact orthogonalization ``U @ Vt`` from the thin SVD (what Muon approximates)."""
    U, _, Vt = np.linalg.svd(V, full_matrices=False)
    return U @ Vt


def newton_schulz(V: Array, steps: int = 5) -> Array:
    """Muon's quintic Newton-Schulz iteration (coefficients from Jordan et al., 2024).

    Tuned for speed, not exactness: singular values land roughly in [0.7, 1.2].
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = V / (np.linalg.norm(V) + 1e-7)
    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transpose else X


def row_normalize(V: Array, eps: float = 1e-12) -> Array:
    """RMNP's preconditioner: each row divided by its own l2 norm."""
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), eps)


def diagonal_dominance(V: Array) -> float:
    """Mean over rows of |G_ii| / sum_{j != i} |G_ij| for the Gram matrix ``G = V V^T``."""
    G = np.abs(V @ V.T)
    off = G.sum(axis=1) - np.diag(G)
    return float(np.mean(np.diag(G) / np.maximum(off, 1e-12)))


def cosine(A: Array, B: Array) -> float:
    """Cosine similarity of two matrices viewed as flat vectors."""
    return float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B)))


def correlated_matrix(m: int, n: int, shared: float, rng: np.random.Generator) -> Array:
    """Random m x n matrix whose rows share a common direction with weight ``shared``."""
    common = rng.normal(size=(1, n))
    return rng.normal(size=(m, n)) + shared * common


def sweep(
    m: int = 64, n: int = 256, shareds: tuple[float, ...] = (0.0, 0.1, 0.3, 1.0, 3.0)
) -> list[tuple[float, float, float, float]]:
    """Per correlation level: (shared, diag-dominance, cos(RMNP, polar), cos(NS5, polar))."""
    rng = np.random.default_rng(0)
    rows = []
    for s in shareds:
        V = correlated_matrix(m, n, s, rng)
        P = polar_factor(V)
        rows.append(
            (s, diagonal_dominance(V), cosine(row_normalize(V), P), cosine(newton_schulz(V), P))
        )
    return rows


if __name__ == "__main__":
    print(f"{'shared':>6} {'diag-dom':>9} {'cos(RMNP,polar)':>16} {'cos(NS5,polar)':>15}")
    for s, dom, c_row, c_ns in sweep():
        print(f"{s:6.1f} {dom:9.2f} {c_row:16.3f} {c_ns:15.3f}")
