"""Minimal NumPy reproduction of Exclusive Self Attention (XSA).

Paper: Shuangfei Zhai, "Exclusive Self Attention", arXiv:2603.09078 (2026).
https://arxiv.org/abs/2603.09078 . Notes: ``papers/exclusive_self_attention.md``.

Idea: after causal attention produces ``y_i = sum_j a_ij v_j`` for each head,
XSA removes the part of ``y_i`` that points along the token's *own* value
vector ``v_i``::

    z_i = y_i - (y_i . v_hat_i) v_hat_i,     v_hat_i = v_i / ||v_i||

This happens per head, before the output projection. This module measures the
paper's "attention similarity bias", ``cos(y_i, v_i)``, on synthetic values that
share a common direction (positively correlated, as the paper observes in
trained models). Standard attention scores high on it; XSA brings it to zero.

Shapes: ``q, k, v`` are ``(heads, T, d)``. Cost is the same O(H * T^2 * d) as
standard attention plus O(H * T * d) for the projection.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def causal_attention(q: Array, k: Array, v: Array) -> Array:
    """Standard causal scaled dot-product attention, per head."""
    t, d = q.shape[-2], q.shape[-1]
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(d)
    scores = np.where(np.tril(np.ones((t, t), dtype=bool)), scores, -np.inf)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v


def exclusive_projection(y: Array, v: Array, eps: float = 1e-12) -> Array:
    """Remove from each ``y_i`` its component along its own value ``v_i``."""
    v_hat = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)
    return y - np.sum(y * v_hat, axis=-1, keepdims=True) * v_hat


def exclusive_self_attention(q: Array, k: Array, v: Array) -> Array:
    """XSA: causal attention followed by the exclusive projection (two extra lines)."""
    return exclusive_projection(causal_attention(q, k, v), v)


def self_similarity(out: Array, v: Array) -> float:
    """Mean cosine similarity between each output ``y_i`` and its own value ``v_i``.

    Positions whose output is (numerically) the zero vector are skipped, because
    cosine is undefined there. Under XSA this always includes the first token: it
    can only attend to itself, so its whole output is projected away.
    """
    out_norm = np.linalg.norm(out, axis=-1)
    keep = out_norm > 1e-8 * np.linalg.norm(v, axis=-1)
    cos = np.sum(out * v, axis=-1) / (out_norm * np.linalg.norm(v, axis=-1) + 1e-300)
    return float(cos[keep].mean())


def demo(heads: int = 4, t: int = 64, d: int = 16, shared: float = 1.5, seed: int = 0) -> dict:
    """Compare ``cos(y_i, v_i)`` for SA vs XSA on correlated synthetic values."""
    rng = np.random.default_rng(seed)
    q, k = rng.normal(size=(2, heads, t, d))
    common = rng.normal(size=(heads, 1, d))
    v = rng.normal(size=(heads, t, d)) + shared * common  # values share a direction
    return {
        "sa_self_similarity": self_similarity(causal_attention(q, k, v), v),
        "xsa_self_similarity": self_similarity(exclusive_self_attention(q, k, v), v),
    }


if __name__ == "__main__":
    for name, value in demo().items():
        print(f"{name}: {value:+.3f}")
