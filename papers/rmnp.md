# RMNP: row normalization instead of Muon's orthogonalization

**Paper:** Shenyang Deng, Zhuoli Ouyang, Tianyu Pang, Zihang Liu, Ruochen Jin, Shuhua Yu,
Yaoqing Yang, *RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based
Optimization*, arXiv:2603.20527, 2026. [arxiv.org/abs/2603.20527](https://arxiv.org/abs/2603.20527)
**Code here:** [`rmnp.py`](rmnp.py)

## Summary

Muon trains weight matrices by replacing the momentum matrix with its orthogonalized version,
which is computed approximately with a few Newton-Schulz iterations. That step costs
O(m·n·min(m, n)) for an m×n matrix, and at large model sizes it becomes a noticeable share of
optimizer time. RMNP drops the orthogonalization and divides each row of the momentum by its
own ℓ2 norm. In matrix form that's `diag(V Vᵀ)^(-1/2) V`, which costs O(m·n). Everything else
stays as in Muon: the same momentum, the same max(1, m/n) learning-rate scaling, weight decay
of 0.1, and AdamW for the non-matrix parameters.

The justification is structural. Orthogonalizing V is `(V Vᵀ)^(-1/2) V`. If the Gram matrix
`V Vᵀ` is close to diagonal, keeping only its diagonal changes little. The authors report that
Transformer momenta have diagonally dominant Gram matrices, and they treat the equivalence as
an empirical hypothesis rather than a theorem.

The experiments cover GPT-2 (125M to 1.5B) on OpenWebText and FineWeb-Edu, and LLaMA-style
models (60M to 1B) on C4. RMNP slightly beats Muon's perplexity at every size reported and
clearly beats AdamW. Its preconditioning step runs 13 to 44 times faster than Newton-Schulz.
That speedup is for the preconditioner alone, not end-to-end training.

## What the reproduction shows

The cosine similarity between each update and the exact polar factor `U Vᵀ` (64×256 matrices,
with rows mixed with a shared direction of weight *s*):

| shared *s* | cos(RMNP, exact) | cos(Muon NS5, exact) |
|---|---|---|
| 0.0 | 0.967 | 0.985 |
| 0.3 | 0.952 | 0.984 |
| 1.0 | 0.744 | 0.982 |
| 3.0 | 0.399 | 0.987 |

When the rows are close to independent, row normalization is nearly as good as Muon's
iteration, and with exactly orthogonal rows it's identical (a test checks this). Once the rows
share a strong common direction, it falls apart while Newton-Schulz doesn't. So RMNP's benefit
depends on the paper's hypothesis holding for real gradients. My dominance ratio (diagonal over
the sum of off-diagonals) may not match the paper's exact definition, so I don't compare the
numbers directly.
