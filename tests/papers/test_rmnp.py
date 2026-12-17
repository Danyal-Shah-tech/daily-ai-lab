import numpy as np

from papers.rmnp import cosine, newton_schulz, polar_factor, row_normalize, sweep


def test_identical_when_rows_are_already_orthogonal() -> None:
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(32, 8)))  # 32 x 8, orthonormal columns
    V = (Q * rng.uniform(0.5, 3.0, size=8)).T  # 8 x 32, orthogonal rows of different norms
    assert np.allclose(row_normalize(V), polar_factor(V), atol=1e-10)


def test_polar_factor_has_orthonormal_rows_and_row_norm_has_unit_rows() -> None:
    rng = np.random.default_rng(1)
    V = rng.normal(size=(6, 20))
    P = polar_factor(V)
    assert np.allclose(P @ P.T, np.eye(6), atol=1e-10)
    assert np.allclose(np.linalg.norm(row_normalize(V), axis=1), 1.0)


def test_newton_schulz_approximates_polar_factor_in_both_orientations() -> None:
    rng = np.random.default_rng(2)
    for shape in [(16, 64), (64, 16)]:
        V = rng.normal(size=shape)
        assert cosine(newton_schulz(V), polar_factor(V)) > 0.97


def test_agreement_degrades_as_rows_become_correlated() -> None:
    rows = sweep(shareds=(0.0, 1.0, 3.0))
    row_norm_cos = [r[2] for r in rows]
    assert row_norm_cos[0] > 0.95
    assert row_norm_cos[0] > row_norm_cos[1] > row_norm_cos[2]
    assert all(r[3] > 0.97 for r in rows)  # Newton-Schulz is unaffected
