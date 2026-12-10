import numpy as np

from papers.exclusive_self_attention import (
    causal_attention,
    demo,
    exclusive_projection,
    exclusive_self_attention,
)


def test_causal_attention_ignores_future_tokens() -> None:
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(3, 2, 6, 4))
    out = causal_attention(q, k, v)
    v2 = v.copy()
    v2[:, 3:] += 100.0  # change only future positions relative to t < 3
    assert np.allclose(out[:, :3], causal_attention(q, k, v2)[:, :3])
    assert np.allclose(out[:, 0], v[:, 0])  # first token can only attend to itself


def test_xsa_output_is_orthogonal_to_own_value() -> None:
    rng = np.random.default_rng(1)
    q, k, v = rng.normal(size=(3, 4, 10, 8))
    z = exclusive_self_attention(q, k, v)
    assert np.allclose(np.sum(z * v, axis=-1), 0.0, atol=1e-10)


def test_projection_keeps_orthogonal_part_unchanged() -> None:
    v = np.array([[[1.0, 0.0, 0.0]]])
    y = np.array([[[2.0, 3.0, -1.0]]])
    assert np.allclose(exclusive_projection(y, v), [[[0.0, 3.0, -1.0]]])


def test_demo_shows_similarity_bias_removed() -> None:
    result = demo()
    assert result["sa_self_similarity"] > 0.5
    assert abs(result["xsa_self_similarity"]) < 1e-9


def test_first_token_output_vanishes_under_xsa() -> None:
    rng = np.random.default_rng(2)
    q, k, v = rng.normal(size=(3, 2, 5, 4))
    assert np.allclose(exclusive_self_attention(q, k, v)[:, 0], 0.0)
