from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from monosteer.rust_core import (
    cosine_drift,
    gram_schmidt_orthogonalize,
    mdl_density,
    top_k_relu,
)


@given(
    st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=12,
    ),
    st.integers(min_value=1, max_value=6),
)
def test_rust_python_top_k_relu_parity(scores: list[float], k: int) -> None:
    r_vec, _ = top_k_relu(scores, k, use_rust=True)
    p_vec, _ = top_k_relu(scores, k, use_rust=False)
    assert len(r_vec) == len(p_vec)
    for rv, pv in zip(r_vec, p_vec):
        assert abs(rv - pv) < 1e-6


@given(
    st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
)
def test_rust_python_cosine_drift_parity(a: list[float], b: list[float]) -> None:
    r_sim, r_drift, _ = cosine_drift(a, b, use_rust=True)
    p_sim, p_drift, _ = cosine_drift(a, b, use_rust=False)
    assert abs(r_sim - p_sim) < 1e-6
    assert abs(r_drift - p_drift) < 1e-6


@given(
    st.integers(min_value=0, max_value=500),
    st.integers(min_value=0, max_value=500),
    st.integers(min_value=0, max_value=100),
)
def test_rust_python_mdl_density_parity(f: int, s: int, b: int) -> None:
    r_den, _ = mdl_density(f, s, b, use_rust=True)
    p_den, _ = mdl_density(f, s, b, use_rust=False)
    assert abs(r_den - p_den) < 1e-9


@given(
    st.lists(
        st.lists(
            st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            min_size=3,
            max_size=5,
        ),
        min_size=1,
        max_size=4,
    )
)
def test_rust_python_gram_schmidt_parity(vecs: list[list[float]]) -> None:
    r_res, _ = gram_schmidt_orthogonalize(vecs, use_rust=True)
    p_res, _ = gram_schmidt_orthogonalize(vecs, use_rust=False)
    assert len(r_res) == len(p_res)
    for (_, r_nov), (_, p_nov) in zip(r_res, p_res):
        assert abs(r_nov - p_nov) < 1e-5
