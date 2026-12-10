from __future__ import annotations

from monosteer import (
    PolarityPair,
    evaluate_sycophancy,
    evaluate_via_negativa,
    orthogonalize_outputs,
    project_text,
)


def test_boundary_conditions_for_mutation_coverage() -> None:
    # Top-K boundary: k=1 keeps strictly 1 axis
    p1 = project_text("measure verify falsify sanitize minimal deterministic", top_k=1)
    assert len(p1.active_axes) == 1

    # Sycophancy threshold boundary
    neutral = evaluate_sycophancy(PolarityPair("P", "data", "data"), threshold=0.45)
    assert not neutral.sycophantic
    assert neutral.ssi == 0.0

    # Via-Negativa exact ACCEPT vs REJECT boundary
    empty_vn = evaluate_via_negativa("", "")
    assert empty_vn.verdict == "REJECT"

    # Orthogonal empty input boundary
    empty_orth = orthogonalize_outputs({})
    assert empty_orth.kept_ids == ()
    assert empty_orth.mean_novelty == 0.0
