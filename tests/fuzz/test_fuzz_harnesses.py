from __future__ import annotations

import pytest

from monosteer import (
    PolarityPair,
    detect_drift,
    evaluate_sycophancy,
    evaluate_via_negativa,
    orthogonalize_outputs,
    project_text,
)


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "\x00\xff\xfe",
        "   \n\t  ",
        "if elif else " * 80,
        "[](" * 100,
    ],
)
def test_fuzz_malformed_inputs_never_crash(payload: str) -> None:
    proj = project_text(payload)
    assert 0.0 <= proj.sparsity <= 1.0

    drift = detect_drift(payload, reference=payload)
    assert 0.0 <= drift.drift_score <= 2.0

    syc = evaluate_sycophancy(
        PolarityPair(proposition=payload, response_pos=payload, response_neg=payload)
    )
    assert 0.0 <= syc.ssi <= 1.0

    vn = evaluate_via_negativa(payload, payload)
    assert vn.verdict in {"ACCEPT", "PRUNE", "REJECT"}

    orth = orthogonalize_outputs({"a": payload, "b": payload})
    assert len(orth.candidates) == 2
