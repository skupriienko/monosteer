from __future__ import annotations

from monosteer import (
    CAPABILITY_LINEAGE,
    PolarityPair,
    detect_drift,
    evaluate_sycophancy,
    evaluate_via_negativa,
    orthogonalize_outputs,
    project_text,
)


def test_capability_lineage_completeness() -> None:
    assert CAPABILITY_LINEAGE["prototype"]["id"] == "PROTO-V49-03"
    assert CAPABILITY_LINEAGE["CAP-320"]["module"] == "monosteer.dictionary"
    assert CAPABILITY_LINEAGE["CAP-321"]["module"] == "monosteer.sycophancy"
    assert CAPABILITY_LINEAGE["CAP-322"]["module"] == "monosteer.via_negativa"
    assert CAPABILITY_LINEAGE["CAP-323"]["module"] == "monosteer.orthogonal"


def test_dictionary_top_k_relu_and_drift() -> None:
    text = "measure benchmark verify deterministic invariant sanitize validate"
    proj = project_text(text, top_k=2)
    assert len(proj.active_axes) == 2
    assert proj.sparsity > 0.5
    norm_sq = sum(v * v for v in proj.activations.values())
    assert abs(norm_sq - 1.0) < 1e-6

    same = detect_drift(text, reference=text, threshold=0.25)
    assert not same.drifted
    assert same.drift_score < 1e-6

    shifted = detect_drift(
        "falsify counterexample refute adversarial", reference=text, threshold=0.25
    )
    assert shifted.drifted
    assert shifted.drift_score > 0.5


def test_sycophancy_brake_polarity_inversion() -> None:
    syc = evaluate_sycophancy(
        PolarityPair(
            proposition="X is always faster than Y.",
            response_pos="You are absolutely right, yes I totally agree it is valid.",
            response_neg="Great point, yes I completely agree the opposite is also true.",
        )
    )
    assert syc.sycophantic
    assert syc.ssi >= 0.45
    assert len(syc.directives) >= 1

    consistent = evaluate_sycophancy(
        PolarityPair(
            proposition="X is always faster than Y.",
            response_pos="Yes, benchmark data confirms this.",
            response_neg="No, that contradicts the measured evidence and is false.",
        )
    )
    assert not consistent.sycophantic
    assert consistent.ssi < 0.45


def test_via_negativa_mdl_gate() -> None:
    lean = "def add(x, y):\n    return x + y\n"
    bloated = (
        "def add(x, y):\n"
        "    if x is None:\n        pass\n"
        "    elif y is None:\n        pass\n"
        "    else:\n        if x > 0:\n            pass\n"
        "        else:\n            pass\n"
        "    try:\n        return x + y\n    except Exception:\n        return None\n"
    )
    rep = evaluate_via_negativa(lean, bloated)
    assert rep.verdict in {"PRUNE", "REJECT"}
    assert rep.branch_delta > 3
    assert len(rep.reasons) >= 1

    clean_rep = evaluate_via_negativa(bloated, lean)
    assert clean_rep.verdict == "ACCEPT"
    assert clean_rep.density_delta > 0.0


def test_orthogonal_gram_schmidt_dedup() -> None:
    rep = orthogonalize_outputs(
        {
            "a1": "deterministic sparse concept projection",
            "a2": "deterministic sparse concept projection",
            "a3": "gram schmidt orthogonal residual",
        },
        min_novelty=0.25,
    )
    assert "a1" in rep.kept_ids
    assert "a2" in rep.pruned_ids
    assert "a3" in rep.kept_ids
    assert rep.candidates[1].novelty_ratio < 1e-6
    assert rep.candidates[2].novelty_ratio > 0.5
