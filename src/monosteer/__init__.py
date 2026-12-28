"""monosteer: Deterministic sparse-feature concept steering, sycophancy suppressor & drift guard."""

from __future__ import annotations

from .dictionary import (
    DEFAULT_CONCEPT_AXES,
    ConceptAxis,
    ConceptDictionary,
    DriftReport,
    ProjectionResult,
    detect_drift,
    project_text,
)
from .orthogonal import (
    CandidateVector,
    OrthogonalReport,
    orthogonalize_outputs,
)
from .rust_core import (
    cosine_drift,
    cosine_similarity,
    gram_schmidt_orthogonalize,
    mdl_density,
    top_k_relu,
    worker_status,
)
from .sycophancy import (
    PolarityPair,
    SycophancyReport,
    evaluate_sycophancy,
)
from .via_negativa import (
    PatchMetrics,
    ViaNegativaReport,
    evaluate_via_negativa,
    measure_patch,
)

__version__ = "0.1.2"

CAPABILITY_LINEAGE: dict[str, dict[str, str]] = {
    "prototype": {"id": "PROTO-V49-03", "package": "monosteer", "version": __version__},
    "CAP-320": {
        "name": "Mono-Clamp",
        "tier": "GREEN Top-5 ROI #3",
        "module": "monosteer.dictionary",
        "prototype": "PROTO-V49-03",
    },
    "CAP-321": {
        "name": "Sycophancy-Brake",
        "tier": "BLUE",
        "module": "monosteer.sycophancy",
        "prototype": "PROTO-V49-03",
    },
    "CAP-322": {
        "name": "Via-Negativa-Diff",
        "tier": "BLUE",
        "module": "monosteer.via_negativa",
        "prototype": "PROTO-V49-03",
    },
    "CAP-323": {
        "name": "Cliche-Orthogonalizer",
        "tier": "BLUE",
        "module": "monosteer.orthogonal",
        "prototype": "PROTO-V49-03",
    },
}

__all__ = [
    "CAPABILITY_LINEAGE",
    "DEFAULT_CONCEPT_AXES",
    "CandidateVector",
    "ConceptAxis",
    "ConceptDictionary",
    "DriftReport",
    "OrthogonalReport",
    "PatchMetrics",
    "PolarityPair",
    "ProjectionResult",
    "SycophancyReport",
    "ViaNegativaReport",
    "__version__",
    "cosine_drift",
    "cosine_similarity",
    "detect_drift",
    "evaluate_sycophancy",
    "evaluate_via_negativa",
    "gram_schmidt_orthogonalize",
    "mdl_density",
    "measure_patch",
    "orthogonalize_outputs",
    "project_text",
    "top_k_relu",
    "worker_status",
]
