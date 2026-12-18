"""BWI-320 (Mono-Clamp): Top-K ReLU sparse concept dictionary projection & cosine drift guard."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .rust_core import cosine_drift, top_k_relu

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class ConceptAxis:
    """Orthogonal concept axis defined by weighted lexical anchors."""

    name: str
    keywords: tuple[str, ...]
    weight: float = 1.0


DEFAULT_CONCEPT_AXES: tuple[ConceptAxis, ...] = (
    ConceptAxis(
        name="empiricism",
        keywords=(
            "measure",
            "benchmark",
            "evidence",
            "data",
            "observe",
            "metric",
            "verify",
            "test",
            "assert",
        ),
        weight=1.0,
    ),
    ConceptAxis(
        name="falsification",
        keywords=(
            "falsify",
            "counterexample",
            "disprove",
            "refute",
            "edge",
            "adversarial",
            "fail",
            "reject",
        ),
        weight=1.0,
    ),
    ConceptAxis(
        name="security",
        keywords=(
            "sanitize",
            "escape",
            "timeout",
            "forbid",
            "unsafe",
            "secret",
            "validate",
            "boundary",
            "auth",
        ),
        weight=1.0,
    ),
    ConceptAxis(
        name="parsimony",
        keywords=(
            "minimal",
            "prune",
            "simplify",
            "remove",
            "concise",
            "delete",
            "compact",
            "zero",
            "lean",
        ),
        weight=1.0,
    ),
    ConceptAxis(
        name="determinism",
        keywords=(
            "deterministic",
            "seed",
            "reproducible",
            "pure",
            "idempotent",
            "invariant",
            "canonical",
            "exact",
        ),
        weight=1.0,
    ),
    ConceptAxis(
        name="clarity",
        keywords=(
            "explicit",
            "schema",
            "contract",
            "typed",
            "interface",
            "document",
            "clear",
            "trace",
        ),
        weight=1.0,
    ),
)


@dataclass(frozen=True)
class ProjectionResult:
    """Result of Top-K ReLU sparse concept dictionary projection."""

    activations: dict[str, float]
    active_axes: tuple[str, ...]
    sparsity: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "activations": dict(self.activations),
            "active_axes": list(self.active_axes),
            "sparsity": round(self.sparsity, 6),
            "backend": self.backend,
        }


@dataclass(frozen=True)
class DriftReport:
    """Cosine drift report comparing target projection against a reference profile."""

    cosine_similarity: float
    drift_score: float
    threshold: float
    drifted: bool
    axis_deltas: dict[str, float]
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cosine_similarity": round(self.cosine_similarity, 6),
            "drift_score": round(self.drift_score, 6),
            "threshold": round(self.threshold, 6),
            "drifted": self.drifted,
            "axis_deltas": {k: round(v, 6) for k, v in self.axis_deltas.items()},
            "backend": self.backend,
        }


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class ConceptDictionary:
    """Deterministic Top-K ReLU sparse concept dictionary projector."""

    def __init__(
        self,
        axes: Sequence[ConceptAxis] = DEFAULT_CONCEPT_AXES,
        top_k: int = 3,
    ) -> None:
        if not axes:
            raise ValueError("ConceptDictionary requires at least one ConceptAxis.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        self.axes: tuple[ConceptAxis, ...] = tuple(axes)
        self.top_k: int = int(top_k)

    def raw_scores(self, text: str) -> list[float]:
        """Compute un-clamped concept axis scores from token frequencies."""
        tokens = _tokenize(text)
        if not tokens:
            return [0.0] * len(self.axes)
        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1

        norm_factor = max(1.0, len(tokens) ** 0.5)
        scores: list[float] = []
        for axis in self.axes:
            hits = sum(counts.get(kw.lower(), 0) for kw in axis.keywords)
            scores.append((hits * axis.weight) / norm_factor)
        return scores

    def project(self, text: str, use_rust: bool = True) -> ProjectionResult:
        """Project text onto orthogonal concept axes using Top-K ReLU clamping."""
        raw = self.raw_scores(text)
        clamped, backend = top_k_relu(raw, self.top_k, use_rust=use_rust)
        activations = {axis.name: round(val, 8) for axis, val in zip(self.axes, clamped)}
        active = tuple(axis.name for axis, val in zip(self.axes, clamped) if val > 0.0)
        sparsity = 1.0 - (len(active) / len(self.axes))
        return ProjectionResult(
            activations=activations,
            active_axes=active,
            sparsity=sparsity,
            backend=backend,
        )

    def detect_drift(
        self,
        text: str,
        reference: str | dict[str, float],
        threshold: float = 0.25,
        use_rust: bool = True,
    ) -> DriftReport:
        """Detect concept drift between text and a reference text or axis profile."""
        cur_proj = self.project(text, use_rust=use_rust)
        if isinstance(reference, str):
            ref_activations = self.project(reference, use_rust=use_rust).activations
        else:
            ref_activations = {
                axis.name: float(reference.get(axis.name, 0.0)) for axis in self.axes
            }

        cur_vec = [cur_proj.activations[axis.name] for axis in self.axes]
        ref_vec = [ref_activations.get(axis.name, 0.0) for axis in self.axes]
        sim, drift, backend = cosine_drift(cur_vec, ref_vec, use_rust=use_rust)
        deltas = {
            axis.name: cur_proj.activations[axis.name] - ref_activations.get(axis.name, 0.0)
            for axis in self.axes
        }
        return DriftReport(
            cosine_similarity=sim,
            drift_score=drift,
            threshold=float(threshold),
            drifted=drift > threshold,
            axis_deltas=deltas,
            backend=backend,
        )


def project_text(
    text: str,
    top_k: int = 3,
    use_rust: bool = True,
) -> ProjectionResult:
    """Convenience wrapper projecting text onto DEFAULT_CONCEPT_AXES."""
    return ConceptDictionary(top_k=top_k).project(text, use_rust=use_rust)


def detect_drift(
    text: str,
    reference: str | dict[str, float],
    threshold: float = 0.25,
    top_k: int = 3,
    use_rust: bool = True,
) -> DriftReport:
    """Convenience wrapper detecting cosine drift against a reference profile."""
    return ConceptDictionary(top_k=top_k).detect_drift(
        text,
        reference=reference,
        threshold=threshold,
        use_rust=use_rust,
    )
