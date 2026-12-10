"""BWI-323 (Cliche-Orthogonalizer): Gram-Schmidt sparse-vector orthogonalization."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .rust_core import gram_schmidt_orthogonalize

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class CandidateVector:
    """Orthogonalization result for a single multi-agent candidate output."""

    agent_id: str
    text: str
    novelty_ratio: float
    redundancy_ratio: float
    kept: bool
    residual_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "novelty_ratio": round(self.novelty_ratio, 6),
            "redundancy_ratio": round(self.redundancy_ratio, 6),
            "kept": self.kept,
            "residual_norm": round(self.residual_norm, 6),
        }


@dataclass(frozen=True)
class OrthogonalReport:
    """Summary of Gram-Schmidt deduplication across multi-agent candidate outputs."""

    candidates: tuple[CandidateVector, ...]
    kept_ids: tuple[str, ...]
    pruned_ids: tuple[str, ...]
    mean_novelty: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "kept_ids": list(self.kept_ids),
            "pruned_ids": list(self.pruned_ids),
            "mean_novelty": round(self.mean_novelty, 6),
            "backend": self.backend,
        }


def _build_vectors(texts: Sequence[str]) -> list[list[float]]:
    tokenized = [_TOKEN_RE.findall(t.lower()) for t in texts]
    vocab = sorted({tok for toks in tokenized for tok in toks})
    if not vocab:
        return [[0.0] for _ in texts]
    idx_map = {tok: i for i, tok in enumerate(vocab)}
    vectors: list[list[float]] = []
    for toks in tokenized:
        vec = [0.0] * len(vocab)
        for tok in toks:
            vec[idx_map[tok]] += 1.0
        vectors.append(vec)
    return vectors


def orthogonalize_outputs(
    candidates: Mapping[str, str] | Sequence[tuple[str, str]],
    min_novelty: float = 0.25,
    use_rust: bool = True,
) -> OrthogonalReport:
    """Apply Modified Gram-Schmidt orthogonalization across ordered candidate outputs."""
    items = list(candidates.items()) if isinstance(candidates, Mapping) else list(candidates)
    if not items:
        return OrthogonalReport(
            candidates=(),
            kept_ids=(),
            pruned_ids=(),
            mean_novelty=0.0,
            backend="python",
        )

    texts = [text for _, text in items]
    dense_vecs = _build_vectors(texts)
    gs_results, backend = gram_schmidt_orthogonalize(dense_vecs, use_rust=use_rust)

    out_candidates: list[CandidateVector] = []
    kept_ids: list[str] = []
    pruned_ids: list[str] = []

    for (agent_id, text), (orth_vec, novelty) in zip(items, gs_results):
        residual_norm = math.sqrt(sum(x * x for x in orth_vec))
        redundancy = max(0.0, min(1.0, 1.0 - novelty))
        kept = novelty >= min_novelty
        if kept:
            kept_ids.append(agent_id)
        else:
            pruned_ids.append(agent_id)
        out_candidates.append(
            CandidateVector(
                agent_id=agent_id,
                text=text,
                novelty_ratio=novelty,
                redundancy_ratio=redundancy,
                kept=kept,
                residual_norm=residual_norm,
            )
        )

    mean_novelty = sum(c.novelty_ratio for c in out_candidates) / len(out_candidates)
    return OrthogonalReport(
        candidates=tuple(out_candidates),
        kept_ids=tuple(kept_ids),
        pruned_ids=tuple(pruned_ids),
        mean_novelty=mean_novelty,
        backend=backend,
    )
