"""BWI-322 (Via-Negativa-Diff): MDL functional-density vs structural-token/branch bloat gate."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .rust_core import mdl_density

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|->|[+\-*/=<>]")
_BRANCH_KEYWORDS = frozenset({"if", "elif", "else", "for", "while", "try", "except", "match", "case", "with"})
_STRUCTURAL_KEYWORDS = frozenset(
    {
        "pass",
        "None",
        "def",
        "class",
        "import",
        "from",
        "as",
        "global",
        "nonlocal",
        "lambda",
        "async",
        "await",
    }
)


@dataclass(frozen=True)
class PatchMetrics:
    """Minimum Description Length metrics for a code or specification snippet."""

    functional_tokens: int
    structural_tokens: int
    branch_count: int
    mdl_bits: float
    functional_density: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "functional_tokens": self.functional_tokens,
            "structural_tokens": self.structural_tokens,
            "branch_count": self.branch_count,
            "mdl_bits": round(self.mdl_bits, 4),
            "functional_density": round(self.functional_density, 6),
            "backend": self.backend,
        }


@dataclass(frozen=True)
class ViaNegativaReport:
    """Before/after patch comparison enforcing via-negativa parsimony."""

    before: PatchMetrics
    after: PatchMetrics
    density_delta: float
    bloat_delta: float
    branch_delta: int
    verdict: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "density_delta": round(self.density_delta, 6),
            "bloat_delta": round(self.bloat_delta, 4),
            "branch_delta": self.branch_delta,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


def measure_patch(source: str, use_rust: bool = True) -> PatchMetrics:
    """Measure functional tokens, structural tokens, branch count, and MDL density."""
    functional = 0
    structural = 0
    branches = 0

    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            structural += 1
            continue
        tokens = _WORD_RE.findall(stripped)
        for tok in tokens:
            if tok in _BRANCH_KEYWORDS:
                branches += 1
                structural += 1
            elif tok in _STRUCTURAL_KEYWORDS:
                structural += 1
            else:
                functional += 1

    total = max(1, functional + structural + branches)
    mdl_bits = total * math.log2(total + 1) + (branches * 2.5)
    density, backend = mdl_density(functional, structural, branches, use_rust=use_rust)

    return PatchMetrics(
        functional_tokens=functional,
        structural_tokens=structural,
        branch_count=branches,
        mdl_bits=mdl_bits,
        functional_density=density,
        backend=backend,
    )


def evaluate_via_negativa(
    before_source: str,
    after_source: str,
    min_density: float = 0.45,
    max_branch_increase: int = 3,
    use_rust: bool = True,
) -> ViaNegativaReport:
    """Score a patch before/after and emit ACCEPT, PRUNE, or REJECT."""
    before = measure_patch(before_source, use_rust=use_rust)
    after = measure_patch(after_source, use_rust=use_rust)

    density_delta = after.functional_density - before.functional_density
    bloat_delta = after.mdl_bits - before.mdl_bits
    branch_delta = after.branch_count - before.branch_count

    reasons: list[str] = []
    if after.functional_density < min_density:
        reasons.append(
            f"Functional density {after.functional_density:.3f} below floor {min_density:.3f}."
        )
    if branch_delta > max_branch_increase:
        reasons.append(
            f"Branch count increased by +{branch_delta} (limit +{max_branch_increase})."
        )
    if bloat_delta > 0.0 and density_delta < -0.10:
        reasons.append(
            f"MDL bit-cost grew (+{bloat_delta:.1f}) while functional density dropped ({density_delta:+.3f})."
        )

    if len(reasons) >= 2 or (after.functional_density < min_density * 0.75):
        verdict = "REJECT"
    elif reasons:
        verdict = "PRUNE"
    else:
        verdict = "ACCEPT"

    return ViaNegativaReport(
        before=before,
        after=after,
        density_delta=density_delta,
        bloat_delta=bloat_delta,
        branch_delta=branch_delta,
        verdict=verdict,
        reasons=tuple(reasons),
    )
