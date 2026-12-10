"""Subprocess JSON-over-stdio bridge (shell=False) to monosteer-worker with pure-Python fallback."""

from __future__ import annotations

import atexit
import json
import math
import subprocess  # nosec B404
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_BIN_NAME = "monosteer-worker"
_LOCK = threading.Lock()
_PROC: subprocess.Popen[str] | None = None


def find_worker_binary() -> Path | None:
    """Locate the compiled monosteer-worker binary if present."""
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        candidate = repo_root / "rust" / "target" / profile / _BIN_NAME
        if candidate.is_file():
            return candidate
    return None


def _stop_worker() -> None:
    global _PROC
    if _PROC is not None and _PROC.poll() is None:
        _PROC.terminate()
        try:
            _PROC.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _PROC.kill()
    _PROC = None


atexit.register(_stop_worker)


def _call_worker(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Send one JSON line to monosteer-worker (shell=False) and parse JSON reply."""
    binary = find_worker_binary()
    if binary is None:
        return None

    line = json.dumps(payload, separators=(",", ":"))
    global _PROC
    with _LOCK:
        if _PROC is None or _PROC.poll() is not None:
            _PROC = subprocess.Popen(  # nosec B603
                [str(binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                shell=False,
            )
        if _PROC.stdin is None or _PROC.stdout is None:
            return None
        try:
            _PROC.stdin.write(line + "\n")
            _PROC.stdin.flush()
            reply = _PROC.stdout.readline().strip()
        except OSError:
            _stop_worker()
            return None

    if not reply:
        return None
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and parsed.get("ok") is True:
        return parsed
    return None


def worker_status() -> dict[str, Any]:
    """Return Rust worker availability and ping response."""
    binary = find_worker_binary()
    ping = _call_worker({"op": "ping"}) if binary is not None else None
    return {
        "binary_found": binary is not None,
        "binary_name": _BIN_NAME,
        "rust_active": ping is not None,
        "worker_info": ping,
    }


def _l2_norm(vals: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vals))


def top_k_relu_py(scores: Sequence[float], k: int) -> list[float]:
    """Pure-Python 1:1 implementation of Top-K ReLU clamping and L2 normalization."""
    if not scores or k <= 0:
        return [0.0] * len(scores)
    positives = [
        (idx, float(val))
        for idx, val in enumerate(scores)
        if math.isfinite(val) and val > 0.0
    ]
    positives.sort(key=lambda item: (-item[1], item[0]))
    out = [0.0] * len(scores)
    for idx, val in positives[:k]:
        out[idx] = val
    norm = _l2_norm(out)
    if norm > 0.0:
        out = [x / norm for x in out]
    return out


def top_k_relu(scores: Sequence[float], k: int, use_rust: bool = True) -> tuple[list[float], str]:
    """Apply Top-K ReLU clamping via Rust worker or Python fallback."""
    if use_rust:
        res = _call_worker({"op": "top_k_relu", "scores": list(scores), "k": int(k)})
        if res is not None and isinstance(res.get("clamped"), list):
            return [float(x) for x in res["clamped"]], "rust"
    return top_k_relu_py(scores, k), "python"


def cosine_similarity_py(a: Sequence[float], b: Sequence[float]) -> float:
    """Pure-Python 1:1 cosine similarity."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    denom = na * nb
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def cosine_drift_py(a: Sequence[float], b: Sequence[float]) -> float:
    """Pure-Python 1:1 cosine drift (1.0 - similarity)."""
    return max(0.0, min(2.0, 1.0 - cosine_similarity_py(a, b)))


def cosine_similarity(a: Sequence[float], b: Sequence[float], use_rust: bool = True) -> float:
    """Compute cosine similarity via Rust worker or Python fallback."""
    if use_rust:
        res = _call_worker({"op": "cosine_drift", "a": list(a), "b": list(b)})
        if res is not None and "similarity" in res:
            return float(res["similarity"])
    return cosine_similarity_py(a, b)


def cosine_drift(a: Sequence[float], b: Sequence[float], use_rust: bool = True) -> tuple[float, float, str]:
    """Return `(similarity, drift, backend)` via Rust worker or Python fallback."""
    if use_rust:
        res = _call_worker({"op": "cosine_drift", "a": list(a), "b": list(b)})
        if res is not None and "similarity" in res and "drift" in res:
            return float(res["similarity"]), float(res["drift"]), "rust"
    sim = cosine_similarity_py(a, b)
    drift = max(0.0, min(2.0, 1.0 - sim))
    return sim, drift, "python"


def gram_schmidt_py(vectors: Sequence[Sequence[float]]) -> list[tuple[list[float], float]]:
    """Pure-Python 1:1 Modified Gram-Schmidt orthogonalization."""
    dim = max((len(v) for v in vectors), default=0)
    basis: list[list[float]] = []
    results: list[tuple[list[float], float]] = []

    for raw in vectors:
        v = [0.0] * dim
        for i, val in enumerate(raw):
            v[i] = float(val) if math.isfinite(val) else 0.0
        orig_norm = _l2_norm(v)
        if orig_norm <= 1e-12:
            results.append(([0.0] * dim, 0.0))
            continue

        orth = list(v)
        for u in basis:
            proj = sum(o * ui for o, ui in zip(orth, u))
            orth = [o - proj * ui for o, ui in zip(orth, u)]

        orth_norm = _l2_norm(orth)
        novelty = max(0.0, min(1.0, orth_norm / orig_norm))
        if orth_norm > 1e-9:
            basis.append([x / orth_norm for x in orth])
        results.append((orth, novelty))

    return results


def gram_schmidt_orthogonalize(
    vectors: Sequence[Sequence[float]],
    use_rust: bool = True,
) -> tuple[list[tuple[list[float], float]], str]:
    """Run Modified Gram-Schmidt via Rust worker or Python fallback."""
    if use_rust:
        payload_vecs = [[float(x) for x in v] for v in vectors]
        res = _call_worker({"op": "gram_schmidt", "vectors": payload_vecs})
        if (
            res is not None
            and isinstance(res.get("orthogonal"), list)
            and isinstance(res.get("novelties"), list)
            and len(res["orthogonal"]) == len(vectors)
        ):
            paired = [
                ([float(x) for x in vec], float(nov))
                for vec, nov in zip(res["orthogonal"], res["novelties"])
            ]
            return paired, "rust"
    return gram_schmidt_py(vectors), "python"


def mdl_density_py(functional: int, structural: int, branches: int) -> float:
    """Pure-Python 1:1 MDL functional density."""
    denom = functional + structural + (2 * branches)
    if denom <= 0:
        return 0.0
    return functional / denom


def mdl_density(functional: int, structural: int, branches: int, use_rust: bool = True) -> tuple[float, str]:
    """Compute MDL functional density via Rust worker or Python fallback."""
    if use_rust:
        res = _call_worker(
            {
                "op": "mdl_density",
                "functional": int(functional),
                "structural": int(structural),
                "branches": int(branches),
            }
        )
        if res is not None and "density" in res:
            return float(res["density"]), "rust"
    return mdl_density_py(functional, structural, branches), "python"
