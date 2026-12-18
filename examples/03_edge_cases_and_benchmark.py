#!/usr/bin/env python3
"""Edge cases and fallback benchmark for monosteer."""
from __future__ import annotations

import time

from monosteer.rust_core.fallback import cosine_similarity, mdl_density


def main() -> None:
    sim = cosine_similarity([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
    assert abs(sim - 1.0) < 1e-6
    zero_sim = cosine_similarity([0.0, 0.0], [1.0, 1.0])
    assert zero_sim == 0.0

    t0 = time.perf_counter()
    for _ in range(200):
        mdl_density(12, 10, 2)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Cosine sim={sim:.4f}, 200 MDL density calls in {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()
