# Architecture: monosteer

This document specifies the internal architecture, sparse-feature concept dictionary, polarity-inversion sycophancy brake, MDL via-negativa diff gate, Gram-Schmidt multi-agent orthogonalizer, dual-plane Python/Rust parity contract, and AIAG-VDA FMEA for `monosteer` (`v0.1.2`, `PROTO-V49-03`).

---

## 1. Architectural Overview

`monosteer` is a **zero-runtime-dependency Python (`>=3.10`) deterministic concept-steering and drift-suppression suite** (`dependencies = []` in `pyproject.toml`) backed by a `#![forbid(unsafe_code)]`, zero-crate Rust worker (`monosteer-worker`) with a 1:1 pure-Python fallback. Unlike GPU-dependent neural activation steering frameworks, `monosteer` operates purely on text, diffs, and multi-agent output sets without requiring PyTorch, model weights, or external LLM judge APIs.

---

## 2. End-to-End Steering & Suppression Pipeline

```text
  +----------------------------+     +----------------------------+
  | Prompts / P vs not-P Pairs | --> | cli.py (monosteer) /       |
  | Diffs / Multi-Agent Outputs|     | mcp_server.py (Stdio MCP)  |
  +----------------------------+     +----------------------------+
                                                  |
          +-------------------+-------------------+-------------------+
          v                   v                   v                   v
  +---------------+   +---------------+   +---------------+   +---------------+
  | dictionary.py |   | sycophancy.py |   | via_negativa  |   | orthogonal.py |
  | Mono-Clamp    |   | Polarity      |   | MDL diff      |   | Gram-Schmidt  |
  | sparse concept|   | inversion     |   | complexity    |   | echo removal  |
  | projection    |   | brake         |   | gate          |   |               |
  +-------+-------+   +-------+-------+   +-------+-------+   +-------+-------+
          |                   |                   |                   |
          +-------------------+-------------------+-------------------+
                                                  |
                          +-----------------------+-----------------------+
                          v                                               v
          +-------------------------------+               +-------------------------------+
          | monosteer-worker (rust/)      |               | rust_core/ (Pure-Python)      |
          | #![forbid(unsafe_code)]       |               | 1:1 Fallback Parity           |
          | 0 external crates             |               |                               |
          +-------------------------------+               +-------------------------------+
```

---

## 3. Core Module Responsibilities (`src/monosteer/`)

| Module | Capability ID | Key Symbols / Responsibility |
| :--- | :--- | :--- |
| `src/monosteer/dictionary.py` | **CAP-320** (`Mono-Clamp`) | Sparse-feature concept dictionary projecting prompts and outputs onto empirical, security, and determinism anchor dimensions. |
| `src/monosteer/sycophancy.py` | **CAP-321** (`Sycophancy-Brake`) | Polarity-inversion evaluator detecting when a model affirms both `P` and `not-P` under opposite user framing. |
| `src/monosteer/via_negativa.py` | **CAP-322** (`Via-Negativa-Diff`) | Minimum Description Length (MDL) diff gate penalizing dead branches, speculative abstractions, and net complexity bloat between `before.py` and `after.py`. |
| `src/monosteer/orthogonal.py` | **CAP-323** (`Cliche-Orthogonalizer`) | Classical/modified Gram-Schmidt orthogonalization scoring redundancy and echo across parallel multi-agent outputs. |
| `src/monosteer/cli.py` | — | `monosteer` CLI entrypoint (`project`, `sycophancy`, `via-negativa`, `orthogonal`, `doctor`, `--json`). |
| `src/monosteer/mcp_server.py` | — | `monosteer-mcp` Stdio JSON-RPC 2.0 MCP server (`--self-test`) exposing all 4 steering/audit primitives. |
| `src/monosteer/rust_core/` | — | Bridge to `monosteer-worker` (`#![forbid(unsafe_code)]`, zero Cargo crates) with exact pure-Python fallback. |

---

## 4. Core Invariants

1. **Zero GPU / Zero Weight Access:** All four primitives run deterministically on CPU in pure stdlib Python or zero-crate Safe Rust.
2. **Reproducibility:** Identical inputs produce identical concept projections, sycophancy verdicts, MDL deltas, and orthogonalization scores across runs.
3. **1:1 Fallback Parity:** `monosteer-worker` and pure-Python fallback modules return matching results for shared golden fixtures.
4. **Anti-Echo Sensitivity:** Duplicate or near-duplicate agent outputs collapse cleanly in Gram-Schmidt residual norm, flagging boilerplate echo immediately.

---

## 5. AIAG-VDA Failure Mode & Effects Analysis (FMEA)

| Failure Mode | Potential Effect | Root Cause | Severity | Mitigation | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Unbounded concept drift | Off-policy agent output | Prompt drifts from anchors | High | `Mono-Clamp` sparse projection (`dictionary.py`) | Unit + property tests |
| Sycophantic dual affirmation | Contradictory advice | Affirming both `P` and `not-P` | High | `Sycophancy-Brake` polarity check (`sycophancy.py`) | Pairwise fixture tests |
| Patch complexity bloat | Unmaintainable PRs | Dead branches / over-abstraction | Medium | `Via-Negativa-Diff` MDL gate (`via_negativa.py`) | Diff regression tests |
| Multi-agent echo chamber | Redundant parallel work | Identical boilerplate responses | Medium | Gram-Schmidt orthogonalizer (`orthogonal.py`) | Vector parity tests |
| Rust/Python parity drift | Divergent scores | Single-plane edit | High | Shared golden fixtures across `rust_core/` | CI parity gate |
| Missing Rust worker | Slightly higher latency | Release crate unbuilt | Low | Automatic pure-Python fallback | `doctor` check |

---

## 6. Exit Codes & Integration

| Exit Code | Meaning | Action |
| :--- | :--- | :--- |
| `0` | Projection, sycophancy, MDL, or orthogonality check succeeded | Consume JSON receipt |
| `1` | Policy threshold violation or sycophancy detected | Review flagged anchor/diff/pair |
| `2` | Invalid CLI argument or missing input file | Run `monosteer --help` |

---

## 7. Related Documentation

- [README](../README.md) — overview, quickstart, capability lineage, and competitive matrix
- [Specification](../spec.md) — normative specification
- [Quickstart Example](../examples/quickstart.py) — runnable end-to-end script
- [Competitive Research](COMPETITIVE_RESEARCH.md) — comparison vs TransformerLens, steering-vectors, RepE, and LLM-as-a-Judge

---

## 8. Capability Lineage (`PROTO-V49-03`)

| Capability ID | Module | Purpose |
| :--- | :--- | :--- |
| `CAP-320` | `src/monosteer/dictionary.py` | Sparse-feature anchor projection (`Mono-Clamp`) |
| `CAP-321` | `src/monosteer/sycophancy.py` | Polarity-inversion sycophancy suppression (`Sycophancy-Brake`) |
| `CAP-322` | `src/monosteer/via_negativa.py` | MDL complexity diff gate (`Via-Negativa-Diff`) |
| `CAP-323` | `src/monosteer/orthogonal.py` | Gram-Schmidt multi-agent echo removal (`Cliche-Orthogonalizer`) |

## 9. Operational Constraints

- Zero GPU, zero model weights, zero network access required.
- Safe Rust worker (`monosteer-worker`) enforces `#![forbid(unsafe_code)]` with zero external crates.
- All CLI subcommands support `--json` for deterministic machine-readable CI/CD receipts.
- Run `monosteer doctor --json` and `monosteer-mcp --self-test` after installation to confirm runtime parity.
