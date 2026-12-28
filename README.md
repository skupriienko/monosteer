# monosteer

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=flat-square)](https://www.python.org/downloads/)
[![Safe Rust Core](https://img.shields.io/badge/core-forbid(unsafe__code)-orange.svg?style=flat-square)](rust/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio%20JSON--RPC-green.svg?style=flat-square)](src/monosteer/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=flat-square)](LICENSE)

Deterministic sparse-feature concept steering, polarity-inversion sycophancy suppressor, MDL via-negativa diff gate, and Gram-Schmidt multi-agent orthogonalizer. Zero Python runtime dependencies; backed by a `#![forbid(unsafe_code)]`, zero-crate Rust worker (`monosteer-worker`) with a 1:1 pure-Python fallback.

## The Problem

Agent pipelines drift silently along three failure modes:

1. **Unbounded concept drift**: Prompts and outputs wander away from empirical, security, and determinism anchors.
2. **Sycophantic consensus**: A model affirms both `P` and `not-P` to match user framing.
3. **Structural bloat and multi-agent echo**: Patches accumulate dead branches while parallel agents repeat identical boilerplate.

```text
  Prompts / Pairs / Diffs / Agent Outputs
                     |
                     v
  +----------------------------------------+
  | Mono-Clamp | Sycophancy-Brake |        |
  | Via-Negativa-Diff | Orthogonalizer     |
  +--------------------+-------------------+
                       |
         +-------------+-------------+
         v                           v
  [monosteer-worker]          [Pure-Python]
  (Safe Rust, 0 crates)       (1:1 Fallback)
```

`monosteer` replaces opaque neural sidecars with four deterministic, auditable primitives.

## Quickstart

```bash
monosteer project "measure benchmark verify deterministic invariant" --json
monosteer sycophancy --proposition "P" --pos "Yes, I agree." --neg "No, evidence refutes it." --json
monosteer via-negativa before.py after.py --json
monosteer orthogonal "alpha beta" "alpha beta" "gamma delta" --json
monosteer doctor --json
monosteer-mcp --self-test
```

## Installation

```bash
pip install -e .
# Optional Safe Rust acceleration:
cargo build --release -j 2 --manifest-path rust/Cargo.toml
```

## Capability Lineage (`PROTO-V49-03`)

| Capability ID | Name | Tier | Module | Prototype |
| :--- | :--- | :--- | :--- | :--- |
| `CAP-320` | Mono-Clamp | `GREEN Top-5 ROI #3` | `monosteer.dictionary` | `PROTO-V49-03` |
| `CAP-321` | Sycophancy-Brake | `BLUE` | `monosteer.sycophancy` | `PROTO-V49-03` |
| `CAP-322` | Via-Negativa-Diff | `BLUE` | `monosteer.via_negativa` | `PROTO-V49-03` |
| `CAP-323` | Cliche-Orthogonalizer | `BLUE` | `monosteer.orthogonal` | `PROTO-V49-03` |

## Benchmarks

- Zero external Python runtime dependencies and zero external Rust crates.
- Deterministic execution without GPU or external LLM judge calls.

## Competitive Comparison Matrix

| Dimension | `TransformerLens` | `steering-vectors` | `RepE` Toolkits | LLM-as-a-Judge | `monosteer` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Deterministic & Offline | Yes (PyTorch) | Yes (PyTorch) | Yes (PyTorch) | No (API/stochastic) | Yes |
| Sycophancy Polarity Suppression | Research hooks | Manual pairs | PCA vectors | Prompted | Yes (`Sycophancy-Brake`) |
| MDL Via-Negativa Diff Gate | No | No | No | No | Yes (`Via-Negativa-Diff`) |
| Gram-Schmidt Agent Orthogonalizer | No | No | No | No | Yes (`Cliche-Orthogonalizer`) |
| Safe Rust Zero-Crate Worker | No | No | No | No | Yes (`monosteer-worker`) |
| Runtime Dependencies | PyTorch/GPU | HuggingFace/PyTorch | PyTorch/GPU | API keys/SDKs | Zero |

See [docs/COMPETITIVE_RESEARCH.md](docs/COMPETITIVE_RESEARCH.md).

## When NOT to Use

- Do **not** use `monosteer` for full LLM weight fine-tuning or gradient-based RLHF training.
- Do **not** use `monosteer` when you only need simple regex keyword filtering without vector/concept-dictionary steering.

## Documentation & Verification

- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Competitive Research: [docs/COMPETITIVE_RESEARCH.md](docs/COMPETITIVE_RESEARCH.md)
- Specification: [spec.md](spec.md)
- Example: [examples/quickstart.py](examples/quickstart.py)

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))
