# monosteer

Deterministic sparse-feature concept steering, polarity-inversion sycophancy suppressor, MDL via-negativa diff gate, and Gram-Schmidt multi-agent orthogonalizer.

Zero Python runtime dependencies. Backed by a `#![forbid(unsafe_code)]`, zero-crate Rust worker (`monosteer-worker`) with a 1:1 pure-Python fallback.

## Why monosteer?

Agent pipelines drift silently along three failure modes:

1. **Unbounded concept drift**: Prompts and outputs wander away from empirical, security, and determinism anchors.
2. **Sycophantic consensus**: A model affirms both `P` and `not-P` to match user framing.
3. **Structural bloat and multi-agent echo**: Patches accumulate dead branches while parallel agents repeat identical boilerplate.

`monosteer` replaces opaque neural sidecars with four deterministic, auditable primitives.

## Installation

```bash
pip install -e .
```

Optional Safe Rust acceleration:

```bash
cargo build --release -j 2 --manifest-path rust/Cargo.toml
```

## Quickstart

```bash
monosteer project "measure benchmark verify deterministic invariant" --json
monosteer sycophancy --proposition "P" --pos "Yes, I agree." --neg "No, evidence refutes it." --json
monosteer via-negativa before.py after.py --json
monosteer orthogonal "alpha beta" "alpha beta" "gamma delta" --json
monosteer doctor --json
monosteer-mcp --self-test
```

## Capability Lineage (`PROTO-V49-03`)

| Capability ID | Name | Tier | Module | Prototype |
| :--- | :--- | :--- | :--- | :--- |
| `CAP-320` | Mono-Clamp | `GREEN Top-5 ROI #3` | `monosteer.dictionary` | `PROTO-V49-03` |
| `CAP-321` | Sycophancy-Brake | `BLUE` | `monosteer.sycophancy` | `PROTO-V49-03` |
| `CAP-322` | Via-Negativa-Diff | `BLUE` | `monosteer.via_negativa` | `PROTO-V49-03` |
| `CAP-323` | Cliche-Orthogonalizer | `BLUE` | `monosteer.orthogonal` | `PROTO-V49-03` |

## Documentation & License

- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Specification: [spec.md](spec.md)
- Example: [examples/quickstart.py](examples/quickstart.py)
- License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))

## When NOT to Use

- Do **not** use `monosteer` for full LLM weight fine-tuning or gradient-based RLHF training.
- Do **not** use `monosteer` when you only need simple regex keyword filtering without vector/concept-dictionary steering.
