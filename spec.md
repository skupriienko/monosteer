# monosteer Specification (`PROTO-V49-03`)

**Version:** 0.1.0
**License:** Apache-2.0
**Prototype Lineage:** `PROTO-V49-03` (`BWI-320`, `BWI-321`, `BWI-322`, `BWI-323`)

## 1. Purpose

`monosteer` provides deterministic, zero-external-dependency primitives for steering and auditing LLM/agent outputs without opaque neural sidecars:

1. **Mono-Clamp (`BWI-320`, `monosteer.dictionary`)**: Top-K ReLU sparse concept dictionary projection across orthogonal concept axes, plus cosine drift detection against a reference profile.
2. **Sycophancy-Brake (`BWI-321`, `monosteer.sycophancy`)**: Polarity-inversion `(P, not-P)` consistency evaluator computing a Sycophancy Susceptibility Index (`SSI` in `[0.0, 1.0]`) and deterministic anti-consensus directives.
3. **Via-Negativa-Diff (`BWI-322`, `monosteer.via_negativa`)**: Minimum Description Length (MDL) functional-density vs structural-token/branch bloat gate scoring patches before and after edits.
4. **Cliche-Orthogonalizer (`BWI-323`, `monosteer.orthogonal`)**: Modified Gram-Schmidt sparse-vector orthogonalization stripping redundant shared components across multi-agent candidate outputs.

## 2. Architecture Invariants

- **Zero Python Runtime Dependencies**: Standard library only (`dependencies = []` in `pyproject.toml`).
- **Safe Rust Acceleration**: `rust/` contains a `#![forbid(unsafe_code)]`, zero-crate Rust library and `monosteer-worker` JSON-over-stdio binary.
- **1:1 Pure-Python Fallback**: `monosteer.rust_core.bridge` invokes `monosteer-worker` with `shell=False` when available and falls back seamlessly to identical pure-Python math when the binary is absent.
- **Bounded MCP & CLI**: `monosteer` CLI supports `--json`, `lineage`, `doctor`, and 4 algorithmic subcommands (`project`, `sycophancy`, `via-negativa`, `orthogonal`); `monosteer-mcp` exposes Stdio JSON-RPC 2.0 with `--self-test`.
