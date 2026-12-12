# Changelog

## [0.1.1] - 2026-12-12

### Changed
- Standardized CI matrix, packaging floors, 5-tier smoke tests, and release hygiene.

## 0.1.0 (2026-12-10)

- Initial standalone OSS release of `monosteer` (`PROTO-V49-03`).
- `monosteer.dictionary` (`BWI-320`): Top-K ReLU sparse concept dictionary projection across orthogonal concept axes and cosine drift detector.
- `monosteer.sycophancy` (`BWI-321`): Polarity-inversion `(P, not-P)` consistency evaluator computing Sycophancy Susceptibility Index (`SSI`) and corrective anti-consensus directives.
- `monosteer.via_negativa` (`BWI-322`): Minimum Description Length functional-density vs structural-token/branch bloat gate scoring patches before and after.
- `monosteer.orthogonal` (`BWI-323`): Gram-Schmidt sparse-vector orthogonalization stripping redundant shared components across multi-agent candidate outputs.
- Pure Safe Rust worker (`monosteer-worker`, `#![forbid(unsafe_code)]`, zero external crates) with JSON-over-stdio protocol and 1:1 Python fallback.
- Zero-dependency CLI (`monosteer`) and Stdio JSON-RPC 2.0 MCP server (`monosteer-mcp`).
