# monosteer Architecture (`PROTO-V49-03`)

`monosteer` separates deterministic vector/lexical math from policy orchestration across two symmetric layers:

## 1. Pure Safe Rust Core (`rust/`)

- `#![forbid(unsafe_code)]`, zero external crates.
- `monosteer_core` (`rust/src/lib.rs`) implements:
  - `top_k_relu`: deterministic Top-K ReLU clamping and L2 normalization.
  - `cosine_similarity` / `cosine_drift`: bounded cosine drift (`1.0 - similarity`).
  - `gram_schmidt_orthogonalize`: Modified Gram-Schmidt orthogonalization returning residual vectors and novelty ratios.
  - `mdl_density`: Minimum Description Length functional-density ratio.
- `monosteer-worker` (`rust/src/main.rs`) exposes a persistent JSON-over-stdio worker loop (`ping`, `top_k_relu`, `cosine_drift`, `gram_schmidt`, `mdl_density`).

## 2. Zero-Dependency Python Layer (`src/monosteer/`)

- `rust_core/bridge.py` invokes `monosteer-worker` via `subprocess.Popen(..., shell=False)` when compiled and falls back 1:1 to pure-Python implementations otherwise.
- Four domain modules map directly to `BWI-320..323`:
  - `dictionary.py` (`BWI-320` Mono-Clamp)
  - `sycophancy.py` (`BWI-321` Sycophancy-Brake)
  - `via_negativa.py` (`BWI-322` Via-Negativa-Diff)
  - `orthogonal.py` (`BWI-323` Cliche-Orthogonalizer)
- `cli.py` and `mcp_server.py` expose both human/JSON CLI commands and a 6-tool Stdio JSON-RPC 2.0 MCP server.
