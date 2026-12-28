# Competitive Research: monosteer

**Document Type:** Activation Steering, RepE & Agent Drift Control Analysis  
**Target System:** `monosteer` — zero-dependency Python (`>=3.10`) + `#![forbid(unsafe_code)]` Rust suite providing sparse-feature concept steering (`CAP-320`), polarity-inversion sycophancy suppression (`CAP-321`), MDL via-negativa diff gating (`CAP-322`), and Gram-Schmidt multi-agent orthogonalization (`CAP-323`).

---

## 1. Executive Summary

Mechanistic interpretability and inference-time alignment libraries—**TransformerLens**, **`steering-vectors`**, and **Representation Engineering (RepE)** toolkits—control LLM behavior by injecting steering vectors directly into PyTorch residual-stream activations during forward passes. They excel for open-weight research models when GPU access and internal layer hooks are available.

However, production agent pipelines frequently consume **closed-weight APIs** or run **offline CI gates** where PyTorch hooks cannot attach. `monosteer` fills that complementary surface layer: delivering deterministic, auditable concept projection, sycophancy polarity-inversion checks, MDL via-negativa diff gating, and Gram-Schmidt echo suppression with zero runtime dependencies and zero external Rust crates.

---

## 2. Key Research Findings

1. **Representation Engineering (RepE, Zou et al. 2023) demonstrates that high-level concepts map to linear directions in representation space.** Concepts such as honesty, sycophancy, and refusal can be measured and steered via PCA or contrastive activation differences rather than full weight fine-tuning.
   - Source: https://arxiv.org/abs/2310.01405
2. **Contrastive Activation Addition (ActAdd) enables inference-time behavior control without weight updates.** Adding a scaled steering vector to intermediate transformer layers shifts generation style or sentiment dynamically, proving the power of low-dimensional concept clamping.
   - Source: https://arxiv.org/abs/2308.10248
3. **TransformerLens is the standard PyTorch research library for residual-stream hook inspection.** Maintained for mechanistic interpretability, it provides clean caching and activation-patching primitives but requires PyTorch, open weights, and GPU/accelerator memory.
   - Source: https://github.com/TransformerLensOrg/TransformerLens
4. **`steering-vectors` streamlines contrastive vector extraction on Hugging Face causal LMs.** It reduces boilerplate for LLaMA/Mistral/Gemma activation steering, though it remains tied to open-weight PyTorch inference.
   - Source: https://github.com/steering-vectors/steering-vectors
5. **Sycophancy in RLHF-tuned LLMs leads models to flip verdicts under opposite user framing.** Testing paired `P` vs `not-P` framings deterministically exposes polarity-inversion failures that single-prompt evaluations miss—directly motivating `Sycophancy-Brake` (`sycophancy.py`).
   - Source: https://arxiv.org/abs/2310.13548
6. **Sparse feature steering workbenches and inference-time steering surveys highlight rapid growth in post-hoc control.** Open catalogs such as `Awesome-Activation-Steering` track dynamic steering methods complementing deterministic surface gates like `monosteer`.
   - Source: https://github.com/jeewoo1025/Awesome-Activation-Steering

---

## 3. Competitor Profiles

### 3.1 TransformerLens (`TransformerLensOrg/TransformerLens`)

- **Architecture:** PyTorch mechanistic interpretability framework exposing residual-stream hooks and activation caches.
- **Strengths:** Gold standard for activation patching, SAE research, and internal circuit analysis on open-weight transformers.
- **Gaps vs `monosteer`:** Requires PyTorch, open model weights, and GPU resources; no MDL diff gate or multi-agent output orthogonalizer.
- **Source:** https://github.com/TransformerLensOrg/TransformerLens

### 3.2 `steering-vectors` (`steering-vectors/steering-vectors`)

- **Architecture:** Lightweight Python wrapper around Hugging Face `transformers` for training and injecting contrastive steering vectors.
- **Strengths:** Clean API for applying steering vectors across GPT, LLaMA, Mistral, and Gemma models.
- **Gaps vs `monosteer`:** Cannot inspect closed-weight API outputs or run as a zero-dependency Safe Rust CLI/MCP gate.
- **Source:** https://github.com/steering-vectors/steering-vectors

### 3.3 RepE / ActAdd Research Toolkits

- **Architecture:** Contrastive pair extraction + PCA/mean-difference residual-stream addition during PyTorch generation.
- **Strengths:** Direct white-box control over internal model representations (honesty, refusal, harmlessness).
- **Gaps vs `monosteer`:** Requires white-box model access; does not gate code diffs (`via_negativa.py`) or orthogonalize multi-agent prose (`orthogonal.py`).
- **Source:** https://arxiv.org/abs/2310.01405

### 3.4 LLM-as-a-Judge Sidecars

- **Architecture:** Secondary API model call grading outputs for drift, sycophancy, or redundancy.
- **Strengths:** Flexible semantic judgment across arbitrary natural language.
- **Gaps vs `monosteer`:** Stochastic, adds latency and API cost, requires network credentials, and cannot run deterministically offline.
- **Source:** https://arxiv.org/abs/2310.13548

---

## 4. Multi-Dimensional Comparison Matrix

| Dimension | `monosteer` | `TransformerLens` | `steering-vectors` | `RepE` Toolkits | LLM-as-a-Judge |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Deterministic & offline** | Yes | Yes (PyTorch) | Yes (PyTorch) | Yes (PyTorch) | No (API/stoch.) |
| **Works on closed-weight APIs** | Yes | No | No | No | Yes |
| **Sycophancy `P` vs `not-P` brake** | Built-in | Research hooks | Manual pairs | PCA vectors | Prompted |
| **MDL via-negativa diff gate** | Built-in | No | No | No | No |
| **Gram-Schmidt echo orthogonalizer** | Built-in | No | No | No | No |
| **White-box residual-stream hooks** | No | Built-in | Built-in | Built-in | No |
| **Stdio MCP server** | Built-in | No | No | No | Separate |
| **Safe Rust zero-crate worker** | Yes | No | No | No | No |
| **Runtime dependency footprint** | `0` (stdlib) | PyTorch/GPU | HF/PyTorch | PyTorch/GPU | API SDKs |

---

## 5. When Competitors Are Strictly Superior

- Choose **TransformerLens** when performing white-box mechanistic interpretability, activation patching, or Sparse Autoencoder (SAE) research on open-weight transformers.
- Choose **`steering-vectors`** when injecting contrastive steering vectors directly into Hugging Face causal LMs during inference.
- Choose **RepE / ActAdd** when modifying internal residual-stream representations of self-hosted open-weight models.
- Choose **LLM-as-a-Judge** when evaluating nuanced, open-ended semantic rubrics where API latency and stochasticity are acceptable.

---

## 6. Hybrid Alignment Stack

1. Use **TransformerLens** or **`steering-vectors`** for white-box research and inference-time steering on self-hosted models.
2. Run **`monosteer`** in CI/CD or over `monosteer-mcp` as a zero-dependency deterministic boundary gate covering concept drift (`project`), sycophancy (`sycophancy`), complexity bloat (`via-negativa`), and multi-agent echo (`orthogonal`).

---

## 7. Verification & Benchmark Posture

`monosteer` publishes no fabricated competitor benchmarks. Local checks verify determinism, zero external Python/Rust dependencies, and 1:1 parity between `monosteer-worker` and pure-Python fallback.

---

## 8. Verified Primary Sources

- https://arxiv.org/abs/2310.01405
- https://arxiv.org/abs/2308.10248
- https://arxiv.org/abs/2310.13548
- https://github.com/TransformerLensOrg/TransformerLens
- https://github.com/steering-vectors/steering-vectors
- https://github.com/jeewoo1025/Awesome-Activation-Steering

---

## 9. Primitive-to-Failure-Mode Mapping

| Primitive | Target Failure Mode | Mechanism |
| :--- | :--- | :--- |
| `Mono-Clamp` (`dictionary.py`) | Concept drift off empirical/security anchors | Sparse anchor vector projection |
| `Sycophancy-Brake` (`sycophancy.py`) | Dual affirmation of `P` and `not-P` | Polarity-inversion pair check |
| `Via-Negativa-Diff` (`via_negativa.py`) | Patch bloat and dead branches | MDL complexity delta gate |
| `Cliche-Orthogonalizer` (`orthogonal.py`) | Multi-agent echo chamber | Gram-Schmidt residual norm |

---

## 10. Maintenance & Re-Evaluation Triggers

- Re-evaluate this matrix when **TransformerLens**, **`steering-vectors`**, or **RepE** toolkits add zero-dependency CPU text/diff gates or Stdio MCP servers.
- Re-check local `monosteer-worker` parity fixtures whenever Python, Rust, or concept dictionary schemas evolve.
- Keep honest scope boundaries stating that white-box layer hooks belong in PyTorch-based interpretability libraries.
- Re-verify `examples/quickstart.py` and `monosteer doctor --json` on each release.
