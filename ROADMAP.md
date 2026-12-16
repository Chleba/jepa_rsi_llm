# Roadmap: Scaling `jepa_rsi` Across Benchmarks, Specialized Fields & Deployment

Prioritized engineering roadmap starting from our confirmed v2 baseline (**`53.61% → 65.87% pass@1`**, **`67.31% → 77.88% pass@4`**, **`72.12%` zero-exec `bo4_ver`**, `p = 0.0031` across 104 unseen tasks).

---

## Tier 0 — Ship Standalone Weights & Speed Up Rollouts *(Scripts Ready, Non-Destructive)*

1. **[DONE — Ready for optional run] Lossless Safetensors LoRA Merger (`jepa_rsi/merge_safetensors.py`):**
   - Non-destructive merger (`W_base + scaling * B @ A` in FP32) rewriting only the 3 BF16 QSA shards (`9.20 GiB`) and hardlinking the 14 untouched shards (`33.05 GiB`). Verified via real `--dry-run` (40/40 targets) and synthetic unit test.
2. **[DONE — Ready for optional run] Surgical Basalt `.basalt` Merger (`jepa_rsi/merge_to_basalt.py`):**
   - Verified `only_copy=True` in `Qwen4-35B-A3B-NVFP4.basalt` and **40/40 bit-exact parity** with Basalt's rowwise INT8 `dense_i8` format. Splices only the 40 patched QSA tensors into a separate `.basalt` file while stream-copying all untouched sections (`experts`, `gguf`, `mtp`, `vision`, `dflash2`).
3. **[DONE] GitHub Repo Published** (`master`). HF upload staged under `hf_export/`.

---

## Tier 1 — Lift Hard Algorithms & Olympiad Math (Fix LCB `−5.6%` & AIME `0%`)

1. **Verified Teacher Distillation (`--extra-distill-jsonl`):**
   - Generate concise, sandbox-verified solutions + structured `<think>` traces for **LiveCodeBench v6 (train split, 102 tasks)**, **CodeContests / BigCodeBench-Hard**, **MATH-500 (Levels 4–5)**, and **AIME 2024/2025** (either via a stronger teacher or Qwen4 `reasoning_effort=xhigh` pass@16 rejection sampling + trace compression).
   - Add symbolic `sympy` algebraic equivalence verifier to `jepa_rsi/verifier.py`.
2. **Dual Reasoning-Effort Curriculum:**
   - Train jointly on `reasoning_effort="low"` (≤640 tokens, fast crisp coding) and `reasoning_effort="high"` (≤2,048 tokens, deep contest algorithms & math) so the model excels at both short and deep reasoning without truncating.
3. **Tune Dual Latent Reranker Blend:**
   - On 104 tasks, `bo4_ver` (`72.12%`, `AUROC 0.857`) beat the fixed 65/35 `bo4_dual` blend (`70.19%`, `tangent AUROC 0.770`). Fit a calibrated 2-weight logistic combiner (`w_ver * logit_ver + w_tan * z_margin`) on a small held-out calibration split for best-of-both reranking.

---

## Tier 2 — Specialized-Field RSI (Deterministic Verifiers Only)

Apply the exact proven **KL-Anchored Verified SFT (`kl >= 0.05`) + Detached Contrastive Tangent JEPA + Gradient-Accumulated GRPO** recipe to high-value specialized fields, always mixing **25% general coding anchor tasks** to prevent forgetting:

- **Rust Systems & CUDA/FFI:** Verifier = `cargo check` + `cargo test` + `clippy -D warnings` (+ `nvcc`/`ptxas` for CUDA). Seed from `Strandset-Rust-v1` (already cached in `~/Documents/inkling-ngram/`) + Exercism/real Rust crates.
- **TypeScript / Full-Stack Web:** Verifier = `tsc --noEmit` + `vitest`/`jest` unit tests. Seed from MultiPL-E TS + BigCodeBench-TS.
- **SQL & Data Engineering:** Verifier = live DuckDB/SQLite/Postgres execution comparing exact query result sets. Seed from BIRD-SQL + Spider 2.0.
- **Linux / Bash / DevOps Agent:** Verifier = ephemeral Docker container exit codes + filesystem/service assertions (Terminal-Bench).
- **Multi-File Real Software Engineering:** Verifier = Dockerized `pytest` + git-patch verification (SWE-bench Lite / Verified).
- **Czech Technical & Coding:** Mix Czech technical QA + Czech-documented code (from `~/Documents/inkling-ngram/sft_data/`) with unit tests + NLL anchor.

---

## Tier 3 — Engine Speed, Generalization Research & v4 (`INTACT-JEPA`) Scaling

1. **[DONE] Installed `flash-linear-attention` (`0.6.1`) + native `sm_120` `causal_conv1d` (`1.7.0`):** Full 30/30 GDN dispatch verified (`S=512` prefill `548 ms`, full LoRA+JEPA train step `3.20 s`).
2. **Anti-Benchmaxing & Generalization Suite (`docs/JEPA_GENERALIZATION_RESEARCH.md`):**
   - Strictly held-out non-coding general evals (`data/tasks_val_general.jsonl`: **GPQA-Diamond** `n=40`, **MMLU-Pro** `n=70`, **BBH Logic** `n=60`).
   - 2×2 cross-domain `Code ↔ Math` JEPA transfer, layer-depth, early-prefix (`25%..100%`), and subspace alignment probe (`jepa_rsi/probe_jepa_generalization.py`).
3. **v4 — `zju3dv/INTACT-JEPA`-Inspired Temporal Reasoning-Step & Self-Repair JEPA (`arXiv:2607.26056`):**
   - Upgrade `sigreg_loss` to INTACT's exact Epps-Pulley characteristic-function `SIGReg` (+ evaluate `zju3dv/SADL`).
   - Shift JEPA from layer-depth (`z_b → z_{b+1}`) to **reasoning-step & error-correction transitions** (`m_local = z_{t+1} - z_t`, `m_goal = sg(z_solved) - z_t`) with INTACT's isomorphic 4-slot grammar `[z_t, m_t, z_t * m_t, A(a_{t-1})]` and Conditional Action Quotient for cross-domain invariance.
   - Expose **Guarded-A** early-prefix pruning / zero-execution Best-of-4 inference wrapper.
4. **Wider LoRA Target Ablation (`v4-Wide`):** Once multi-domain data scales (Python + Math + Rust + SQL), ablate rank-8 LoRA on the 30 GDN `in_proj`/`out_proj` + 40 shared experts (`~55–95 MB` total bundle, `0%` runtime overhead when merged) strictly against both coding/math AND general intelligence val suites.
5. **Extend to `Inkling-2-Mini` (`runbooks/inkling_2_mini_latent_jepa_verifiable_rsi_runbook.md`):** Port `ContrastiveBlockTangentPredictor` (`sg(z)`) + KL-SFT + stabilized GRPO to the looped Inkling-2-Mini architecture (`layers 6..17` across loop iterations 1→2→3).
