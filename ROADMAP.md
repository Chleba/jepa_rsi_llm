# Roadmap: Scaling `jepa_rsi` Across Benchmarks, Specialized Fields & Deployment

Prioritized engineering roadmap starting from our confirmed v2 baseline (**`53.61% → 65.87% pass@1`**, **`67.31% → 77.88% pass@4`**, **`72.12%` zero-exec `bo4_ver`**, `p = 0.0031` across 104 unseen tasks).

---

## Tier 0 — Ship Standalone Weights & Speed Up Rollouts (Next Up)

1. **Lossless Safetensors LoRA Merger (`jepa_rsi/merge_safetensors.py`):**
   - Merge `checkpoints/v2_stage1/cycle_004/lora/` (`W_base + 2.0 * B @ A`) into the 40 BF16 QSA tensors across shards `model-w4a16-00004/00005/00006.safetensors` (hardlinking the 14 untouched shards into a clean standalone checkpoint, never modifying original base weights).
   - Verify exact logit parity (`max_abs_diff < 1e-3`) between merged standalone model vs. base + PEFT adapter.
2. **Surgical Basalt `.basalt` Merger (`jepa_rsi/merge_to_basalt.py`):**
   - Re-quantize only those 40 merged BF16 QSA matrices into `dense` (Q6_K/Q8_0) + `dense_i8` (rowwise INT8) of `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt`, stream-copying all untouched sections (`experts`, `gguf`/PLE, `mtp`, `vision`, `dflash2`) via `/home/chleba/Documents/basalt-git/tools/model_file.py`.
   - Validate via `verify_pack.py` and serve via `basalt-qwen4-35b.sh` at **100+ tok/s** Blackwell NVFP4 + speculative decode!
   - **Compounding payoff:** Wire Basalt's OpenAI HTTP API as the **5–8× faster rollout engine** for v3 RSI cycles (periodic merge every cycle → 50+ tasks/cycle overnight!).
3. **Publish GitHub Repo & 23 MB Hugging Face Release:**
   - Push `/home/chleba/Documents/jepa_rsi` to GitHub.
   - Upload staged bundle: `bash hf/prepare_hf_release.sh --upload <user>/qwen4-35b-a3b-jepa-rsi-v2`.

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

## Tier 3 — Engine Speed & Architecture Scaling

1. **Install `causal_conv1d` + `flash-linear-attention` (`fla`) for Blackwell `sm_120`:** Eliminates PyTorch reference GDN fallback for **3–5× faster** training & evaluation.
2. **Inference-Time Zero-Execution Best-of-4 Wrapper:** Expose a local CLI/HTTP wrapper that generates 4 `<think>` prefixes in parallel, scores them with `LatentTrajectoryVerifier` + `ContrastiveBlockTangentPredictor` (zero code execution), and completes only the winning trajectory — giving **~+6–10% `pass@1`** even on open-ended prompts with no unit tests.
3. **Wider LoRA Target Ablation (v3):** Once multi-domain data grows (Rust + LCB + SQL + Math), ablate adding rank-8 LoRA to the 30 GDN `in_proj`/`out_proj` or shared experts (still BF16, `< 0.5 GiB` VRAM) strictly against the 104-task + domain val suites.
4. **Extend to `Inkling-2-Mini` (`runbooks/inkling_2_mini_latent_jepa_verifiable_rsi_runbook.md`):** Port `ContrastiveBlockTangentPredictor` (`sg(z)`) + KL-SFT + stabilized GRPO to the looped Inkling-2-Mini architecture (`layers 6..17` across loop iterations 1→2→3).
