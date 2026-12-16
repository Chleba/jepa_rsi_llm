# AGENTS.md — `jepa_rsi` Workspace Handoff Guide

Standalone repository for **Latent JEPA + Verifiable Recursive Self-Improvement (RSI)** post-training on a single RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Moved here cleanly from `/home/chleba/Documents/glm5.3-flash-sm80/` on 2026-12-16 so development continues independently.

## Hardware & Environment

- **GPU:** 1× NVIDIA GeForce RTX 5090 (32 GiB VRAM, Blackwell `sm_120`), 62 GiB host RAM.
- **Python venv:** `/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python`
  (`torch 2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`, `trl 1.19.0`, `triton 3.6.0`, `tiktoken 0.14.0`).
  *Note:* `causal_conv1d` and `fla` (`flash-linear-attention`) are NOT yet installed → PyTorch uses slower reference GDN fallback (~12 tok/s decode; compiling/installing them for `sm_120` is a top Tier-3 speedup).
- **Local Qwen4 checkpoint:** `models/Qwen4-35B-A3B-GPTQ-Int4` (symlink to `/home/chleba/Documents/glm5.3-flash-sm80/models/Qwen4-35B-A3B-GPTQ-Int4`, 43 GB, irreplaceable — **never modify in place**!).
  - Routed experts: W4A16 symmetric group-128 (`15.47 GiB` VRAM via Triton frozen-expert autograd).
  - Non-expert weights (incl. all 10 Sparse Attention layers `3,7,...,39`): native BF16 (`5.26 GiB` VRAM). Total base VRAM = `20.73 GiB`.
  - Layer-2 PLE 10M-row n-gram table: FP8 E4M3FN (`19.07 GiB` host RAM, `0 GiB` VRAM).
- **Local Basalt Qwen4 pack & tools (for Tier-0 deployment):**
  - Pack: `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt`
  - Engine binary: `/home/chleba/Documents/basalt/engine/bin/basalt` (no runtime `--lora` flag)
  - Pack tools: `/home/chleba/Documents/basalt-git/tools/{model_file.py, ggufq.py, convert/verify_pack.py}`
  - Launch script: `/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh`

## Current Banked State (Verified 2026-12-16)

- **Winning v2 checkpoint:**
  - 10-layer QSA LoRA (`14 MB`, `r=16, alpha=32`): `checkpoints/v2_stage1/cycle_004/lora/`
  - Contrastive Tangent JEPA + Detached Verifier (`9.2 MB`): `checkpoints/v2_stage1/cycle_004/contrastive_jepa_verifier.pt`
- **Confirmed full 104-task held-out results (`results/eval_full104_summary.txt`, 832 rollouts, `reasoning_effort=low`, `max_new_tokens=640`, `temp=0.6`):**
  - Raw `pass@1`: **`53.61% → 65.87%` (`+12.26%`, sign-test `p = 0.0031`)**
  - Raw `pass@4`: **`67.31% → 77.88%` (`+10.57%`, `13` newly solved vs. `2` lost, McNemar `p = 0.0074`)**
  - HumanEval+ (`n=25`): `86.0% → 90.0% pass@1`, `92.0% → 100.0% pass@4` (`25/25`)
  - MBPP+ (`n=57`): `45.6% → 68.0% pass@1`, `66.7% → 82.5% pass@4`
  - LiveCodeBench v6 (`n=18`): `45.8% → 40.3% pass@1`, `50.0% → 50.0% pass@4` (only 18 LCB SFT examples → top Tier-1 target!)
  - AIME 2025 (`n=4`): `0% → 0%` (needs `reasoning_effort=high` + 2k–4k tokens)
  - Zero-execution Best-of-4 reranking: `bo4_ver = 72.12%` (`verifier_auroc = 0.8567`, 24/30 = 80.0% on mixed tasks), `bo4_dual = 70.19%` (`tangent_margin_auroc = 0.7700`), wall-time **−17.1% faster**.
- **Staged Hugging Face release bundle (23 MB):** `hf_export/` (re-staged via `bash hf/prepare_hf_release.sh`; upload via `--upload USER/REPO`).

## Hard-Won Gotchas (Do NOT Re-Hit These)

1. **Never inject unanchored JEPA/verifier gradients into Qwen4's residual stream:** v1 proved `verifier_bce` leaking into `predictor.gate` on `var=0` steps crashed HumanEval+ (`95.8% → 50.0%`). Always keep `detach_state=True` (`sg(z_b)`) on auxiliary JEPA/verifier heads.
2. **Preserve `<think>` / `</think>` special tokens:** Qwen4 registers them as `additional_special_tokens` (`248068`/`248069`), so `skip_special_tokens=True` deletes them. Always use `decode_qwen4_completion()` in `jepa_rsi/qwen4_loader.py`.
3. **Hyper-Connections (`hc_count=4`):** Qwen4 decoder layers output `(B, S, 4 * 2048) = (B, S, 8192)`. Collapse via `.unflatten(-1, (4, 2048)).mean(dim=-2)` at block exits `(3, 7, 11, ..., 39)`.
4. **Never use `glm53f-sm80` for Qwen4 trace collection** until its Qwen4 prompt-adherence bug (`add_two -> add`) is fixed — use PyTorch or merged Basalt.
5. **`nvidia/OpenCodeReasoning-2` is unusable** (ships `question="-"` in every row).

## Immediate Next Steps (See `ROADMAP.md`)

1. **Tier 0A:** Build & run lossless safetensors merger (`W + 2 * B @ A` on 40 BF16 QSA tensors across 3 shards) and/or Basalt `.basalt` surgical merger (`dense` + `dense_i8` only) → verify with `verify_pack.py` and serve on `basalt-qwen4-35b.sh`.
2. **Tier 0B:** Push `hf_export/` to Hugging Face & this repo to GitHub when user gives repo URLs.
3. **Tier 1:** Add verified teacher-distilled LiveCodeBench v6 + MATH-500 + AIME traces (`--extra-distill-jsonl`) + dual effort (`low`/`high`) training to lift LCB & Math.
4. **Tier 2:** Add specialized verifiers & datasets: Rust (`cargo test` from `~/Documents/inkling-ngram/`), TypeScript (`tsc`/`vitest`), SQL (DuckDB), Bash/Terminal-Bench, and Czech technical coding.
5. **Tier 3:** Install `causal_conv1d` + `fla` for `sm_120`, wire Basalt as 100+ tok/s rollout engine, and expose zero-execution Best-of-4 latent reranking at inference time.
