# AGENTS.md — `jepa_rsi` Workspace Handoff Guide

Standalone repository for **Latent JEPA + Verifiable Recursive Self-Improvement (RSI)** post-training on a single RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Moved here cleanly from `/home/chleba/Documents/glm5.3-flash-sm80/` on 2026-12-16 so development continues independently.

## Hardware & Environment

- **GPU:** 1× NVIDIA GeForce RTX 5090 (32 GiB VRAM, Blackwell `sm_120`), 62 GiB host RAM.
- **Python venv:** `/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python`
  (`torch 2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`, `trl 1.19.0`, `triton 3.6.0`, `fla 0.6.1`, native Blackwell `sm_120` `causal_conv1d 1.7.0`, `sympy 1.14.0`, `hf_xet`, `hf_transfer`, plus `node v25.7.0` for Three.js verification).
- **Local Qwen4 checkpoint:** `models/Qwen4-35B-A3B-GPTQ-Int4` (symlink to `/home/chleba/Documents/glm5.3-flash-sm80/models/Qwen4-35B-A3B-GPTQ-Int4`, 43 GB, irreplaceable — **never modify in place**!).
  - Routed experts: W4A16 symmetric group-128 (`15.47 GiB` VRAM via Triton frozen-expert autograd).
  - Non-expert weights (incl. all 10 Sparse Attention layers `3,7,...,39`): native BF16 (`5.26 GiB` VRAM). Total base VRAM = `20.73 GiB`.
  - Layer-2 PLE 10M-row n-gram table: FP8 E4M3FN (`19.07 GiB` host RAM, `0 GiB` VRAM).
- **Local Basalt Qwen4 packs & tools (NEVER modify original base pack in place!):**
  - Original untouched base pack: `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt`
  - Standalone merged `v3` pack: `/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-NVFP4.basalt`
  - Standalone merged `v4.1` champion pack: `/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v4_1-NVFP4.basalt`
  - Engine binary: `/home/chleba/Documents/basalt/engine/bin/basalt` (`v0.7.0`, `Q4_PARALLEL=1`, `260 tok/s` with `--spec 8`)
  - Pack tools: `/home/chleba/Documents/basalt-git/tools/{model_file.py, ggufq.py, convert/verify_pack.py}`
  - Launch script: `/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh`

## Current Banked State (Verified 2026-12-17)

- **Champion `breadwen4-35b-a3b` (`v4.1`) checkpoint:** `checkpoints/v4_1_stage1/cycle_004/`
  - `r=32, alpha=64` 10-layer QSA LoRA (`27 MB`, `6.88M` params): `checkpoints/v4_1_stage1/cycle_004/lora/`
  - 3-domain `INTACT-JEPA` + `MidLayerInvariantVerifier(Blocks 4–6)` (`46 MB`): `checkpoints/v4_1_stage1/cycle_004/intact_reasoning_jepa.pt`
  - Calibrated Block-9 Contrastive Tangent JEPA + Verifier (`9.2 MB`): `checkpoints/v4_1_stage1/cycle_004/contrastive_jepa_verifier.pt`
- **Confirmed `v4.1` 4-Suite Held-Out Results (logged as Experiments 1–6 in `docs/JEPA_GENERALIZATION_RESEARCH.md`):**
  - **Suite 3 (60-Task Strictly Held-Out Non-Coding General, 0% train exposure):** **`75.00% → 81.67%` (`+6.67%`!)** — **GPQA-Diamond `50.0% → 70.0%` (`+20.0%`!)**, **MMLU-Pro `75.0% → 80.0%`**, BBH Logic `95.0%`.
  - **Suite 4 (55-Task Held-Out 3D Benchmark, Basalt `~95s`):** **`3d_graphics_robotics_code` `10.0% → 40.0%` (`4×` Base!)**, **`3d_threejs_verified` `53.3% → 66.7%` (`+13.3%`!)**.
  - **Suite 1 (24-Task Low-Effort Coding `n=4`):** `pass@1 = 63.54%` (`+15.6%` vs Base, `+3.1%` vs `v3`, `−8%` faster; HumanEval+ `91.7%/100%`, MBPP+ `67.3%/84.6%`). *(Banked `v2` 104-task confirmation: `53.61% → 65.87%` p1, `67.31% → 77.88%` p4, `bo4_ver = 72.12%`.)*
  - **Suite 2 (42-Task High-Effort Hard):** MATH-500 L4–5 `85.0%`, record **Verifier AUROC = `0.9433`**.
  - **Basalt-Accelerated On-Policy GRPO (`jepa_rsi/stage1_basalt_grpo.py`):** `4` cycles × `24` tasks × `4` rollouts (`384` rollouts) in **`38.1 min`** (`9.5×` speedup, peak VRAM `25.83 GiB`).
- **Hugging Face Publishing Policy (user-confirmed):**
  - Two stable repos under `chleba`: `chleba/breadwen4-35b-a3b-lora` (live, tagged `v3`, `v4.1`) and `chleba/breadwen4-35b-a3b-NVFP4-basalt` (do NOT upload `.basalt` unless explicitly asked).
  - **Manual command approval only** via gated `bash hf/release_breadwen4.sh --version vX --cycle-dir ... --general-eval ... --upload-adapter`.

## Hard-Won Gotchas (Do NOT Re-Hit These)

1. **Never inject unanchored JEPA/verifier gradients into Qwen4's residual stream:** Always keep `detach_state=True` (`sg(z)`) on all JEPA/verifier/intent heads.
2. **Preserve `<think>` / `</think>` special tokens:** Always use `decode_qwen4_completion()` in `jepa_rsi/qwen4_loader.py`.
3. **Hyper-Connections (`hc_count=4`):** Collapse `(B, S, 8192)` via `.unflatten(-1, (4, 2048)).mean(dim=-2)` at block exits `(3, 7, ..., 39)`; mid-layer peak is `Blocks 4–6` (`Layers 19, 23, 27`).
4. **Never split repair SFT across 7 source names in `stage0_5_sft.py`:** Always collapse into `"self_repair"`, filter verbose repairs `> 3,600` chars, and pass `--domain-balanced` + `--lora-r 32 --lora-alpha 64`.
5. **Always strip `,gt=...` from verifier errors** before feeding them to Turn-2 self-repair prompts (`_sanitize_verifier_error` in `collect_repair_trajectories.py`).
6. **`nvidia/OpenCodeReasoning-2` is unusable** (`question="-"` in every row).

## Next Potential Steps (`v5`)

1. Scale Basalt-accelerated GRPO (`jepa_rsi/stage1_basalt_grpo.py`) to `12–16` cycles (`300+` tasks in ~2h!) with higher token caps (`3072`) on `3d_spatial_rotation` & `livecodebench_v6`.
2. Add specialized verifiers & datasets: Rust (`cargo test`), TypeScript (`tsc`/`vitest`), SQL (DuckDB), Bash/Terminal-Bench, and Czech technical coding.
3. Expose `Blocks 4–6` mid-layer pooling in Basalt to run Guarded-A early-prefix pruning at `260 tok/s`.
