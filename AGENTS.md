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

## Current Banked State (Verified 2026-12-18)

- **Latest Release `breadwen-35b-a3b` (`v5.1`, LIVE on HF `chleba/breadwen4-35b-a3b-lora` tag `v5.1`):** `checkpoints/v5_1_stage1/cycle_006/`
  - 160-target 100% on-policy LoRA (`30 MB`, `7.62M` params: `r=8` Shared Experts + `r=24` QSA): `checkpoints/v5_1_stage1/cycle_006/lora/`
  - Standalone bitwise-verified merged HF checkpoint (`160/160`, `max_abs_diff=0.0`): `models/breadwen-35b-a3b/`
  - Standalone bit-exact Basalt NVFP4 pack (`34.4 GB`, Vision `--vision dynamic` intact, currently live on `0.0.0.0:8080`): `/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen-35b-a3b-NVFP4.basalt` (hardlink to `breadwen4-35b-a3b-v5_1-NVFP4.basalt`)
  - **Confirmed `v5.1` Results (Experiments 8 & 8b in `docs/JEPA_GENERALIZATION_RESEARCH.md`):** **Full Matilda-24 (`n=2,396` paired across `24/24` benchmarks): `80.75%` vs Base `80.44%` (`+0.31%` NET GAIN**, CI `[-1.15, +1.77]`, micro-all **`81.59%` [`+0.71%`]**, strictly unseen `n=2,161` **`81.26%` [`+0.14%`]**, `−2.1%` tokens; **Code & Tools `76.5%` [`+3.0%`]: MBPP+ `84.2%` [`+7.5%` / `+10.5%` unseen], HE+ `86.6%` [`+6.1%`], LCB `28.8%` [`+2.5%`], BFCL `91.1%`**; **Science & General `81.1%` [`+0.8%` unseen]: SciBench `83.0%` [`+5.0%`], GPQA Diamond `n=198` `83.3%` [`+1.5%`], Global-MMLU `85.0%` [`+1.0%`]**; **MATH-500 `92.7%` [`+2.0%`], TheoremQA `83.0%` [`+2.0%`]**; RULER `100%`, Belebele `97%`, LongBench v2 `77.1%`), General-60 **`76.67%`** (`+1.67%` vs Base, all-time record **`mean_eff_rank_z9 = 71.67`**), Fixed 3D-55 **`60.00%`** (Three.js `66.7%`, Solid `93.3%`, Spatial `60.0%`).
- **Banked `v4.1` (tag `v4.1`, Short-Cap Reasoning & Zero-Shot Systems Champion):** `checkpoints/v4_1_stage1/cycle_004/` (`81.67%` General-60 [GPQA-D `70%`], `80.0%` zero-shot GLSL+Rust, `0.9433` Hard-42 Verifier AUROC).
- **Banked `v5` (3D & Latent Verifier Specialist):** `checkpoints/v5_stage1/cycle_010/` (`69.09%` 3D-55 [Three.js `80%`, 3D Robotics/Graphics `50%`], `73.3%` BBEH, `0.9105` zero-shot General-60 Verifier AUROC / `0.7770` Tangent AUROC).
- **Hugging Face Publishing Policy (user-confirmed):**
  - Stable adapter repo live: `chleba/breadwen4-35b-a3b-lora` (tags: `v3`, `v4.1`, `v5.1`).
  - Standalone full-model Basalt repo live: `chleba/breadwen-35b-a3b-NVFP4-basalt` (tag: `v5.1`, `34.4 GB`, uploaded via `hf_xet` in `83s`!).
  - Future full-model uploads require explicit user confirmation before pushing `34–43 GB` artifacts.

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
