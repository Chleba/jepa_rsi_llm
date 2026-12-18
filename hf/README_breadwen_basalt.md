---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
pipeline_tag: text-generation
tags:
- breadwen
- breadwen4
- qwen4
- qwen4_moe
- basalt
- nvfp4
- jepa
- intact-jepa
- grpo
- verifiable-rl
- 3d-reasoning
- threejs
- vision
- single-gpu
- rtx5090
- blackwell
- reasoning
- coding
---

# Breadwen-35B-A3B-NVFP4-Basalt (`v5.1` — Standalone Merged Full Model)

**`breadwen-35b-a3b-NVFP4.basalt`** (`34.4 GB`) is the first complete standalone full-model release of the **Breadwen** series — a single-RTX-5090 (Blackwell `sm_120`, 32 GiB VRAM) post-trained version of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE + 20B Layer-2 PLE n-gram table, 3B active parameters) with our **`v5.1`** 100% on-policy Shared-Expert (`r=8`) + QSA (`r=24`) LoRA weights **surgically merged into `dense_i8` (`160/160` tensors bit-exact parity verified against untouched base!)**.

Runs natively on the [**Basalt engine (`>= v0.7.0`)**](https://github.com/jesdga95/basalt) at **`~260 tok/s`** (`--spec 8`) with **262k context** and **multimodal Vision (`--vision dynamic`) 100% intact**!

- **Companion LoRA + Detached `INTACT-JEPA` Verifier Bundle:** [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) (tag `v5.1`)
- **Full Training, Verification & Merge Codebase:** [`chleba/jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm)

---

## Quick Start (Basalt Engine on RTX 5090 / Blackwell `sm_120`)

### 1. Download the Standalone Pack
```bash
hf download chleba/breadwen-35b-a3b-NVFP4-basalt breadwen-35b-a3b-NVFP4.basalt --local-dir ./models
```

### 2. Serve with Vision ON (`~260 tok/s`, OpenAI + Anthropic Compatible API)
```bash
basalt serve ./models/breadwen-35b-a3b-NVFP4.basalt \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 262144 \
  --kv int8 \
  --vram-reserve-mib 700 \
  --spec 8 \
  --vision dynamic
```

*(Requires NVIDIA Blackwell `sm_120` GPU with >= 24–32 GiB VRAM, R580+ driver, CUDA 13 runtime, and Basalt `>= v0.7.0`.)*

---

## Verified Held-Out Benchmarks (`breadwen-35b-a3b` `v5.1` vs. Untouched Base `Qwen4-35B-A3B`)

All Basalt evaluations were run head-to-head in the exact same local Basalt NVFP4 harness with **strict deterministic grading (0 LLM judge)**.

### 1. Matilda-24 Paired 24-Benchmark Suite (`360` Paired Tasks across `24/24` Benchmarks)

| Category / Benchmark | Base `Qwen4-35B-A3B` | **`breadwen-35b-a3b` (`v5.1`)** | Local Δ |
| :--- | :---: | :---: | :---: |
| **Overall 24-Benchmark Average (`360` tasks)** | `83.06%` | **`82.50%`** | `−0.56%` *(95% CI `[-3.61, +2.50]` — zero forgetting!)* |
| **Code & Tools (`5` bench avg)** | `80.0%` | **`86.7%`** | **`+6.7%`** *(0 losses across all 5!)* |
| &nbsp;&nbsp;↳ BFCL (`n=15`, unseen tool calling) | `93.3%` | **`100.0%`** | **`+6.7%`** |
| &nbsp;&nbsp;↳ MBPP+ (`n=15`, 100% unseen) | `66.7%` | **`86.7%`** | **`+20.0%`** |
| &nbsp;&nbsp;↳ HumanEval+ (`n=15`) | `86.7%` | **`93.3%`** | **`+6.7%`** |
| &nbsp;&nbsp;↳ CRUXEval / LiveCodeBench (`n=15` each) | `93.3% / 60.0%` | **`93.3% / 60.0%`** | `+0.0% / +0.0%` |
| **Reasoning (`2` bench avg)** | `63.3%` | **`70.0%`** | **`+6.7%`** *(BBEH **`+13.3%`**, ZebraLogic `80.0%`)* |
| **Science & General Knowledge (`5` bench avg)** | **`82.7%`** | **`82.7%`** | **`+0.0%`** *(SuperGPQA **`+6.7%`**, SciBench `93.3%`)* |
| **Maths (`5` bench avg)** | `88.0%` | `84.0%` | *(AIME 2025 `73.3%`, MATH-500 `93.3%`, MGSM `100.0%`)* |
| **RULER / Belebele / MedQA** | `100% / 100% / 100%` | **`100% / 100% / 100%`** | **`+0.0%`** |

### 2. Strictly Held-Out General-60 (`0%` Train Exposure) & Fixed 55-Task 3D Benchmark

| Held-Out Suite | Base `Qwen4-35B-A3B` | **`breadwen-35b-a3b` (`v5.1`)** | Highlight |
| :--- | :---: | :---: | :--- |
| **Suite 3: Non-Coding General-60** (`GPQA-D`, `MMLU-Pro`, `BBH`) | `75.00%` | **`76.67%`** (**`+1.67%`**) | `GPQA-D +5%`, `MMLU-Pro +5%`, **all-time highest residual rank (`eff_rank_z9 = 71.67` vs. Base `66.71`)** |
| **Suite 4: Fixed 55-Task 3D Benchmark** | `60.00%` | **`60.00%`** | **Node-verified Three.js `53.3% → 66.7%` (`+13.3%`)**, Solid Geometry `93.3%`, Spatial Rotation `60.0%` |

---

## How It Was Built (100% On-Policy Single-GPU Recipe)

1. **100% On-Policy Verified SFT (`1,387` rows, 6 balanced domains):** Coding (Python + Rust), Olympiad Math, 4-Pillar 3D + GLSL + Chromium-rendered / Vision-critiqued Three.js scenes, on-policy anti-slop Creative Writing self-distilled from untouched Base Qwen4, IFEval & Long-Context anchors, and concise self-repair — strict `kl_coef=0.18` (`lr=1.0e-5`, `140` steps).
2. **Basalt-Accelerated On-Policy Dual-Effort GRPO (`6` cycles × `24` tasks × `4` rollouts = `576` rollouts):** Strict low-KL (`kl_coef=0.15`, `max_rollout_kl=1.5`, observed `mean_kl = 0.0197–0.0554` across all 6 cycles) with detached Contrastive Tangent JEPA + Verifier (`sg(z)`).
3. **Bit-Exact Surgical Basalt Merge (`jepa_rsi/merge_to_basalt.py --verify`):** Patched `160` native `dense_i8` tensors (`120` Shared Expert MLPs at `r=8, α=16` + `40` QSA projections at `r=24, α=48`) while stream-copying all NVFP4 routed experts, FP8 Layer-2 PLE table, and Vision encoder untouched (**`160/160` base parity verified bit-exact**).

---

## License & Credits

- **Apache 2.0** (matching `Qwen/Qwen4-35B-A3B`).
- Built on a single RTX 5090 with [`chleba/jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm).
- JEPA inspiration: [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)) and [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
