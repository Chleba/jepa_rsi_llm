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

![Breadwen-35B-A3B Banner](./breadwen_banner.png)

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

### 1. Full Matilda-24 Paired 24-Benchmark Suite (**`2,396` Paired Tasks** across `24/24` Benchmarks)

Full deterministic evaluation (`4,792` runs, `temp=1.0, top_p=0.95, top_k=20`, thinking ON, `4k–12k` token budgets, **0 LLM judge**) — full per-benchmark report in [`MATILDA24_FULL_V5_1_REPORT.md`](./MATILDA24_FULL_V5_1_REPORT.md):

| Category / Benchmark (`n`) | Base `Qwen4-35B-A3B` | **`breadwen-35b-a3b` (`v5.1`)** | Local Δ | Unseen-Only / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **OVERALL MACRO-24 AVERAGE (`2,396` tasks)** | `80.44%` | **`80.75%`** | **`+0.31%`** | **`95% CI [-1.15, +1.77]`** — **NET GAIN OVER BASE!** |
| **Paired Micro-All (`2,396` tasks)** | `80.88%` (`1938/2396`) | **`81.59%`** (`1955/2396`) | **`+0.71%`** | **`+17` net solved**, **`−2.1%` fewer tokens** |
| **Strictly Unseen Micro-All (`2,161` tasks)** | `81.12%` (`1753/2161`) | **`81.26%`** (`1756/2161`) | **`+0.14%`** | **Positive zero-exposure transfer!** |
| **Code & Tools (`5` bench avg, `n=554`)** | `73.5%` | **`76.5%`** | **`+3.0%`** | **MBPP+ `+10.5%` unseen!** |
| &nbsp;&nbsp;↳ MBPP+ (`n=120`) | `76.7%` | **`84.2%`** | **`+7.5%`** | **`+10.5%`** (`n=57` unseen) |
| &nbsp;&nbsp;↳ HumanEval+ (`n=164`) | `80.5%` | **`86.6%`** | **`+6.1%`** | Full 164-task set |
| &nbsp;&nbsp;↳ LiveCodeBench (`n=80`) | `26.2%` | **`28.8%`** | **`+2.5%`** | **`+2.7%`** (`n=73` unseen) |
| &nbsp;&nbsp;↳ BFCL (`n=90`) / CRUXEval (`n=100`) | `91.1% / 93.0%` | **`91.1%`** / `92.0%` | `+0.0% / −1.0%` | 100% unseen |
| **Science & General Knowledge (`5` bench, `n=658`)** | `80.3%` | **`81.1%`** | **`+0.8%`** | **100% unseen zero-exposure gain!** |
| &nbsp;&nbsp;↳ SciBench (`n=100`) | `78.0%` | **`83.0%`** | **`+5.0%`** | 100% unseen |
| &nbsp;&nbsp;↳ GPQA Diamond (`n=198`, full set!) | `81.8%` | **`83.3%`** | **`+1.5%`** | 100% unseen |
| &nbsp;&nbsp;↳ Global-MMLU (`n=100`) / MMLU-Pro (`n=140`) | `84.0% / 85.0%` | **`85.0% / 85.0%`** | **`+1.0% / +0.0%`** | 100% unseen |
| &nbsp;&nbsp;↳ SuperGPQA (`n=120`) | `72.5%` | `69.2%` | `−3.3%` | 100% unseen |
| **Maths (`5` bench avg, `n=400`)** | `83.7%` | `83.4%` | `−0.3%` | **MATH-500 `92.7%` (`+2.0%`), TheoremQA `83.0%` (`+2.0%`), HMMT25 `70.0%` (`+0.0%`)** |
| **Instructions & Long Context (`4` bench, `n=316`)** | `89.8%` | **`89.6%`** | `−0.2%` | **RULER `100.0%`, Belebele `97.0%`, LongBench v2 `77.1%`** (`+0.0%` each!) |
| **Reasoning (`2` bench, `n=172`)** | `70.0%` | `68.8%` | `−1.2%` | ZebraLogic `88.8%`, BBEH `48.9%` (100% unseen) |
| **Professional (`3` bench, `n=296`)** | `81.5%` | `79.1%` | `−2.4%` | MedQA `96.0%`, LegalBench `82.3%`, FinQA `59.0%` (100% unseen) |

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
