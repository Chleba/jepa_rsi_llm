---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
pipeline_tag: text-generation
tags:
- breadwen
- breadwen4
- qwen4
- qwen4_moe
- gptq
- w4a16
- jepa
- intact-jepa
- grpo
- verifiable-rl
- 3d-reasoning
- threejs
- single-gpu
- rtx5090
- reasoning
- coding
---

# Breadwen-35B-A3B (`v5.1` — Standalone Merged Full Model)

**`breadwen-35b-a3b`** is the first complete standalone merged full-model release of the **Breadwen4** series — built on [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total parameters, 3B active MoE + 20B Layer-2 PLE n-gram table) with our **`v5.1`** 100% on-policy Shared-Expert (`r=8`) + QSA (`r=24`) LoRA weights **losslessly merged into the native BF16 matrices (`160/160` tensors bitwise-verified)** for **0% runtime adapter overhead**.

- **LoRA & Detached JEPA Verifier Bundle:** [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) (tag `v5.1`)
- **Full Training, Verification & Merge Codebase:** [`chleba/jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm)

---

## Highlights (`breadwen-35b-a3b` `v5.1`)

- **24-Benchmark Matilda-24 Paired Eval (`360` tasks, strict deterministic grading, 0 LLM judge):**
  - **Overall:** **`82.50%`** *(statistically tied with untouched Base `83.06%`, 95% CI `[-3.61, +2.50]` — zero catastrophic forgetting!)*
  - **Code & Tools (`5` bench avg):** **`86.7%`** (**`+6.7%` vs. Base**, 0 losses!) — **BFCL `100.0%`** (`+6.7%`), **MBPP+ `86.7%`** (`+20.0%` unseen!), **HumanEval+ `93.3%`** (`+6.7%`), **CRUXEval `93.3%`**, **LiveCodeBench `60.0%`**.
  - **Reasoning (`2` bench avg):** **`70.0%`** (**`+6.7%` vs. Base**) — **BBEH `60.0%`** (`+13.3%` unseen), **ZebraLogic `80.0%`**.
  - **Science & General Knowledge (`5` bench avg):** **`82.7%`** (`+0.0%` vs. Base; **SuperGPQA `73.3%` [`+6.7%` unseen]**).
  - **Maths (`5` bench avg):** **`84.0%`** (**AIME 2025 `73.3%`**, **MATH-500 `93.3%`**, **MGSM `100.0%`**).
  - **Long Context & Reading:** **RULER `100.0%`**, **Belebele `100.0%`**, **MedQA `100.0%`**.
- **Strictly Held-Out Non-Coding General-60 (`0%` train exposure):** **`76.67%`** (`+1.67%` vs. Base `75.00%`; GPQA-Diamond `55%`, MMLU-Pro `80%`, BBH `95%`), **all-time highest residual representation rank (`mean_eff_rank_z9 = 71.67` vs. Base `66.71`)**.
- **Fixed 55-Task 3D Benchmark:** **`60.00%`** (**Node.js-verified Three.js `66.7%` [`+13.3%` vs. Base]**, **Solid Geometry `93.3%`**, **3D Spatial Rotation `60.0%`**), trained with Chromium WebGL + Qwen4 Vision self-critique & visual self-repair.
- **100% On-Policy Anti-Slop Creative Writing & Multimodal Vision Intact:** Zero external-model off-policy SFT contamination; multimodal vision encoder (`--vision dynamic`) verified intact.

---

## Architecture & Quantization Details

- **Routed Experts (256 experts × 40 layers):** Untouched symmetric group-128 W4A16 (GPTQ-Int4 in `safetensors` / NVFP4 in `.basalt`) — **0% routed-expert degradation**.
- **Merged Weights (160 native-BF16 tensors, FP32-accumulated lossless merge):**
  - All 40 Shared Expert MLPs (`layers.{0..39}.mlp.shared_expert.{gate,up,down}_proj.weight`, `r=8, α=16`)
  - All 10 Global Qwen Sparse Attention layers (`layers.{3,7,11,...,39}.self_attn.{q,k,v,o}_proj.weight`, `r=24, α=48`)
- **Layer-2 PLE 10M-row n-gram table:** Untouched FP8 E4M3FN (`19.07 GiB` host RAM, `0 GiB` VRAM).
- **Hardware Footprint:** Fits comfortably on a **single 32 GiB GPU (e.g. RTX 5090)** (`20.73 GiB` VRAM in PyTorch W4A16; `~25.9 GiB` VRAM with Vision + 262k context in Basalt NVFP4 at `~260 tok/s`).

---

## License & Credits

- **Apache 2.0** (matching `Qwen/Qwen4-35B-A3B`).
- Built on a single RTX 5090 using [`chleba/jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm).
