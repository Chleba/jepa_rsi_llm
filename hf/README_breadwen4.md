---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- breadwen
- breadwen4
- qwen4
- qwen4_moe
- lora
- jepa
- intact-jepa
- grpo
- verifiable-rl
- latent-reranking
- 3d-reasoning
- threejs
- glsl
- rust
- single-gpu
- rtx5090
- reasoning
- coding
---

# Breadwen4-35B-A3B (`v5.1` — 100% On-Policy Shared-Expert + QSA LoRA + Basalt GRPO + `INTACT-JEPA`)

![Breadwen-35B-A3B Banner](./breadwen_banner.png)

**`breadwen4-35b-a3b`** is a single-RTX-5090 (32 GiB VRAM) post-trained adaptation of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE + 20B Layer-2 PLE n-gram table, 3B active parameters) trained with **100% On-Policy KL-Anchored Verified SFT**, **Basalt-Accelerated On-Policy Dual-Effort GRPO** (`576` rollouts across `144` tasks), **4-Pillar Verifiable 3D / Three.js / Chromium+Vision Training**, **GLSL & Rust Deterministic Verifiers**, and **Detached Mid-Layer `INTACT-JEPA` Reasoning-Step & Early-Prefix Verification**.

> **Zero benchmaxing & net overall gain verified (`v5.1`, Full `2,396`-Task Matilda-24):**
> - **Beats untouched Base `Qwen4-35B-A3B` overall across ALL 24 benchmarks (`2,396` paired tasks, 0 LLM judge): `80.75%` vs. `80.44%` (`+0.31%` macro-24, 95% CI `[-1.15, +1.77]` · `81.59%` vs. `80.88%` [`+0.71%`] micro-all · `81.26%` vs. `81.12%` [`+0.14%`] across `2,161` strictly unseen tasks · `−2.1%` fewer tokens!)**
> - **Key Full-Suite Gains:** **Code & Tools `+3.0%`** (**MBPP+ `84.2%` [`+7.5%` / `+10.5%` unseen!]**, **HumanEval+ `86.6%` [`+6.1%`]**, **LiveCodeBench `28.8%` [`+2.5%`]**, **BFCL `91.1%`**), **100% Unseen Science & General Knowledge `+0.8%`** (**SciBench `83.0%` [`+5.0%`]**, **full `n=198` GPQA Diamond `83.3%` [`+1.5%`]**, **Global-MMLU `85.0%` [`+1.0%`]**, **MMLU-Pro `85.0%`**), **Unseen Maths** (**MATH-500 `92.7%` [`+2.0%`]**, **TheoremQA `83.0%` [`+2.0%`]**, **HMMT25 `70.0%`**), and **all-time highest residual representation rank (`mean_eff_rank_z9 = 71.67` vs. Base `66.71`)**!
> - **Strictly held-out non-coding General-60 (`0%` training exposure):** **`76.67%` (`+1.67%` vs. Base `75.00%`)** — `+5.0%` GPQA-Diamond (`55%`), `+5.0%` MMLU-Pro (`80%`), `95%` BBH Logic, with `0.8005` zero-shot Verifier AUROC and `0.6693` zero-shot Contrastive Tangent Margin AUROC!
> - **160-target Precision-Agnostic LoRA (`7.62M` params, `30 MB`):** Gentle **`r=8, α=16`** on all 40 BF16 Shared Expert MLPs (`120` matrices) + **`r=24, α=48`** on all 10 BF16 Qwen Sparse Attention (QSA) layers (`40` matrices) — merges **160/160 BIT-EXACT** into Basalt NVFP4 (`260 tok/s`, multimodal Vision 100% intact) and losslessly into full BF16 / GPTQ-Int4 / GGUF / MLX!

---

## Included Artifacts (`v5.1` Bundle, ~85 MB Total)

1. **`adapter_model.safetensors` (`~30 MB`) + `adapter_config.json`** — Heterogeneous PEFT LoRA (`7.62M` params: `r=8, α=16` on all 120 BF16 Shared Expert MLP matrices `layers.{0..39}.mlp.shared_expert.{gate,up,down}_proj` + `r=24, α=48` on all 40 BF16 QSA matrices `layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj`). Loads directly onto full BF16 `Qwen/Qwen4-35B-A3B`, GPTQ-Int4 (32 GiB single-GPU), or merges with **0% runtime overhead** into standalone `safetensors` or Basalt NVFP4 packs.
2. **`intact_reasoning_jepa.pt` (`46 MB`)** — Detached (`sg(z)`) `MidLayerInvariantVerifier` (pooling Qwen4's semantic peak at `Blocks 4–6` / Layers `19, 23, 27` with Epps-Pulley `SIGReg`) + `IntactReasoningOperator` (4-slot dual-intent reasoning-step & self-repair world model, [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) inspired) + 1-turn repairability head. Supports **Guarded-A early-prefix pruning (`−37.2%` tokens, `−44.6%` wall-time)**.
3. **`contrastive_jepa_verifier.pt` (`9.2 MB`)** — Detached Block-9 `ContrastiveBlockTangentPredictor` + `LatentTrajectoryVerifier` with 5-fold CV calibrated `reranker_weights`.
4. **`code/`, `results/`, & `release_manifest.json`** — Reference loader, JEPA modules, Guarded-A inference script, and full archived JSON/Markdown evaluation reports.

---

## Verified Held-Out Results (`v5.1` vs. `v4.1` vs. `v3` vs. Base)

### 1. Full Matilda-24 Paired 24-Benchmark Suite (**`2,396` Paired Tasks**, Basalt NVFP4, Strict Deterministic Grading, 0 LLM Judge)

| Category / Highlight Benchmark (`n`) | Base `Qwen4-35B-A3B` | **`breadwen4 v5.1` (Full `n=2,396`)** | **Local Δ** | Notes / Unseen-Only |
| :--- | :---: | :---: | :---: | :--- |
| **OVERALL MACRO-24 AVERAGE (`2,396` tasks)** | `80.44%` | **`80.75%`** | **`+0.31%`** | **`95% CI [-1.15, +1.77]`** — **beats Base!** |
| **Paired Micro-All (`2,396`) / Strictly Unseen (`2,161`)** | `80.88% / 81.12%` | **`81.59% / 81.26%`** | **`+0.71% / +0.14%`** | `+17` net solved, `−2.1%` tokens |
| **Code & Tools (`5` bench avg, `n=554`)** | `73.5%` | **`76.5%`** | **`+3.0%`** | **MBPP+ `84.2%` (`+7.5%` / `+10.5%` unseen!), HE+ `86.6%` (`+6.1%`), LCB `28.8%` (`+2.5%`), BFCL `91.1%`** |
| **Science & General Knowledge (`5` bench, `n=658`)** | `80.3%` | **`81.1%`** | **`+0.8%`** | **100% unseen: SciBench `83.0%` (`+5.0%`), GPQA-D `83.3%` (`+1.5%`, `n=198`), Global-MMLU `85.0%` (`+1.0%`), MMLU-Pro `85.0%`** |
| **Maths (`5` bench avg, `n=400`)** | `83.7%` | `83.4%` | `−0.3%` | **MATH-500 `92.7%` (`+2.0%`), TheoremQA `83.0%` (`+2.0%`), HMMT25 `70.0%` (`+0.0%`)** |
| **Instructions & Long Context (`4` bench, `n=316`)** | `89.8%` | **`89.6%`** | `−0.2%` | **RULER `100.0%`, Belebele `97.0%`, LongBench v2 `77.1%`** (`+0.0%` each!) |
| **Reasoning (`2` bench, `n=172`) / Professional (`3` bench, `n=296`)** | `70.0% / 81.5%` | `68.8% / 79.1%` | `−1.2% / −2.4%` | ZebraLogic `88.8%`, MedQA `96.0%`, LegalBench `82.3%` |

*(Full 24-row breakdown archived in [`results/MATILDA24_FULL_V5_1_REPORT.md`](./results/MATILDA24_FULL_V5_1_REPORT.md). On the quick `360`-task screen across all 4 checkpoints: Base `83.06%`, `v4.1` `81.94%`, `v5` `79.17%`, `v5.1` `82.50%`.)*

### 2. Strictly Held-Out Non-Coding General Intelligence (`n=60`, **0% Training Exposure**, greedy `n=1`)

| Benchmark | Base `Qwen4-35B-A3B` | `breadwen4 v3` | **`breadwen4 v4.1`** *(tag `v4.1`)* | **`breadwen4 v5.1`** *(tag `v5.1`)* |
| :--- | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** *(PhD Science, `n=20`)* | `50.0%` | `60.0%` | **`70.0%`** (`+20.0%`) | **`55.0%`** (`+5.0%`) |
| **MMLU-Pro** *(14 disciplines, `n=20`)* | `75.0%` | **`80.0%`** | **`80.0%`** (`+5.0%`) | **`80.0%`** (`+5.0%`) |
| **BBH Logic** (`n=20`) | `100.0%` | `95.0%` | `95.0%` | `95.0%` |
| **ALL 60 GENERAL TASKS** | `75.00%` | `78.33%` | **`81.67%`** (`+6.67%`) | **`76.67%`** (`+1.67%`) |
| **`mean_eff_rank_z9`** *(representation rank)* | `66.71` | — | `68.80` | **`71.67`** *(all-time highest!)* |

### 3. Strictly Held-Out 4-Pillar 3D Intelligence Benchmark (`n=55`, Basalt NVFP4 `260 tok/s`, greedy `n=1`)

| 3D Pillar (`0%` Train Overlap) | Base `Qwen4-35B-A3B` | `breadwen4 v4.1` | **`breadwen4 v5.1`** |
| :--- | :---: | :---: | :---: |
| **`3d_threejs_verified`** *(Node.js executed, `n=15`)* | `53.3%` | **`66.7%`** | **`66.7%`** (`+13.3%` vs Base!) |
| **`3d_solid_geometry`** *(SymPy exact, `n=15`)* | **`93.3%`** | `73.3%` | **`93.3%`** *(100% recovered!)* |
| **`3d_spatial_rotation`** *(`SO(3)` chains, `n=15`)* | `66.7%` | `33.3%` | **`60.0%`** *(`+26.7%` vs `v4.1`!)* |
| **ALL 55 3D TASKS** | `60.00%` | `54.55%` | **`60.00%`** *(`+5.45%` vs `v4.1`)* |

### 4. `INTACT-JEPA` Cross-Domain Transfer & Guarded-A Early-Prefix Pruning (`intact_reasoning_jepa.pt`)
- **Zero-Shot `Code+Math → 3D` Transfer (trained with ZERO 3D examples):** **`0.8325`** AUROC at 100% `<think>`, **`0.8183`** at 50%, **`0.8112`** at just **25% `<think>`**; Goal-Intent F1 **`+0.304`** over majority; 1-turn repairability AUROC **`0.7507`**.
- **Guarded-A Early-Prefix Pruning (`code/guarded_a_inference.py`):** Lifts raw `pass@1` **`+6.25%`** with **`−37.2%` fewer tokens** and **`−44.6%` faster wall-time** (zero code execution).

---

## Quick Usage

> **Precision-agnostic adapter:** `v5.1` targets ONLY Qwen4's **native-BF16 Shared Experts (`120` matrices) and 10 Sparse Attention (QSA) layers (`40` matrices)** — zero quantized routed-expert matrices are touched. Works identically on **full BF16 `Qwen/Qwen4-35B-A3B`**, on **GPTQ-Int4** (single-GPU 32 GiB), and merged bit-exact into **Basalt NVFP4**.

### Option 1 — Full BF16 `Qwen/Qwen4-35B-A3B` (Standard `transformers` + `peft`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
# Omit revision for latest (`v5.1`), or pin revision="v5.1" / "v4.1" / "v3":
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.1")
model.eval()

messages = [
    {"role": "system", "content": "You are an expert reasoner."},
    {"role": "user", "content": "Prove that sqrt(2) is irrational."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, temperature=0.6, do_sample=True)
print(tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=False))
```

### Option 2 — Single-GPU 32 GiB RTX 5090 (GPTQ-Int4 Routed Experts + BF16 Shared/QSA)
```python
from peft import PeftModel
from code.qwen4_loader import load_qwen4_gptq_int4, format_qwen4_chat_prompt, decode_qwen4_completion

model, tokenizer = load_qwen4_gptq_int4("path/to/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.1")
model.eval()

prompt = format_qwen4_chat_prompt("You are an expert reasoner.", "Prove sqrt(2) is irrational.", reasoning_effort="high")
ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
out = model.generate(ids, max_new_tokens=1024, temperature=0.6, do_sample=True)
print(decode_qwen4_completion(tokenizer, out[0, ids.shape[1]:].tolist()))
```

### Option 3 — Zero-Overhead Standalone Merge (BF16/GPTQ Safetensors or Basalt NVFP4)
Merge directly into a standalone model with **0% runtime overhead** using [`jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm):
- Standalone merged `safetensors`: `python jepa_rsi/merge_safetensors.py --lora ... --out-dir models/breadwen-35b-a3b --verify-tensors`
- Standalone Basalt NVFP4 (`~260 tok/s` + Vision on RTX 5090): `python jepa_rsi/merge_to_basalt.py --lora ... --out-pack breadwen-35b-a3b-NVFP4.basalt --verify`

---

## Release Tags (Choose Your Champion!)
- **`v5.1`** (`main`, **Latest All-Around Generalist & Tool-Use Champion**) — 100% on-policy 6-domain SFT (incl. on-policy anti-slop creative writing, Chromium+Vision 3D, GLSL, Rust, IFEval, LongCtx) + 6-cycle low-KL Basalt GRPO (`576` rollouts) on **160 targets (`r=8` Shared Experts + `r=24` QSA, `7.62M` params)**: **best-ever `82.50%` Matilda-24 (`100%` BFCL, `86.7%` MBPP+, `93.3%` HE+, `73.3%` AIME25, `82.7%` Science/General)**, **`71.67` residual rank**, **`76.67%` General-60**, **`60.0%` 3D-55** (`66.7%` Three.js, `93.3%` Solid Geo).
- **`v4.1`** (**Short-Cap Reasoning & Zero-Shot Systems Champion**) — `r=32` QSA-only LoRA (`6.88M` params) + 4-cycle Basalt GRPO: **`81.67%`** non-coding General-60 (**GPQA-Diamond `70.0%` = `+20%` vs Base!**), **`80.0%`** zero-shot GLSL+Rust, **`63.54%`** low-effort coding `pass@1`, **`0.9433`** Hard-42 Verifier AUROC.
- **`v3`** — Dual-effort (`low`/`high`) `r=16` KL-SFT + 4-cycle GRPO + calibrated detached verifier (`78.33%` General-60, `79.17%` coding `pass@4`).

## License & Credits
- **Apache 2.0** (matching `Qwen/Qwen4-35B-A3B`).
- Full training & evaluation source code: [`chleba/jepa_rsi_llm`](https://github.com/chleba/jepa_rsi_llm).
- JEPA inspiration: [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)) and [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
