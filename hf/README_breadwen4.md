---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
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
- single-gpu
- rtx5090
- reasoning
- coding
---

# Breadwen4-35B-A3B (`v4.1` — `r=32` QSA LoRA + Basalt-Accelerated GRPO + 3D Intelligence + `INTACT-JEPA`)

**`breadwen4-35b-a3b`** is a single-RTX-5090 (32 GiB VRAM) post-trained adaptation of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE + 20B Layer-2 PLE n-gram table, 3B active parameters) trained with **Domain-Balanced KL-Anchored Verified SFT**, **Basalt-Accelerated On-Policy Dual-Effort GRPO** (`384` rollouts across `96` tasks in `38 min`), **4-Pillar Verifiable 3D Spatial/Graphics/Three.js Training**, and **Detached Mid-Layer `INTACT-JEPA` Reasoning-Step & Early-Prefix Verification**.

> **Zero benchmaxing verified:** Trained strictly on verifiable Coding + Olympiad Math + 3D Geometry/Graphics/Three.js + concise self-repair — yet achieved a **new record `81.67%` (`+6.67%` over Base)** on strictly held-out non-coding general intelligence, including **`+20.0%` on PhD-level science (`GPQA-Diamond: 50% → 70%`)** and **`+5.0%` on 14-discipline `MMLU-Pro` (`75% → 80%`)**, while **quadrupling unseen 3D graphics/robotics coding (`10% → 40%`)** and lifting **Node.js-verified Three.js scene graphs (`53.3% → 66.7%`)**!

---

## Included Artifacts (`v4.1` Bundle, ~82 MB Total)

1. **`adapter_model.safetensors` (`27 MB`) + `adapter_config.json`** — Rank-32 BF16/FP32 PEFT LoRA (`lora_alpha=64`, `6.88M` params) targeting ONLY Qwen4's **10 native-BF16 Sparse Attention (QSA) layers** (`layers.{3,7,11,...,39}.self_attn.{q,k,v,o}_proj`). Precision-agnostic: loads directly onto full BF16 `Qwen/Qwen4-35B-A3B`, GPTQ-Int4 (32 GiB single-GPU), or merges losslessly into BF16 safetensors / bit-exact into Basalt NVFP4 packs with **0% runtime overhead**.
2. **`intact_reasoning_jepa.pt` (`46 MB`)** — Detached (`sg(z)`) `MidLayerInvariantVerifier` (pooling Qwen4's semantic peak at `Blocks 4–6` / Layers `19, 23, 27` with Epps-Pulley `SIGReg`) + `IntactReasoningOperator` (4-slot dual-intent reasoning-step & self-repair world model, [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) inspired) + 1-turn repairability head. Supports **Guarded-A early-prefix pruning (`−37.2%` tokens, `−44.6%` wall-time)**.
3. **`contrastive_jepa_verifier.pt` (`9.2 MB`)** — Detached Block-9 `ContrastiveBlockTangentPredictor` + `LatentTrajectoryVerifier` with 5-fold CV `reranker_weights` (`0.9433` AUROC on Hard-42!).
4. **`code/`, `results/`, & `release_manifest.json`** — Reference loader, JEPA modules, Guarded-A inference script, and full archived JSON evaluation records across all 4 suites.

---

## Verified 4-Suite Held-Out Results (`breadwen4-35b-a3b` `v4.1` vs. `v3` vs. Base)

### 1. Strictly Held-Out Non-Coding General Intelligence (`n=60`, **0% Training Exposure**, greedy `n=1`)
| Benchmark | Base `Qwen4-35B-A3B` | `breadwen4 v3` | **`breadwen4 v4.1`** | Delta vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **GPQA-Diamond** *(PhD Physics/Chem/Bio, `n=20`)* | `50.0%` (`10/20`) | `60.0%` (`12/20`) | **`70.0%`** (`14/20`) | **`+20.0%`** |
| **MMLU-Pro** *(14 disciplines, 10-option, `n=20`)* | `75.0%` (`15/20`) | **`80.0%`** (`16/20`) | **`80.0%`** (`16/20`) | **`+5.0%`** |
| **BBH Logic** *(deduction/causality, `n=20`)* | `100.0%` (`20/20`) | `95.0%` (`19/20`) | **`95.0%`** (`19/20`) | `−5.0%` |
| **ALL 60 GENERAL TASKS** | `75.00%` | `78.33%` | **`81.67%`** | **`+6.67%`** *(Zero-shot Verifier AUROC `0.853`)* |

### 2. Strictly Held-Out 4-Pillar 3D Intelligence Benchmark (`n=55`, Basalt NVFP4 `260 tok/s`, greedy `n=1`)
| 3D Pillar (`0%` Train Overlap) | Base `Qwen4-35B-A3B` | `breadwen4 v3` | **`breadwen4 v4.1`** | Delta vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **`3d_graphics_robotics_code`** *(10 unseen algorithms)* | `10.0%` (`1/10`) | `20.0%` (`2/10`) | **`40.0%`** (`4/10`) | **`+30.0%` (`4×` Base!)** |
| **`3d_threejs_verified`** *(Node.js executed scene graphs, `n=15`)* | `53.3%` (`8/15`) | `53.3%` (`8/15`) | **`66.7%`** (`10/15`) | **`+13.3%`** |
| `3d_solid_geometry` (`n=15`, SymPy exact) | `93.3%` (`14/15`) | `86.7%` (`13/15`) | `73.3%` (`11/15`) | `−20.0%` |
| `3d_spatial_rotation` (`n=15`, `SO(3)` chains) | `66.7%` (`10/15`) | `46.7%` (`7/15`) | `33.3%` (`5/15`) | `−33.3%` *(8/10 hit token cap)* |

### 3. Apples-to-Apples Low-Effort Coding (`n=24`, `reasoning_effort="low"`, `640` tok, `n=4`)
| Model | Raw `pass@1` | Zero-Exec `bo4@1` | `pass@4` | HumanEval+ `p1 / p4` | MBPP+ `p1 / p4` | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen4-35B-A3B` | `47.92%` | — | `58.33%` | `95.8% / 100%` | `36.5% / 53.8%` | `1,734s` |
| `breadwen4 v3` | `60.42%` | **`75.00%`** | **`79.17%`** | **`91.7% / 100%`** | `61.5% / 92.3%` | `1,744s` |
| **`breadwen4 v4.1`** | **`63.54%`** (`+15.6%`) | `66.67%` | `75.00%` | **`91.7% / 100%`** | **`67.3%`** `/ 84.6%` | **`1,605s`** *(−8% faster)* |

### 4. High-Effort Hard Reasoning (`n=42`, `2048` tok, greedy `n=1`) & `INTACT-JEPA` Cross-Domain Transfer
- **Hard-42 (`v4.1`):** MATH-500 L4–5 **`85.0%`** (`17/20`), LiveCodeBench v6 `38.9%` (`7/18`), **Latent Verifier AUROC = `0.9433`** (new record, vs. `v3` `0.8870`!).
- **Zero-Shot `Code+Math → 3D` Transfer (`intact_reasoning_jepa.pt`, trained with ZERO 3D examples):** **`0.8325`** AUROC at 100% `<think>`, **`0.8183`** at 50%, **`0.8112`** at just **25% `<think>`**; Goal-Intent F1 **`+0.304`** over majority; 1-turn repairability AUROC **`0.7507`**.
- **Guarded-A Early-Prefix Pruning (`code/guarded_a_inference.py`):** Lifts raw `pass@1` **`+6.25%`** with **`−37.2%` fewer tokens** and **`−44.6%` faster wall-time** (zero code execution).

---

## Quick Usage

> **Precision-agnostic adapter:** This LoRA targets only Qwen4's **10 native-BF16 Sparse Attention (QSA) layers** (`layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj`). It works identically on **full BF16 `Qwen/Qwen4-35B-A3B`**, on **GPTQ-Int4** (single-GPU 32 GiB), and merged losslessly into **Basalt NVFP4** (`jepa_rsi/merge_to_basalt.py`).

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
# Omit revision for latest (`v4.1`), or pin revision="v4.1" / revision="v3":
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v4.1")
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

### Option 2 — Single-GPU 32 GiB RTX 5090 (GPTQ-Int4 Routed Experts + BF16 QSA)
```python
from peft import PeftModel
from code.qwen4_loader import load_qwen4_gptq_int4, format_qwen4_chat_prompt, decode_qwen4_completion

model, tokenizer = load_qwen4_gptq_int4("path/to/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v4.1")
model.eval()

prompt = format_qwen4_chat_prompt("You are an expert reasoner.", "Prove sqrt(2) is irrational.", reasoning_effort="high")
ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
out = model.generate(ids, max_new_tokens=1024, temperature=0.6, do_sample=True)
print(decode_qwen4_completion(tokenizer, out[0, ids.shape[1]:].tolist()))
```

### Option 3 — Zero-Overhead Merge (BF16 Safetensors or Basalt NVFP4)
Merge `W + 2 * B @ A` into a standalone model with **0% runtime overhead** using [jepa_rsi_llm](https://github.com/chleba/jepa_rsi_llm):
- Full BF16/GPTQ safetensors: `python jepa_rsi/merge_safetensors.py --lora ... --out-dir ...`
- Basalt NVFP4 (~260 tok/s on RTX 5090): `python jepa_rsi/merge_to_basalt.py --lora ... --out-pack breadwen4-35b-a3b-v4_1-NVFP4.basalt --verify`

---

## Release Tags
- **`v4.1`** (`main`) — `r=32` QSA LoRA (`27 MB`) + Basalt-accelerated on-policy GRPO (`384` rollouts in `38 min`) + 4-pillar 3D Intelligence + `intact_reasoning_jepa.pt`: **`81.67%`** non-coding General (**GPQA-Diamond `70.0%` = `+20%` vs Base!**), **`63.54%`** coding `pass@1`, **`40.0%`** unseen 3D graphics/robotics code (`4×` Base), **`66.7%`** Node-verified Three.js (`+13.3%`), **`0.9433`** Hard-42 Verifier AUROC.
- **`v3`** — Dual-effort (`low`/`high`) `r=16` KL-SFT + 4-cycle GRPO + calibrated detached verifier (`+10%` GPQA-Diamond, `+5%` MMLU-Pro, `+5.6%` LCB v6 `high`, `79.17%` coding `pass@4`).

## License & Credits
- **Apache 2.0** (matching `Qwen/Qwen4-35B-A3B`).
- JEPA inspiration: [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)) and [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
