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
- single-gpu
- rtx5090
- reasoning
- coding
---

# Breadwen4-35B-A3B (`v3` — Dual-Effort Verifiable RSI + Contrastive Latent JEPA)

**`breadwen4-35b-a3b`** is a single-RTX-5090 post-trained adaptation of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE + 20B Layer-2 PLE n-gram table, 3B active parameters) trained with **KL-Anchored Dual-Effort Verified SFT**, **Stabilized Gradient-Accumulated GRPO**, and **Detached Contrastive Tangent-Bundle Latent Reranking**.

> **Zero benchmaxing verified:** Trained strictly on verifiable Python coding + Olympiad math, yet improved **PhD-level science (`GPQA-Diamond +10.0%`)** and **14-discipline reasoning (`MMLU-Pro +5.0%`)** on a strictly held-out non-coding evaluation suite — while its detached Latent Verifier achieved **`0.8609` zero-shot AUROC** on completely unseen non-coding/non-math disciplines!

---

## Included Artifacts (~23 MB Total)

1. **`adapter_model.safetensors` (`14 MB`) + `adapter_config.json`** — Rank-16 BF16/FP32 PEFT LoRA (`lora_alpha=32`, 3.44M params) targeting Qwen4's 10 Qwen Sparse Attention layers (`layers.{3,7,11,...,39}.self_attn.{q,k,v,o}_proj`). Merges losslessly into BF16 safetensors (`jepa_rsi/merge_safetensors.py`) or bit-exact into Basalt NVFP4 packs (`jepa_rsi/merge_to_basalt.py`) with **0% runtime overhead**.
2. **`contrastive_jepa_verifier.pt` (`9.2 MB`)** — Detached (`sg(z_b)`) `ContrastiveBlockTangentPredictor` + `LatentTrajectoryVerifier` with 5-fold cross-validated `reranker_weights` for zero-execution Best-of-N trajectory reranking.
3. **`code/` & `results/`** — Reference loader, JEPA modules, evaluator, and full archived JSON evaluation records.

---

## Verified Held-Out Results (`breadwen4-35b-a3b` v3 Cycle 4 vs. Base `Qwen4-35B-A3B`)

### 1. Strictly Held-Out Non-Coding General Intelligence (`n=60`, **0% Training Exposure**, greedy `n=1`)
| Benchmark | Base `Qwen4-35B-A3B` | **`breadwen4-35b-a3b` (v3)** | Delta |
| :--- | :---: | :---: | :---: |
| **GPQA-Diamond** *(PhD Physics/Chem/Bio, `n=20`)* | `50.0%` (`10/20`) | **`60.0%`** (`12/20`) | **`+10.0%`** |
| **MMLU-Pro** *(14 disciplines, 10-option, `n=20`)* | `75.0%` (`15/20`) | **`80.0%`** (`16/20`) | **`+5.0%`** |
| **BBH Logic** *(deduction/causality, `n=20`)* | `100.0%` (`20/20`) | `95.0%` (`19/20`) | `−5.0%` |
| **ALL 60 GENERAL TASKS** | `75.00%` | **`78.33%`** | **`+3.33%`** *(−7.1% faster)* |
| **Zero-Shot Verifier / Tangent AUROC** | `0.300` *(untrained)* / — | **`0.8609` / `0.6154`** | **Cross-domain transfer** |

### 2. High-Effort Hard Reasoning (`n=42`, `reasoning_effort="high"`, `2048` tok, greedy `n=1`)
| Benchmark | Base `Qwen4-35B-A3B` | **`breadwen4-35b-a3b` (v3)** | Delta |
| :--- | :---: | :---: | :---: |
| **LiveCodeBench v6** (`n=18`) | `44.4%` (`8/18`) | **`50.0%`** (`9/18`) | **`+5.6%`** |
| **MATH-500 Levels 4–5** (`n=20`) | `85.0%` (`17/20`) | **`85.0%`** (`17/20`) | `0.0%` |
| **ALL 42 HARD TASKS** *(incl. 4 AIME25)* | `59.52%` | **`61.90%`** | **`+2.38%`** (`ver AUROC 0.887`, `tan AUROC 0.870`) |

### 3. Apples-to-Apples Low-Effort Coding (`n=24`, `reasoning_effort="low"`, `640` tok, `n=4`)
| Model | Raw `pass@1` | Zero-Exec `latent_bo4@1` | `pass@4` | HumanEval+ `p1 / p4` | MBPP+ `p1 / p4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen4-35B-A3B` | `47.92%` | — | `58.33%` | `95.8% / 100%` | `36.5% / 53.8%` |
| **`breadwen4-35b-a3b` (v3)** | **`60.42%`** (`+12.5%`) | **`75.00%`** (`+27.1%`) | **`79.17%`** (`+20.8%`) | **`91.7% / 100%`** | `61.5% /` **`92.3%`** |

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
# Pin a specific version with revision="v3", or omit for latest main:
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora")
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
Only needed if fitting Qwen4-35B-A3B into a single 32 GiB GPU (`20.73 GiB` VRAM base):
```python
from peft import PeftModel
from code.qwen4_loader import load_qwen4_gptq_int4, format_qwen4_chat_prompt, decode_qwen4_completion

model, tokenizer = load_qwen4_gptq_int4("path/to/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora")
model.eval()

prompt = format_qwen4_chat_prompt("You are an expert reasoner.", "Prove sqrt(2) is irrational.", reasoning_effort="high")
ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
out = model.generate(ids, max_new_tokens=1024, temperature=0.6, do_sample=True)
print(decode_qwen4_completion(tokenizer, out[0, ids.shape[1]:].tolist()))
```

### Option 3 — Zero-Overhead Merge (BF16 Safetensors or Basalt NVFP4)
Merge `W + 2 * B @ A` into a standalone model with **0% runtime overhead** using [jepa_rsi_llm](https://github.com/chleba/jepa_rsi_llm):
- Full BF16/GPTQ safetensors: `python jepa_rsi/merge_safetensors.py --lora ... --out-dir ...`
- Basalt NVFP4 (~260 tok/s on RTX 5090): `python jepa_rsi/merge_to_basalt.py --lora ... --out-pack breadwen4-35b-a3b-NVFP4.basalt --verify`

---

## Release Tags
- **`v4.1`** *(latest)* — `r=32` QSA LoRA (`27 MB`) + Basalt-accelerated on-policy GRPO (`384` rollouts in `38 min`) + 4-pillar 3D Intelligence + `v4` `INTACT-JEPA` (`intact_reasoning_jepa.pt`): **`81.67%`** non-coding General (**GPQA-Diamond `70.0%` = `+20%` over Base!**, MMLU-Pro `80%`, BBH `95%`), **`63.54%`** coding `pass@1`, **`40.0%`** unseen 3D graphics/robotics code (`4×` Base), **`66.7%`** Node-verified Three.js (`+13.3%`), **`0.9433`** Hard-42 Verifier AUROC.
- **`v3`** — Dual-effort (`low`/`high`) `r=16` KL-SFT + 4-cycle GRPO + calibrated detached verifier (`+10%` GPQA-Diamond, `+5%` MMLU-Pro, `+5.6%` LCB v6 `high`, `79.17%` coding `pass@4`).

## License & Credits
- **Apache 2.0** (matching `Qwen/Qwen4-35B-A3B`).
- JEPA inspiration: [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)) and [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
