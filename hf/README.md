---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- qwen4
- qwen4_moe
- lora
- jepa
- grpo
- verifiable-rl
- latent-reranking
- single-gpu
- rtx5090
- coding
---

# Qwen4-35B-A3B — Latent JEPA Contrastive Tangent Reranker + Verifiable SFT/GRPO LoRA (Single RTX 5090)

This repository ships two lightweight (~23.2 MB total) post-training artifacts trained on **1× NVIDIA GeForce RTX 5090 (32 GiB VRAM, 62 GiB RAM)** for **`Qwen/Qwen4-35B-A3B`** (55B total params: 35B MoE + 20B Layer-2 PLE n-gram table, 3B active):

1. **`adapter_model.safetensors` (`14 MB`)** — PEFT LoRA (`r=16`, `lora_alpha=32`, 3.44M trainable params) targeting **only** the 10 Qwen Sparse Attention layers (`layers.{3,7,11,...,39}.self_attn.{q,k,v,o}_proj`), trained via domain-balanced **KL-anchored Verified SFT** followed by **Stabilized Gradient-Accumulated GRPO** against deterministic Python/math sandboxes.
2. **`contrastive_jepa_verifier.pt` (`9.2 MB`)** — A detached (`sg(z_b)`) **`ContrastiveBlockTangentPredictor`** (adapted from [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa)) + **`LatentTrajectoryVerifier`** attached at Qwen4's 10 Sparse Attention exits (`layers 3, 7, ..., 39`). Scores candidate `<think>` trajectories **purely from hidden-state geometry (zero code execution)** for Best-of-N reranking and rollout pruning.

---

## Key Empirical Findings (Zero Hype)

All evaluations below were run at **`reasoning_effort="low"`, `max_new_tokens=640`, `temperature=0.6`, `n=4` samples/task** on held-out unseen tasks (`tasks_val.jsonl`, zero overlap with training):

### 24-Task Held-Out Ablation & Progression (Exact Same 24 Unseen Tasks × 4 Samples)

| Checkpoint | Raw `pass@1` | Zero-Exec `latent_bo4@1` | `pass@4` | Verifier AUROC | Tangent Margin AUROC | HumanEval+ `p1/p4` | MBPP+ `p1/p4` | LCB `p1/p4` | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen4-35B-A3B`** | `47.92%` | — | `58.33%` | `0.730` *(untrained)* | — | `95.8% / 100%` | `36.5% / 53.8%` | `20% / 20%` | `1,734s` |
| **v1 Cycle 5 (unanchored JEPA `gate`)** | `39.58%` (`−8.3%`) | — | `58.33%` | `0.769` | — | `50.0% / 100%` | `44.2% / 53.8%` | `15% / 20%` | `2,156s` |
| **v1 Cycle 5 LoRA-only (`--zero-gate`)** | `48.96%` (`+1.0%`) | — | `62.50%` | `0.694` | — | `91.7% / 100%` | `40.4% / 61.5%` | `20% / 20%` | `1,802s` |
| **v2 Stage 0.5 (KL-SFT + Contrastive JEPA)** | **`60.42%`** (`+12.5%`) | `66.67%` | **`75.00%`** (`+16.7%`) | **`0.9152`** | `0.7087` | `87.5% / 100%` | **`63.5% / 84.6%`** | `20% / 20%` | `1,746s` |
| **v2 Stage 1 Cycle 4 (This Release)** | **`65.62%`** (**`+17.7%`**) | **`75.00%`** (**`+27.1%`**) | **`75.00%`** (**`+16.7%`**) | **`0.9129`** | **`0.8846`** | `87.5% / 100%` | **`73.1% / 84.6%`** | `20% / 20%` | **`1,551s` (−10.6%)** |

### Full 104-Task Held-Out Confirmation (57 MBPP+, 25 HumanEval+, 18 LCB v6, 4 AIME 2025)

<!-- FULL_104_RESULTS_START -->
```text
Tasks evaluated : 104 (n_samples=4, total=416 rollouts each)
BASE   : pass@1= 53.61% | pass@4= 67.31% | time=7495s
V2_C4  : pass@1= 65.87% | bo4_ver= 72.12% | bo4_dual= 70.19% | pass@4= 77.88% | time=6212s
DELTA  : pass@1=+12.26% | bo4_dual_vs_base_p1=+16.58% | pass@4=+10.57%
RERANK : verifier_auroc=0.8567 | tangent_margin_auroc=0.77 | eff_rank_z9=53.54 | sigreg=2.2032

=== PER-BENCHMARK BREAKDOWN ===
  aime25     (n= 4) | pass@1:   0.0% ->   0.0% ( +0.0%) | bo4_dual:   0.0% | pass@4:   0.0% ->   0.0% ( +0.0%)
  humaneval  (n=25) | pass@1:  86.0% ->  90.0% ( +4.0%) | bo4_dual: 100.0% | pass@4:  92.0% -> 100.0% ( +8.0%)
  lcb        (n=18) | pass@1:  45.8% ->  40.3% ( -5.6%) | bo4_dual:  44.4% | pass@4:  50.0% ->  50.0% ( +0.0%)
  mbpp       (n=57) | pass@1:  45.6% ->  68.0% (+22.4%) | bo4_dual:  70.2% | pass@4:  66.7% ->  82.5% (+15.8%)

=== PAIRED TASK SIGNIFICANCE (104 tasks) ===
  Pass-count delta : improved=34, regressed=13, tied=57 (two-sided sign-test p=0.003088)
  pass@4 flips     : newly_solved=13, lost=2 (two-sided McNemar exact p=0.007385)
```
<!-- FULL_104_RESULTS_END -->

---

## What Worked — And What Didn't (Honest Ablation Notes)

1. **Direct residual-stream JEPA gate injection HURT when unanchored (`v1`):** Letting `verifier_bce` backprop into a residual `gate` on zero-variance (`var=0`) RL steps without a KL/LM anchor bent hidden states to make classification easier while crashing HumanEval+ (`95.8% → 50.0%`) and bloating output length `+24%`. Zeroing `gate` immediately recovered HumanEval+ to `91.7%` and beat base (`48.96% p@1 / 62.50% p@4`).
2. **Strict `sg(z_b)` + Contrastive Tangent-Bundle Reranking (`v2`, inspired by `open_solved_jepa`) WORKED:**
   - Decoupling the detached **problem locus** $e_{\text{locus}}$ (block-0 prompt mean latent) from a bias-free odd-symmetric **pass/fail polarity fiber** $p \in \{+1, -1\}$ predicts $\hat{m}_b(\mathrm{sg}(z_b), e_{\text{locus}}, p) = m_{\text{base}} + p \cdot m_{\text{contrast}}$ across Qwen4's 9 Sparse Attention block transitions.
   - Scoring unseen trajectories purely by geometric cosine margin $\cos(\Delta z_b, \hat{m}_b(+1)) - \cos(\Delta z_b, \hat{m}_b(-1))$ reached **`0.8846` held-out AUROC** (no classifier head!).
   - Combined with the detached block-9 verifier (`0.9129` AUROC), zero-execution Best-of-4 reranking recovered **100% of the `pass@4` oracle ceiling (`75.00%`, 6/6 mixed held-out tasks)**.
3. **Training stack attribution:**
   - **KL-anchored Verified SFT** (`kl_coef=0.05`, 120 steps × 4 accum on 505 100%-sandbox-verified RFT + canonical traces) drove `+12.5% pass@1` and `+16.7% pass@4`.
   - **Stabilized Balanced GRPO** (only 5 gradient-accumulated LoRA updates, `kl_coef=0.08`, `lr=1e-5`, `+0.05` non-truncation format shaping) added another `+5.2% pass@1` while making completions **10.6% faster/shorter**.

---

## Honest Limitations

- **Token-budget & reasoning-effort regime:** Benchmarks above use `reasoning_effort="low"` and `max_new_tokens=640`. A major portion of the MBPP+ `pass@1` jump comes from eliminating `<think>` budget truncation and tightening function-signature adherence under concise budgets; behavior at `reasoning_effort="xhigh"` (4k–16k tokens) has not been evaluated.
- **Hard contest coding & Olympiad math:** LiveCodeBench v6 remained flat at `20%` on the 24-task slice (only 18 LCB examples were in the v2 verified SFT mix). Lifting hard contest coding and AIME25 requires verified high-effort/teacher-distilled traces (`--extra-distill-jsonl`).
- **Base quantization:** Trained against `Qwen4-35B-A3B` W4A16 group-128 routed experts (with unquantized BF16 attention/GDN/HC and FP8 PLE). Because all 40 LoRA layers are pure BF16 attention projections, the LoRA adapter transfers directly to BF16 / NVFP4 / FP8 / GGUF quantizations of `Qwen/Qwen4-35B-A3B` (via PEFT runtime loading or BF16 merge + re-quantization).

---

## Quick Usage

### 1. Loading the 10-Layer QSA LoRA with PEFT

```python
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForCausalLM

base_model_id = "Qwen/Qwen4-35B-A3B"  # or your local Qwen4-35B-A3B checkpoint
adapter_id = "<YOUR_HF_USER>/qwen4-35b-a3b-jepa-rsi-v2"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
model = Qwen4MoeForCausalLM.from_pretrained(base_model_id, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id)
```

### 2. Zero-Execution Latent Best-of-N Reranking (`contrastive_jepa_verifier.pt`)

See the bundled `qwen4_block_jepa.py` and `qwen4_loader.py` for attaching `Qwen4BlockJepaController` (capture-only, `inject=False`) at `BLOCK_EXIT_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)` and scoring candidate rollouts with `ContrastiveBlockTangentPredictor.score_trajectory(...)` + `LatentTrajectoryVerifier`.

---

## Training Hardware & Efficiency

- **Single RTX 5090 (32 GiB VRAM) + 62 GiB host RAM:**
  - Custom Triton W4A16 frozen-expert autograd (`7.8–9.4 µs` dequant, `0` extra saved activation bytes) → **20.73 GiB** base VRAM + **19.07 GiB** CPU FP8 PLE table.
  - Peak VRAM: **25.86 GiB** (KL-SFT), **23.29 GiB** (Stage 1 GRPO + online Contrastive JEPA).
  - Total v2 wall-time (SFT + 800-step Contrastive JEPA + 4 RSI cycles + evals): **~3.4 hours**.

## Acknowledgements & License

- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- Tangent-bundle JEPA inspiration (`sg(z)`, orthogonal locus + odd-symmetric polarity fiber, `tangent_hybrid_loss`, `effective_rank`): [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
- Adapter weights & training code released under **Apache 2.0**.
