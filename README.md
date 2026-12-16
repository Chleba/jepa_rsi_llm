# Latent JEPA + Verifiable RSI (`jepa_rsi` / `breadwen4-35b-a3b`)

> **Hugging Face Weights:** [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) (tagged **`v3`**, ~23 MB precision-agnostic BF16 QSA LoRA + calibrated JEPA reranker) · Profile: [`huggingface.co/chleba`](https://huggingface.co/chleba)

**Single-RTX-5090 (32 GiB VRAM) post-training of `Qwen4-35B-A3B` (55B total params: 35B MoE + 20B Layer-2 PLE n-gram table, 3B active) using KL-Anchored Verified SFT, Stabilized GRPO, and `open_solved_jepa` / `INTACT-JEPA` Contrastive Latent Reasoning.**

- **Confirmed across 104 unseen held-out tasks (832 rollouts):**
  - Raw `pass@1`: **`53.61% → 65.87%` (`+12.26%`, two-sided sign-test `p = 0.0031`)**
  - Raw `pass@4`: **`67.31% → 77.88%` (`+10.57%`, `13` newly solved vs. `2` lost, exact McNemar `p = 0.0074`)**
  - Zero-execution latent Best-of-4 reranking (`latent_bo4@1`): **`72.12%` (`+18.51%` vs. Base `pass@1`, `0.857` verifier AUROC, `0.770` pure 9-block tangent cosine AUROC)**
  - Generation speed: **−17.1% faster** (`7,495s → 6,212s`, cleaner concise `<think>` traces)
- **Peak VRAM:** `20.73 GiB` base (Triton W4A16 frozen-expert autograd with `0` extra activation VRAM + `19.07 GiB` CPU FP8 PLE table), `< 26 GiB` peak training VRAM on **1× RTX 5090**.
- **Release footprint:** Only **23.2 MB** total (`14 MB` 10-layer QSA LoRA + `9.2 MB` Contrastive Tangent JEPA & Verifier).

---

## 1. Confirmed Full 104-Task Held-Out Results

Evaluated across all `104` unseen validation tasks (`tasks_val.jsonl`, zero overlap with training) at identical settings (`reasoning_effort="low"`, `max_new_tokens=640`, `temperature=0.6`, `n=4` samples/task = 416 rollouts per model):

| Benchmark | Tasks | Base `pass@1` | **v2 Cycle 4 `pass@1`** | Δ `pass@1` | Zero-Exec `bo4_dual` | Base `pass@4` | **v2 Cycle 4 `pass@4`** | Δ `pass@4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HumanEval+** | 25 | `86.0%` | **`90.0%`** | **`+4.0%`** | **`100.0%`** | `92.0%` | **`100.0%`** | **`+8.0%`** *(25/25)* |
| **MBPP+** | 57 | `45.6%` | **`68.0%`** | **`+22.4%`** | **`70.2%`** | `66.7%` | **`82.5%`** | **`+15.8%`** |
| **LiveCodeBench v6** | 18 | `45.8%` | `40.3%` | `−5.6%` | `44.4%` | `50.0%` | `50.0%` | `0.0%` |
| **AIME 2025** | 4 | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **ALL 104 TASKS** | **104** | **`53.61%`** | **`65.87%`** | **`+12.26%`** | **`70.19%`** *(ver-only: **`72.12%`**)* | **`67.31%`** | **`77.88%`** | **`+10.57%`** |

- **Paired significance:** `34` tasks improved vs. `13` regressed (`57` tied), two-sided sign-test **`p = 0.003088`**; `pass@4` flips: **`13` newly solved vs. `2` lost**, exact McNemar **`p = 0.007385`**.
- **Mixed-task zero-execution reranking (`30` mixed tasks where random `pass@1 = 58.3%`):** detached block-9 verifier hit **`24/30` (`80.0%`)**, dual tangent+verifier hit **`22/30` (`73.3%`, `100.0%` on HumanEval+)**.

---

## 2. Ablation Progression (24-Task Slice — Including Our Honest v1 Failure)

| Checkpoint (Exact Same 24 Unseen Tasks × 4 Samples) | Raw `pass@1` | Zero-Exec `bo4@1` | `pass@4` | Verifier AUROC | Tangent AUROC | HumanEval+ `p1/p4` | MBPP+ `p1/p4` | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen4-35B-A3B`** | `47.92%` | — | `58.33%` | `0.730` *(rand)* | — | `95.8% / 100%` | `36.5% / 53.8%` | `1,734s` |
| **v1 Cycle 5 (unanchored residual `gate`)** | `39.58%` (`−8.3%`) | — | `58.33%` | `0.769` | — | `50.0% / 100%` | `44.2% / 53.8%` | `2,156s` |
| **v1 Cycle 5 LoRA-only (`--zero-gate`)** | `48.96%` (`+1.0%`) | — | `62.50%` | `0.694` | — | `91.7% / 100%` | `40.4% / 61.5%` | `1,802s` |
| **v2 Stage 0.5 (KL-SFT + Contrastive JEPA)** | `60.42%` (`+12.5%`) | `66.67%` | `75.00%` (`+16.7%`) | `0.9152` | `0.7087` | `87.5% / 100%` | `63.5% / 84.6%` | `1,746s` |
| **v2 Stage 1 Cycle 4 (Winner — `low` coding)** | **`65.62%`** (`+17.7%`) | **`75.00%`** (`+27.1%`) | `75.00%` (`+16.7%`) | **`0.9129`** | **`0.8846`** | `87.5% / 100%` | **`73.1% / 84.6%`** | **`1,551s`** |
| **v3 Stage 1 Cycle 4 (Dual-Effort + General)** | `60.42%` (`+12.5%`) | **`75.00%`** (`+27.1%`) | **`79.17%`** (`+20.8%`) | `0.8902` | `0.8730` | **`91.7% / 100%`** | `61.5% /` **`92.3%`** | `1,744s` |

### 2b. Tier 1 (`v3 Cycle 4`) Anti-Benchmaxing & High-Effort Generalization Results

| Held-Out Suite (Zero Training Exposure for General Suite!) | Base Qwen4 | **v3 Cycle 4** | Delta | Latent Verifier / Tangent AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Coding General Suite (`n=60`, greedy `n=1`)** | `75.00%` | **`78.33%`** | **`+3.33%`** *(−7.1% faster)* | **`0.8609` / `0.6154`** *(100% zero-shot!)* |
| &nbsp;&nbsp;↳ **GPQA-Diamond** *(PhD Physics/Chem/Bio, `n=20`)* | `50.0%` | **`60.0%`** | **`+10.0%`** | — |
| &nbsp;&nbsp;↳ **MMLU-Pro** *(14 disciplines, 10-option, `n=20`)* | `75.0%` | **`80.0%`** | **`+5.0%`** | — |
| &nbsp;&nbsp;↳ **BBH Logic** *(deduction/causality, `n=20`)* | `100.0%` | `95.0%` | `−5.0%` | — |
| **High-Effort Hard Suite (`n=42`, `2048` tok, greedy `n=1`)** | `59.52%` | **`61.90%`** | **`+2.38%`** | **`0.8870` / `0.8702`** |
| &nbsp;&nbsp;↳ **LiveCodeBench v6** (`n=18`, `high`) | `44.4%` | **`50.0%`** | **`+5.6%`** *(fixed v2 dip!)* | — |
| &nbsp;&nbsp;↳ **MATH-500 Levels 4–5** (`n=20`, `high`) | `85.0%` | **`85.0%`** | `0.0%` | — |

**Key lesson:** Direct unanchored residual-stream JEPA gate injection (`v1`) hurt generation because `verifier_bce` leaked gradients through `predictor.gate` on `var=0` tasks without KL anchoring. Switching to [`open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa)'s **`sg(z_b)`** discipline + **orthogonal problem-locus & odd-symmetric pass/fail polarity fiber** eliminated residual corruption and turned JEPA into a high-precision geometric reranker.

---

## 3. Architecture Overview

```mermaid
flowchart LR
    subgraph Backbone["Frozen Qwen4-35B-A3B Backbone (1x RTX 5090)"]
        PLE["Layer-2 PLE 10M-row FP8 Table (19.07 GiB CPU RAM)"] --> L["40 Layers: 30 GDN + 10 QSA (W4A16 Triton Experts: 15.47 GiB VRAM)"]
        LoRA["10-Layer QSA BF16 LoRA (r=16, alpha=32, 3.44M params)"] --> L
    end

    L -- "sg(z_0..z_9) at layers 3,7,...,39 (0 backbone grad)" --> Tan["ContrastiveBlockTangentPredictor (open_solved_jepa locus + odd polarity fiber)"]
    L -- "sg(z_9) pooled <think>" --> Ver["LatentTrajectoryVerifier (Block-9 MLP)"]
    Tan --> Prune["Dual Latent Pruning (M=8 -> K=4) & Test-Time Best-of-4"]
    Ver --> Prune
    Prune --> Sandbox["Deterministic Python/Math Sandbox (r in {0, 1})"]
    Sandbox --> GRPO["Stabilized Gradient-Accumulated GRPO (kl_coef=0.08, lr=1e-5)"]
    GRPO --> LoRA
```

---

## 4. Repository Layout

```text
jepa_rsi/
├── README.md                 # This overview
├── AGENTS.md                 # Agent/developer session handoff & local paths
├── REPORT.md                 # Full step-by-step engineering log, bugs, ablations & Basalt merge analysis
├── ROADMAP.md                # Tier 0–3 + v4 roadmap
├── requirements.txt          # Portable Python dependencies (after CUDA PyTorch)
├── LICENSE                   # Apache 2.0
├── scripts/
│   ├── setup_env.sh          # One-command fresh-machine venv + FLA + native causal-conv1d bootstrap
│   └── run_v3_pipeline.sh    # Portable end-to-end v3 train, calibrate, eval, merge & HF upload pipeline
├── jepa_rsi/                 # Core Python package + runnable bash pipelines
│   ├── qwen4_loader.py       # Streaming W4A16 Triton loader + CPU FP8 PLE + QSA LoRA + Qwen4 ChatML/<think>
│   ├── qwen4_block_jepa.py   # BlockLatentDeltaPredictor (v1), ContrastiveBlockTangentPredictor (v2/v3), losses
│   ├── preflight.py          # Hardware/VRAM/Triton/zero-init/backward preflight gate
│   ├── verifier.py           # Python subprocess sandbox + SymPy algebraic math + GPQA/MMLU-Pro/BBH MCQ verifiers
│   ├── prepare_data.py       # Stratified train/val splitter + on-policy PyTorch trace collector
│   ├── prepare_tier1_data.py # Zero-leakage Tier 1 splits (LCB v6, AIME 24/25, MATH-500 L4–5, dual-effort tagged)
│   ├── prepare_general_eval.py # Strictly held-out non-coding general eval suite (GPQA-Diamond, MMLU-Pro, BBH)
│   ├── collect_tier1_distill.py # High-effort pass@K verified distillation (Basalt 260 tok/s OpenAI or PyTorch)
│   ├── build_verified_sft.py # 100%-sandbox-verified RFT + canonical + dual-effort teacher distillation builder
│   ├── stage0_5_sft.py       # KL-anchored Verified SFT (chunked CE/KL for S=2048) + Contrastive Tangent JEPA
│   ├── calibrate_reranker.py # 5-fold grouped-CV 2-weight logistic combiner for zero-exec Best-of-N reranking
│   ├── stage1_rsi_v2.py      # Stabilized gradient-accumulated GRPO + dual-effort routing + online reranker
│   ├── probe_jepa_generalization.py # 2x2 cross-domain (Code <-> Math) transfer, depth, prefix & subspace probe
│   ├── merge_safetensors.py  # Lossless, non-destructive standalone safetensors LoRA merger (--dry-run / --verify)
│   ├── merge_to_basalt.py    # Surgical, bit-exact Basalt `.basalt` v2 `dense_i8` LoRA merger (--dry-run / --verify)
│   ├── eval_rsi.py           # Held-out pass@1, pass@4, latent_bo4@1, AUROC, eff_rank, per-source evaluator
│   ├── run_v2_pipeline.sh    # Full v2 training + eval runner
│   └── eval_full_104.sh      # Full 104-task Base vs. v2 statistical confirmation runner
├── docs/
│   └── JEPA_GENERALIZATION_RESEARCH.md # Anti-benchmaxing research log & open_solved_jepa vs. INTACT-JEPA analysis
├── hf/
│   ├── README.md             # Publication-ready Hugging Face Model Card (with 104-task table)
│   └── prepare_hf_release.sh # Stages & uploads the 23.2 MB HF release bundle
├── results/                  # Archived JSON/JSONL/TXT evaluation & training metrics (tracked in git)
├── runbooks/                 # Qwen4, Inkling-2-Mini & Tier 1 engineering runbooks
├── models/                   # (gitignored) symlink/path to Qwen4-35B-A3B-GPTQ-Int4
├── checkpoints/              # (gitignored) local trained checkpoints (winning: checkpoints/v2_stage1/cycle_004)
├── data/                     # (gitignored) local verifiable splits & traces
└── logs/                     # (gitignored) local run logs
```

---

## 5. Reproduce on Any Machine (Clone → Train LoRA → Use → Upload to HF)

Everything is portable across machines with zero hardcoded paths via [scripts/setup_env.sh](scripts/setup_env.sh) and [scripts/run_v3_pipeline.sh](scripts/run_v3_pipeline.sh):

```bash
# 1. Clone & bootstrap virtualenv (+ optional native causal-conv1d build for your GPU)
git clone <your-repo-url> jepa_rsi_llm && cd jepa_rsi_llm
bash scripts/setup_env.sh --model-dir /path/to/Qwen4-35B-A3B-GPTQ-Int4 --with-causal-conv1d

# 2. Train LoRA + Contrastive JEPA + Dual-Effort GRPO + Evaluate (Coding/Math + General)
bash scripts/run_v3_pipeline.sh

# 3. Optional: Merge LoRA into a NEW standalone model (never touches base weights!)
.venv/bin/python jepa_rsi/merge_safetensors.py \
  --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
  --lora checkpoints/v3_stage1/cycle_004/lora \
  --out-dir models/Qwen4-35B-A3B-GPTQ-Int4-jepa-rsi-v3 \
  --verify-tensors

# 3b. Optional: Surgical bit-exact Basalt .basalt merge (for 100-260 tok/s NVFP4 serving)
.venv/bin/python jepa_rsi/merge_to_basalt.py \
  --base-pack /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
  --lora checkpoints/v3_stage1/cycle_004/lora \
  --out-pack /path/to/Qwen4-35B-A3B-NVFP4-jepa-rsi-v3.basalt \
  --verify

# 4. Gated, tagged manual release to Hugging Face (`chleba/breadwen4-35b-a3b-lora`, auto-checks anti-benchmaxing gate)
bash hf/release_breadwen4.sh --version v3 --upload-adapter
```

### Use `breadwen4-35b-a3b` LoRA Directly from Hugging Face (Without Merging)

Because the LoRA targets only Qwen4's **10 native-BF16 Sparse Attention (QSA) layers**, it is precision-agnostic and works directly on **full BF16 `Qwen/Qwen4-35B-A3B`** (`transformers` + `peft`) as well as single-GPU 32 GiB GPTQ-Int4:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v3")
model.eval()
```

*(Single-GPU 32 GiB RTX 5090 alternative using GPTQ-Int4 routed experts + BF16 QSA: load with `load_qwen4_gptq_int4("models/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")` from `jepa_rsi/qwen4_loader.py` and attach the exact same `chleba/breadwen4-35b-a3b-lora` adapter.)*

*(To reproduce the banked v2 baseline specifically: `bash jepa_rsi/run_v2_pipeline.sh` and `bash jepa_rsi/eval_full_104.sh`.)*

---

## 6. Honest Limitations, Completed Tier 1 (`v3`) & Active `v4` (`INTACT-JEPA`) Direction

### Honest Current Limitations (Post-v3)
- **Raw `low`-effort MBPP+ `pass@1` trade-off (`v2` vs. `v3`):** On the 24-task `low`-effort slice, `v3 Cycle 4` hit a new `pass@4` record (**`79.17%`** vs. v2 `75.00%`, HumanEval+ `91.7%` vs. v2 `87.5%`, MBPP+ `pass@4 = 92.3%` vs. `84.6%`), matched `bo4@1 = 75.00%`, and jumped **`+10%` on GPQA-Diamond / `+5%` on MMLU-Pro / `+5.6%` on high-effort LiveCodeBench v6** — *however*, raw `low`-effort MBPP+ `pass@1` dipped from v2's `73.1%` to `61.5%` because a single rank-16 10-layer QSA LoRA split capacity across `low` coding and `high` Olympiad math.
- **AIME 2025 token ceiling at `2048`:** Both Base and `v3 Cycle 4` scored `0/4` on unseen AIME 2025 at `max_new_tokens=2048` because AIME derivations average `2,000–4,500` tokens (our Basalt distillation solved **`49/56 = 87.5%`** of AIME 24/25 train at `6,144` tokens). Evaluating AIME properly requires `4096–6144` tokens (fast via merged Basalt at `260 tok/s`).
- **PyTorch GRPO rollout bottleneck:** PyTorch single-token decode is `~13.5 tok/s` (bounded by the 40-layer × 8-expert Python loop in `PackedW4A16Experts`), so 4 dual-effort GRPO cycles take `~2.7 hours` vs. `< 20 min` once wired to Basalt (`260 tok/s`).
- **Block-9 verifier & single-turn JEPA ceiling (proven by Experiment 1):** Our cross-domain probe ([docs/JEPA_GENERALIZATION_RESEARCH.md](docs/JEPA_GENERALIZATION_RESEARCH.md)) proved that:
  1. **Block 5 (Layer 23)** outperforms Block 9 (Layer 39) by **`+0.127` Math AUROC** (`0.797` vs. `0.670`) and exhibits a **>20σ cross-domain `(pass − fail)` alignment (`cos = +0.448`)** between Code and Math.
  2. Single-turn layer-depth tangent scoring (`z_b → z_{b+1}`) adds `0` out-of-fold lift over raw verifier logits at Block 9 (`5/5` CV folds set `w_tan = 0.0`), though it **outperforms the static verifier at 25% `<think>` prefix** (`0.692` vs. `0.657`) and transfers zero-shot `Math → Code` at `0.732` AUROC.

### Completed Tier 1 (`v3` — `breadwen4-35b-a3b`)
- Installed `fla 0.6.1` + native Blackwell `sm_120` `causal_conv1d 1.7.0` (`3.20s` full `S=512` train step); built non-destructive [merge_safetensors.py](jepa_rsi/merge_safetensors.py) and bit-exact [merge_to_basalt.py](jepa_rsi/merge_to_basalt.py).
- Collected **619 high-effort verified traces** via Basalt (`260 tok/s`): `75/102` LiveCodeBench v6, `49/56` AIME 24/25, `193/209` MATH-500 L4–5 → **1,047 100%-sandbox-verified dual-effort SFT rows** (`sympy` symbolic verifier + Python sandbox).
- Confirmed **anti-benchmaxing generalization** on our 60-task strictly held-out non-coding suite (`75.0% → 78.3%`, **GPQA-Diamond `+10%`**, **MMLU-Pro `+5%`**, **`0.8609` zero-shot verifier AUROC**).

### Active `v4` Prototype — Mid-Layer + [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056)) + 3D Intelligence Suite
Guided directly by Experiment 1 and our audit of the original author's [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) repo (full blueprint in [runbooks/v4_intact_jepa_prototype_plan.md](runbooks/v4_intact_jepa_prototype_plan.md)):
1. **Mid-Layer Invariant Verifier (`Blocks 4–6`, Layers `19, 23, 27`) + Cross-Domain Shift Invariance + Epps-Pulley `SIGReg` (Gate 4A PASSED):** Lifted held-out AUROC **`0.7623 → 0.8220` (`+5.97%`)**, zero-shot `Math → Code` **`0.5214 → 0.6482` (`+12.68%`)**, and 50%-`<think>` prefix (`0.7648`) already beats v3's full 100%-`<think>` trace (`0.7623`).
2. **INTACT 4-Slot Temporal Reasoning-Step & Self-Repair Operator:** Shifts JEPA from layer depth to multi-step decomposition and `(failed_attempt + sandbox_error) → verified_fixed_attempt` repair transitions using `[z_t, m_t, z_t * m_t, A(a_{t-1})]` across `m_local = z_{t+1} - z_t` and `m_goal = sg(z_solved) - z_t` (no pointwise `‖m_goal − m_local‖₂` penalty; INTACT's *Conditional Action Quotient*).
3. **4-Pillar Verifiable 3D Intelligence Domain (`jepa_rsi/prepare_3d_data.py`):** Adds a 3rd independent verifiable domain (`3d_spatial_rotation`, `3d_solid_geometry`, `3d_graphics_robotics_code`, and Node.js-executed `3d_threejs_verified` scene graphs) with strictly disjoint Train (`125`) and Val (`55`) suites.
4. **Guarded-A Early-Prefix Pruning (`jepa_rsi/guarded_a_inference.py`):** Prune doomed trajectories at `35%–50%` of `<think>` instead of spending full tokens on blind Best-of-4 rollouts.

## License & Acknowledgements

- Code & adapter weights released under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- JEPA foundations & inspiration:
  - [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056), Junhan Sun, Hao Zhao, Guofeng Zhang) — isomorphic local/goal intent-to-action grammar, Conditional Action Quotient, Epps-Pulley `SIGReg`, and Guarded-A local verification (v4 roadmap).
  - [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) — decoupled locus + odd-symmetric polarity fiber, `sg(z)` discipline, and tangent-space CKA/hybrid loss (v2/v3 reranker).
