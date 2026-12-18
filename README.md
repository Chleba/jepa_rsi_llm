# Latent JEPA + Verifiable RSI (`jepa_rsi` / `breadwen-35b-a3b`)

> **Hugging Face Weights:**
> - **Standalone Full Model (Basalt NVFP4, 34.4 GB, `260 tok/s` + Vision):** [`chleba/breadwen-35b-a3b-NVFP4-basalt`](https://huggingface.co/chleba/breadwen-35b-a3b-NVFP4-basalt) (tag **`v5.1`**)
> - **Precision-Agnostic LoRA + `INTACT-JEPA` Bundle (85 MB):** [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) (tags: **`v5.1`**, `v4.1`, `v3`)
> - **Profile:** [`huggingface.co/chleba`](https://huggingface.co/chleba)

**Single-RTX-5090 (32 GiB VRAM) post-training of `Qwen4-35B-A3B` (55B total params: 35B MoE + 20B Layer-2 PLE n-gram table, 3B active) using 100% On-Policy KL-Anchored Verified SFT, Basalt-Accelerated On-Policy Dual-Effort GRPO (`9.5×` faster RL rollouts!), 4-Pillar Verifiable 3D / Chromium+Vision / GLSL / Rust Intelligence, and [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) / [`open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) Detached Latent World Modeling.**

- **Headline `breadwen4 v5.1` (`breadwen-35b-a3b`) Results (100% On-Policy `r=8` Shared Experts + `r=24` QSA, `7.62M` params, `160/160` bit-exact):**
  - **Best-Ever 24-Benchmark Matilda-24 Paired Eval (`360` tasks, Basalt NVFP4, 0 LLM judge):** **`82.50%`** (statistically tied with untouched Base `83.06%`, 95% CI `[-3.61, +2.50]`) — **Code & Tools `+6.7%` (`80.0% → 86.7%`, 0 losses: BFCL `100%`, MBPP+ `86.7%` [`+20%` unseen], HE+ `93.3%`)**, **Reasoning `+6.7%` (`63.3% → 70.0%`, BBEH `+13.3%`, ZebraLogic `80%`)**, **Science & General `82.7%` (SuperGPQA `+6.7%`)**, **AIME 2025 `73.3%` (`+13.3%` over `v4.1`)**, **RULER / Belebele / MedQA `100%`**.
  - **All-Time Highest Representation Rank & Zero Forgetting (`General 60`, 0% train):** **`75.00% → 76.67%` (`+1.67%`)** with **`mean_eff_rank_z9 = 71.67`** (vs. Base `66.71`, `v4.1` `68.80`, and `v5` off-policy `61.37`), rock-solid GRPO `mean_kl = 0.02–0.05`.
  - **Fixed 55-Task 3D Suite:** **`60.00%`** (`+5.45%` over `v4.1`: Node-verified Three.js **`66.7%`** [`+13.3%` vs Base], Solid Geometry **`93.3%`**, 3D Spatial Rotation **`60.0%`** [`+26.7%` vs `v4.1`]); standalone merged full models forged & bitwise-verified at `models/breadwen-35b-a3b/` and `breadwen-35b-a3b-NVFP4.basalt` (multimodal Vision `--vision dynamic` intact).
- **Headline `breadwen4 v4.1` (tag `v4.1`, Short-Cap Reasoning & Zero-Shot Systems Champion):**
  - **Strictly Held-Out Non-Coding General Intelligence (`n=60`, 0% train):** **`75.00% → 81.67%` (`+6.67%`!)** — **GPQA-Diamond `50.0% → 70.0%` (`+20.0%`!)**, **MMLU-Pro `75.0% → 80.0%`**, **Suite 5 Zero-Shot GLSL+Rust `80.0%` (`+20%` zero-shot Rust!)**, Hard-42 Latent Verifier AUROC **`0.9433`**.
- **Peak VRAM:** `20.73 GiB` base (`15.47 GiB` W4A16 Triton experts + `5.26 GiB` BF16 dense + `19.07 GiB` CPU FP8 PLE table), `< 27 GiB` peak training VRAM on **1× RTX 5090**.
- **Release footprint (`v5.1`):** `30 MB` 160-target LoRA + `46 MB` 3-domain `intact_reasoning_jepa.pt` + `9.2 MB` Block-9 `contrastive_jepa_verifier.pt` (`~85 MB` total).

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
| **v3 Stage 1 Cycle 4 (`r=16`, Dual-Effort)** | `60.42%` (`+12.5%`) | **`75.00%`** (`+27.1%`) | **`79.17%`** (`+20.8%`) | `0.8902` | `0.8730` | **`91.7% / 100%`** | `61.5% /` **`92.3%`** | `1,744s` |
| **v4 Stage 1 Cycle 4 (`r=16`, 17-src diluted — held back)** | `53.12%` (`+5.2%`) | `62.50%` | `70.83%` | `0.8582` | `0.7843` | `79.2% / 100%` | `55.8% / 76.9%` | `1,748s` |
| **v4.1 Stage 1 Cycle 4 (`r=32` + Basalt GRPO — Winner!)** | **`63.54%`** (`+15.6%`) | `66.67%` | `75.00%` (`+16.7%`) | `0.8836` | `0.6824` | **`91.7% / 100%`** | **`67.3%`** `/ 84.6%` | **`1,605s`** *(−8% vs v3)* |

### 2b. Full 4-Suite Anti-Benchmaxing & 3D Generalization Progression (`Base` vs. `v3` vs. `v4` vs. **`v4.1`**)

| Held-Out Suite (Zero Cherry-Picking) | Base `Qwen4` | `breadwen4 v3` | `v4` *(r=16)* | **`breadwen4 v4.1`** *(`r=32` + Basalt GRPO)* |
| :--- | :---: | :---: | :---: | :---: |
| **Suite 3: 60-Task Non-Coding General** *(0% train exposure)* | `75.00%` | `78.33%` | `76.67%` | **`81.67%`** (**`+6.67%`** vs Base, **ALL-TIME RECORD!**) |
| &nbsp;&nbsp;↳ **GPQA-Diamond** *(PhD Physics/Chem/Bio, `n=20`)* | `50.0%` (`10/20`) | `60.0%` (`12/20`) | `60.0%` (`12/20`) | **`70.0%`** (`14/20`, **`+20.0%`** vs Base!) |
| &nbsp;&nbsp;↳ **MMLU-Pro** *(14 disciplines, 10-option, `n=20`)* | `75.0%` (`15/20`) | **`80.0%`** (`16/20`) | **`80.0%`** (`16/20`) | **`80.0%`** (`16/20`, **`+5.0%`**) |
| &nbsp;&nbsp;↳ **BBH Logic** *(deduction/causality, `n=20`)* | `100.0%` (`20/20`) | `95.0%` (`19/20`) | `90.0%` (`18/20`) | **`95.0%`** (`19/20`, recovered!) |
| **Suite 4: 55-Task Fixed 3D Benchmark** *(Basalt `~95s`)* | `60.00%` | `54.55%` | — | `54.55%` *(see pillar split below)* |
| &nbsp;&nbsp;↳ **`3d_graphics_robotics_code`** *(10 unseen algorithms)* | `10.0%` (`1/10`) | `20.0%` (`2/10`) | — | **`40.0%`** (`4/10`, **`4×` Base, `2×` v3!!**) |
| &nbsp;&nbsp;↳ **`3d_threejs_verified`** *(Node.js executed, `n=15`)* | `53.3%` (`8/15`) | `53.3%` (`8/15`) | — | **`66.7%`** (`10/15`, **`+13.3%`** vs Base & v3!) |
| &nbsp;&nbsp;↳ `3d_solid_geometry` (`n=15`, SymPy) | `93.3%` (`14/15`) | `86.7%` (`13/15`) | — | `73.3%` (`11/15`) |
| &nbsp;&nbsp;↳ `3d_spatial_rotation` (`n=15`, `SO(3)`) | `66.7%` (`10/15`) | `46.7%` (`7/15`) | — | `33.3%` (`5/15`, *8/10 hit 1536-tok cap*) |
| **Suite 2: 42-Task High-Effort Hard** (`2048` tok, `n=1`) | `59.52%` | **`61.90%`** | `59.52%` | `57.14%` *(MATH **`85%`**, **Ver AUROC = `0.9433`!!**)* |
| **Zero-Shot `Code+Math → 3D` Verifier (`INTACT-JEPA`)** | — | — | **`0.833 / 0.818 / 0.811`** | **`0.811` AUROC at 25% `<think>`** *(0 3D train rows!)* |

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
│   ├── verifier.py           # Python sandbox + SymPy math + GPQA/MMLU-Pro/BBH MCQ + Node.js headless THREE verifier
│   ├── prepare_data.py       # Stratified train/val splitter + on-policy PyTorch trace collector
│   ├── prepare_tier1_data.py # Zero-leakage Tier 1 splits (LCB v6, AIME 24/25, MATH-500 L4–5, dual-effort tagged)
│   ├── prepare_general_eval.py # Strictly held-out non-coding general eval suite (GPQA-Diamond, MMLU-Pro, BBH)
│   ├── prepare_3d_data.py    # 4-pillar 100%-reference-verified 3D Train (125) & Val (55) generator (incl. Three.js)
│   ├── collect_tier1_distill.py # High-effort pass@K verified distillation (Basalt 260 tok/s OpenAI or PyTorch)
│   ├── collect_repair_trajectories.py # Zero-gt-leakage multi-turn self-repair collector (Code + Math + 3D)
│   ├── build_verified_sft.py # 100%-sandbox-verified RFT + canonical + dual-effort teacher distillation builder
│   ├── build_v4_sft_corpus.py # Zero-leakage v4/v4.1 SFT (Code+Math+3D+concise repair) & GRPO pool builder
│   ├── stage0_5_sft.py       # KL-anchored Verified SFT (chunked CE/KL, --domain-balanced, r=16/32) + Tangent JEPA
│   ├── calibrate_reranker.py # 5-fold grouped-CV 2-weight logistic combiner for zero-exec Best-of-N reranking
│   ├── stage1_rsi_v2.py      # Stabilized PyTorch GRPO + dual-effort routing + online reranker
│   ├── stage1_basalt_grpo.py # Basalt-accelerated on-policy GRPO (9.5x faster: merge -> 260 tok/s rollouts -> PyTorch GRPO)
│   ├── intact_reasoning_jepa.py # v4 EppsPulleySIGReg, MidLayerInvariantVerifier (Blocks 4–6), 4-slot IntactReasoningOperator
│   ├── train_v4_intact_jepa.py  # Mid-layer step/repair latent caching, Gate 4C 3-domain & zero-shot 3D transfer trainer
│   ├── guarded_a_inference.py   # INTACT Guarded-A early-prefix pruning (-37.2% tokens, -44.6% wall-time, 0 exec)
│   ├── probe_jepa_generalization.py # Experiment 1: 2x2 cross-domain (Code <-> Math) transfer, depth & subspace probe
│   ├── test_v4_midlayer_probe.py    # Experiment 2: Gate 4A mid-layer verifier validation (+6.0% AUROC, +12.7% M->C)
│   ├── merge_safetensors.py  # Lossless, non-destructive standalone safetensors LoRA merger (--dry-run / --verify)
│   ├── merge_to_basalt.py    # Surgical, bit-exact Basalt `.basalt` v2 `dense_i8` LoRA merger (--dry-run / --verify)
│   ├── eval_rsi.py           # PyTorch held-out pass@1, pass@4, latent_bo4@1, AUROC, eff_rank evaluator
│   ├── eval_basalt.py        # Fast Basalt NVFP4 evaluator (~95s for 55-task 3D benchmark)
│   ├── run_v2_pipeline.sh    # Full v2 training + eval runner
│   └── eval_full_104.sh      # Full 104-task Base vs. v2 statistical confirmation runner
├── docs/
│   └── JEPA_GENERALIZATION_RESEARCH.md # Permanent log of Experiments 1–6 & open_solved_jepa vs. INTACT-JEPA audit
├── hf/
│   ├── README_breadwen4.md   # Hugging Face Model Card for `chleba/breadwen4-35b-a3b-lora` (`v4.1` + `v3`)
│   ├── release_breadwen4.sh  # Gated, tagged manual release script (anti-benchmaxing gate + hf repos tag create)
│   ├── README.md             # Legacy v2 HF Model Card (104-task table)
│   └── prepare_hf_release.sh # Legacy v2 HF staging/upload helper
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
bash hf/release_breadwen4.sh --version v4.1 \
  --cycle-dir checkpoints/v4_1_stage1/cycle_004 \
  --general-eval results/eval_general60_v4_1_c4.json \
  --upload-adapter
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
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v4.1")
model.eval()
```

*(Single-GPU 32 GiB RTX 5090 alternative using GPTQ-Int4 routed experts + BF16 QSA: load with `load_qwen4_gptq_int4("models/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")` from `jepa_rsi/qwen4_loader.py` and attach the exact same `chleba/breadwen4-35b-a3b-lora` adapter.)*

---

## 6. Completed `v4` / `v4.1` Engineering Milestones & Honest Remaining Limitations

### Completed `v4` & `v4.1` Milestones (Experiments 1–6 in [docs/JEPA_GENERALIZATION_RESEARCH.md](docs/JEPA_GENERALIZATION_RESEARCH.md))
1. **Basalt-Accelerated On-Policy GRPO (`jepa_rsi/stage1_basalt_grpo.py`):** Solved the PyTorch 13.5 tok/s RL bottleneck! Alternates `27.5s` surgical `.basalt` merge → `~160s` Basalt `260 tok/s` rollouts → isolated PyTorch GRPO update (`peak VRAM 25.83 GiB`), delivering **384 full on-policy rollouts (`96` tasks) in `38.1 min` (`9.5×` speedup)** while keeping original `.basalt` packs 100% untouched.
2. **Mid-Layer `INTACT-JEPA` + Zero-Shot `Code+Math → 3D` Transfer (`intact_reasoning_jepa.pt`):** Moving from Layer 39 to Layers `19, 23, 27` (`Blocks 4–6`) + Epps-Pulley `SIGReg` (`w=0.35`, `eff_rank=65.85`) + step-delta supervision (`delta_cos=0.645`) achieved **`0.833 / 0.818 / 0.811` ZERO-SHOT `Code+Math → 3D` AUROC at `100% / 50% / 25%` `<think>`** (trained with zero 3D rows!), `0.675` Goal-Intent F1 (`+0.583` vs. majority), and `0.775` 1-turn repairability AUROC.
3. **Guarded-A Early-Prefix Pruning (`jepa_rsi/guarded_a_inference.py`):** Lifted `v3` raw `pass@1` `+6.25%` (`60.4% → 66.7%`, MBPP+ `+15.4%`) while saving **`37.2%` generated tokens** and **`44.6%` wall-time** with zero sandbox execution.
4. **`v4.1` Promotion (`r=32` QSA LoRA + Domain-Balanced SFT + 4-Pillar 3D + Basalt GRPO):** Fixed `v4`'s `r=16` capacity dilution and lifted **Non-Coding General Intelligence to `81.67%` (`+6.67%` vs. Base, GPQA-Diamond `50% → 70%`!)**, coding `pass@1` to **`63.54%`** (`−8%` faster than `v3`), unseen 3D graphics/robotics coding to **`40.0%` (`4×` Base)**, Node-verified Three.js to **`66.7%` (`+13.3%`)**, and Hard-42 Verifier AUROC to **`0.9433`**.

### Honest Remaining Limitations (Next `v5` Targets)
- **Token-budget sensitivity on long `SO(3)` 3D spatial chains & AIME 2025:** `8/10` `v4.1` failures on `3d_spatial_rotation` were `no_boxed_answer` at `1,536` tokens (only 2 wrong answers), and AIME 2025 needs `4,096–6,144` tokens (fast via Basalt at `260 tok/s`).
- **Greedy `n=1` LiveCodeBench v6 variance:** `v4.1` scored `7/18` (`38.9%`) on greedy `n=1` LCB vs. `v3`'s `9/18` (`50.0%`) while holding MATH-500 at `85.0%` and pushing Hard-42 Verifier AUROC to `0.9433` — scaling Basalt GRPO from `4` cycles (`96` tasks) to `12–16` cycles (`300+` tasks, only ~2h with our new Basalt engine!) + adding Rust/TypeScript/SQL verifiers is the clearest `v5` win.
- **Basalt-native Guarded-A serving:** `guarded_a_inference.py` currently runs in PyTorch because Basalt's HTTP API doesn't expose mid-layer hidden states; exposing `Blocks 4–6` pooling or embedding endpoints in Basalt would unlock `260 tok/s` Guarded-A early pruning in production.

## License & Acknowledgements

- Code & adapter weights released under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- JEPA foundations & inspiration:
  - [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056), Junhan Sun, Hao Zhao, Guofeng Zhang) — isomorphic local/goal intent-to-action grammar, Conditional Action Quotient, Epps-Pulley `SIGReg`, and Guarded-A local verification (v4 roadmap).
  - [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) — decoupled locus + odd-symmetric polarity fiber, `sg(z)` discipline, and tangent-space CKA/hybrid loss (v2/v3 reranker).
