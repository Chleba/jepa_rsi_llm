# Latent JEPA + Verifiable RSI (`jepa_rsi`)

**Single-RTX-5090 (32 GiB VRAM) post-training of `Qwen4-35B-A3B` (55B total params: 35B MoE + 20B Layer-2 PLE n-gram table, 3B active) using KL-Anchored Verified SFT, Stabilized GRPO, and `open_solved_jepa`-inspired Contrastive Tangent-Bundle Reranking.**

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
| **v2 Stage 1 Cycle 4 (Winner)** | **`65.62%`** (`+17.7%`) | **`75.00%`** (`+27.1%`) | **`75.00%`** (`+16.7%`) | **`0.9129`** | **`0.8846`** | `87.5% / 100%` | **`73.1% / 84.6%`** | **`1,551s`** |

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
├── ROADMAP.md                # Next-steps roadmap (Basalt merge, LCB/AIME distillation, Rust/TS/SQL/Bash/Czech)
├── LICENSE                   # Apache 2.0
├── jepa_rsi/                 # Core Python package + runnable bash pipelines
│   ├── qwen4_loader.py       # Streaming W4A16 Triton loader + CPU FP8 PLE + QSA LoRA + Qwen4 ChatML/<think>
│   ├── qwen4_block_jepa.py   # BlockLatentDeltaPredictor (v1), ContrastiveBlockTangentPredictor (v2), losses
│   ├── preflight.py          # Hardware/VRAM/Triton/zero-init/backward preflight gate
│   ├── verifier.py           # Isolated Python subprocess sandbox + balanced-brace math verifier
│   ├── prepare_data.py       # Stratified train/val splitter + on-policy PyTorch trace collector
│   ├── build_verified_sft.py # 100%-sandbox-verified RFT + canonical + external teacher distillation builder
│   ├── stage0_5_sft.py       # v2 KL-anchored Verified SFT + Contrastive Tangent JEPA trainer
│   ├── stage1_rsi_v2.py      # v2 Stabilized gradient-accumulated GRPO + online contrastive reranker
│   ├── eval_rsi.py           # Held-out pass@1, pass@4, latent_bo4@1, AUROC, eff_rank evaluator
│   ├── run_v2_pipeline.sh    # Full v2 training + eval runner
│   └── eval_full_104.sh      # Full 104-task Base vs. v2 statistical confirmation runner
├── hf/
│   ├── README.md             # Publication-ready Hugging Face Model Card (with 104-task table)
│   └── prepare_hf_release.sh # Stages & uploads the 23.2 MB HF release bundle
├── results/                  # Archived JSON/JSONL/TXT evaluation & training metrics (tracked in git)
├── runbooks/                 # Original Qwen4 & Inkling JEPA-RSI engineering runbooks
├── models/                   # (gitignored) symlink/path to Qwen4-35B-A3B-GPTQ-Int4
├── checkpoints/              # (gitignored) local trained checkpoints (winning: checkpoints/v2_stage1/cycle_004)
├── data/                     # (gitignored) local verifiable splits & traces
└── logs/                     # (gitignored) local run logs
```

---

## 5. Quick Start

```bash
# Activate Python env (torch 2.11+cu128, transformers 5.27+, peft, triton, tiktoken)
PYTHON=/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python

# 1. Verify hardware gates (VRAM < 22 GiB, Triton parity, bitwise zero-init, 80/80 LoRA grads)
"$PYTHON" jepa_rsi/preflight.py

# 2. Run the full v2 pipeline (Verified SFT + Contrastive Tangent JEPA + 4 GRPO Cycles + Evals)
bash jepa_rsi/run_v2_pipeline.sh

# 3. Run full 104-task Base vs. v2 head-to-head confirmation
bash jepa_rsi/eval_full_104.sh

# 4. Stage (or upload) the 23.2 MB Hugging Face release bundle
bash hf/prepare_hf_release.sh
# bash hf/prepare_hf_release.sh --upload <your-hf-user>/qwen4-35b-a3b-jepa-rsi-v2
```

---

## 6. Honest Limitations & Next Steps

- **Eval regime:** Confirmed numbers use `reasoning_effort="low"` and `max_new_tokens=640`; high-effort (`4k–16k` token) behavior has not yet been benchmarked.
- **Hard contest coding & Olympiad math:** LiveCodeBench v6 raw `pass@1` dipped `−5.6%` (`pass@4` flat at `50%`) and AIME25 stayed `0/4` at 640 tokens because v2 SFT only had 18 LCB and 2 AIME25 examples.
- **What's next (see [ROADMAP.md](ROADMAP.md)):**
  1. Surgical lossless merge of `checkpoints/v2_stage1/cycle_004/lora/` into standalone safetensors AND local `Qwen4-35B-A3B-NVFP4.basalt` (serving at 100+ tok/s!).
  2. Verified teacher distillation for LiveCodeBench v6, MATH-500, and AIME 2024/2025 (`--extra-distill-jsonl`).
  3. Specialized domain RSI with deterministic verifiers: **Rust/CUDA** (`cargo test`), **TypeScript** (`tsc`/`vitest`), **SQL** (DuckDB/SQLite), **Linux/DevOps** (Terminal-Bench), and **Czech technical coding**.
  4. Install `causal_conv1d` + `flash-linear-attention` (`sm_120`) for 3–5× faster PyTorch rollouts & training.

## License & Acknowledgements

- Code & adapter weights released under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- Tangent-bundle JEPA inspiration: [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
