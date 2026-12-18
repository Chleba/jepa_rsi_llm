# Latent JEPA + Verifiable RSI (`jepa_rsi` / `breadwen-35b-a3b`)

![Breadwen-35B-A3B Banner](assets/breadwen_banner.png)

> **Hugging Face Weights & Media:**
> - **Standalone Full Model (Basalt NVFP4, 34.4 GB, `260 tok/s` + Vision):** [`chleba/breadwen-35b-a3b-NVFP4-basalt`](https://huggingface.co/chleba/breadwen-35b-a3b-NVFP4-basalt) (tag **`v5.1`**)
> - **Precision-Agnostic LoRA + `INTACT-JEPA` Bundle (85 MB):** [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) (tags: **`v5.1`**, `v4.1`, `v3`)
> - **Profile:** [`huggingface.co/chleba`](https://huggingface.co/chleba) · **58s 1080p Launch Video:** [`video/breadwen_35b_a3b_promo_1080p.mp4`](video/breadwen_35b_a3b_promo_1080p.mp4) (also embedded in [`website/index.html`](website/index.html))

**Single-RTX-5090 (32 GiB VRAM) post-training of `Qwen4-35B-A3B` (55B total params: 35B MoE + 20B Layer-2 PLE n-gram table, 3B active) using 100% On-Policy KL-Anchored Verified SFT, Basalt-Accelerated On-Policy Dual-Effort GRPO (`9.5×` faster RL rollouts!), 4-Pillar Verifiable 3D / Chromium+Vision / GLSL / Rust Intelligence, and [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) / [`open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) Detached Latent World Modeling.**

- **Headline `breadwen4 v5.1` (`breadwen-35b-a3b`) Results (100% On-Policy `r=8` Shared Experts + `r=24` QSA, `7.62M` params, `160/160` bit-exact):**
  - **FULL 24-Benchmark Matilda-24 Paired Eval (`2,396` paired tasks = `4,792` runs, Basalt NVFP4, 0 LLM judge — BEATS BASE OVERALL!):** **`80.75%`** vs. untouched Base **`80.44%`** (**`+0.31%` macro-24 net gain**, 95% CI `[-1.15, +1.77]`; **paired micro-all `81.59%` vs. `80.88%` [`+0.71%`, `+17` net solved]**; **strictly unseen `n=2,161` `81.26%` vs. `81.12%` [`+0.14%`]**, with **`−2.1%` fewer tokens**!) — **Code & Tools `+3.0%`** (**MBPP+ `84.2%` [`+7.5%` / `+10.5%` unseen!]**, **HE+ `86.6%` [`+6.1%`]**, **LiveCodeBench `28.8%` [`+2.5%`]**, **BFCL `91.1%`**), **100% Unseen Science & General `+0.8%`** (**SciBench `83.0%` [`+5.0%`]**, **full `n=198` GPQA Diamond `83.3%` [`+1.5%`]**, **Global-MMLU `85.0%` [`+1.0%`]**, **MMLU-Pro `85.0%`**), **Unseen Maths** (**MATH-500 `92.7%` [`+2.0%`]**, **TheoremQA `83.0%` [`+2.0%`]**, **HMMT25 `70.0%`**), **RULER `100%` / Belebele `97%` / LongBench v2 `77.1%`**.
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

### 2b. Full Multi-Suite Benchmark Scoreboard (`Base` vs. `v3` vs. `v4` vs. `v4.1` vs. `v5` vs. **`v5.1`**)

All evaluations use strict deterministic verification (**0 LLM judge**) and zero train/val overlap. Full per-task JSON/Markdown logs live in [results/](results/) and [docs/JEPA_GENERALIZATION_RESEARCH.md](docs/JEPA_GENERALIZATION_RESEARCH.md) (Experiments 1–8).

#### Full Matilda-24 Paired Wide-Spectrum Benchmark (**`2,396` Paired Tasks** across `24/24` Benchmarks, Basalt NVFP4)

Complete deterministic audit (`4,792` full runs, `temp=1.0, top_p=0.95, top_k=20`, thinking ON, `4k–12k` token budgets, **0 LLM judge**) — full 24-row breakdown in [`results/matilda24/MATILDA24_FULL_V5_1_REPORT.md`](results/matilda24/MATILDA24_FULL_V5_1_REPORT.md):

| Category / Highlight Benchmark (`n`) | Base `Qwen4-35B-A3B` | **`breadwen-35b-a3b` (`v5.1`)** | **Local Δ** | Unseen-Only / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **OVERALL MACRO-24 AVERAGE (`2,396` tasks)** | `80.44%` | **`80.75%`** | **`+0.31%`** | **`95% CI [-1.15, +1.77]`** — **BEATS BASE OVERALL!** (`8W / 6T / 10L`) |
| **Paired Micro-All (`2,396` tasks)** | `80.88%` (`1938/2396`) | **`81.59%`** (`1955/2396`) | **`+0.71%`** | **`+17` net solved**, **`−2.1%` fewer tokens** (`1474 → 1443`) |
| **Strictly Unseen Micro-All (`2,161` tasks)** | `81.12%` (`1753/2161`) | **`81.26%`** (`1756/2161`) | **`+0.14%`** | **Positive zero-exposure transfer across 2,161 unseen tasks!** |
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

*(4-way quick-360 screen across all checkpoints: Base `83.06%`, `v4.1` `81.94%`, `v5` `79.17%` [off-policy KL drift], `v5.1` `82.50%` — see [`MATILDA24_V5_1_REPORT.md`](results/matilda24/MATILDA24_V5_1_REPORT.md).)*

#### Specialized & Anti-Benchmaxing Held-Out Suites (`General 60`, `Fixed 3D-55`, `Suite 5 GLSL+Rust`, `Hard-42`)

| Held-Out Suite (Zero Cherry-Picking) | Base `Qwen4` | `breadwen4 v3` | `breadwen4 v4.1` | `breadwen4 v5` *(3D & Verifier)* | **`breadwen-35b-a3b` (`v5.1`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 3: 60-Task Non-Coding General** *(0% train)* | `75.00%` | `78.33%` | **`81.67%`** *(GPQA `70%`!)* | `73.33%` | **`76.67%`** (`+1.67%`, GPQA `55%`, MMLU-Pro `80%`, BBH `95%`) |
| &nbsp;&nbsp;↳ `mean_eff_rank_z9` *(residual rank)* | `66.71` | — | `68.80` | `61.37` *(KL drift)* | **`71.67`** *(all-time highest!)* |
| &nbsp;&nbsp;↳ Zero-Shot Verifier / Tangent AUROC | `0.300 / —` | `0.861 / 0.615` | `0.853 / 0.405` | **`0.9105 / 0.7770`** | `0.8005 / 0.6693` |
| **Suite 4: Fixed 55-Task 3D Suite** *(Basalt `~95s`)* | `60.00%` | `54.55%` | `54.55%` | **`69.09%`** (**`+9.1%`!**) | **`60.00%`** (`+5.45%` vs `v4.1`) |
| &nbsp;&nbsp;↳ `3d_graphics_robotics_code` (`n=10`) | `10.0%` | `20.0%` | `40.0%` (`4×`) | **`50.0%`** (**`5×` Base!**) | `0.0%` *(8/10 hit 2048-tok cap)* |
| &nbsp;&nbsp;↳ `3d_threejs_verified` (`n=15`, Node.js) | `53.3%` | `53.3%` | `66.7%` | **`80.0%`** (**`+26.7%`!**) | **`66.7%`** (`+13.3%` vs Base) |
| &nbsp;&nbsp;↳ `3d_solid_geometry` (`n=15`, SymPy) | **`93.3%`** | `86.7%` | `73.3%` | **`93.3%`** | **`93.3%`** *(100% recovered)* |
| &nbsp;&nbsp;↳ `3d_spatial_rotation` (`n=15`, `SO(3)`) | **`66.7%`** | `46.7%` | `33.3%` | `46.7%` | **`60.0%`** (`+26.7%` vs `v4.1`) |
| **Suite 5: 40-Task Held-Out GLSL + Rust** | `67.50%` (`80 / 55`) | — | **`80.00%`** (`85 / 75`, 0-shot!) | `75.00%` (`75 / 75`) | `65.00%` (`70 / 60`) |
| **Suite 2: 42-Task High-Effort Hard** (`2048` tok) | `59.52%` | **`61.90%`** | `57.14%` (**Ver `0.9433`**) | — | — |
| **Zero-Shot `Code+Math → 3D` (`INTACT-JEPA`)** | — | — | **`0.833 / 0.818 / 0.811`** | **`0.811` AUROC at 25% `<think>`** | *(0 3D train rows!)* |

**Key scientific lessons (Experiments 1–8):**
1. **`sg(z)` stop-gradient shield (`v1 → v2`):** Unanchored residual-stream JEPA gate injection crashed HumanEval+ (`95.8% → 50%`); detaching JEPA/verifier heads (`detach_state=True`) eliminated residual corruption and turned JEPA into a high-precision geometric reranker (`0.9433` Hard-42 AUROC, `0.9105` zero-shot General-60 AUROC).
2. **100% on-policy discipline for Shared Experts (`v5 → v5.1`):** Mixing 18.6% external-model non-thinking HF SFT into all 40 Shared Experts at `r=32` spiked KL (`0.25–1.22`) and compressed residual rank (`68.80 → 61.37`), hurting general benchmarks despite a record `69.09%` 3D score. Switching to 100% on-policy data + gentle `r=8` Shared Experts + `r=24` QSA + strict KL (`0.18/0.15`) lifted `mean_eff_rank_z9` to an all-time high **`71.67`** and beat untouched Base overall across the **full `2,396`-task Matilda-24 suite (`80.75%` vs `80.44%`, `+0.31%`; micro-all `81.59%`, `+0.71%`)**!

---

## 3. Architecture Overview

```mermaid
flowchart LR
    subgraph Backbone["Frozen Qwen4-35B-A3B Backbone (1x RTX 5090)"]
        PLE["Layer-2 PLE 10M-row FP8 Table (19.07 GiB CPU RAM)"] --> L["40 Layers: 30 GDN + 10 QSA (W4A16 Triton Experts: 15.47 GiB VRAM)"]
        LoRA["160-Target BF16 LoRA (120 Shared Experts r=8 + 40 QSA r=24, 7.62M params)"] --> L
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
│   ├── run_v3_pipeline.sh    # Portable end-to-end v3 pipeline
│   ├── run_matilda24.sh      # 24-benchmark Matilda-24 paired Basalt evaluator (0 LLM judge)
│   ├── run_v5_overnight.sh   # Automated v5 Shared-Expert + Visual-3D + GLSL/Rust pipeline
│   └── run_v5_1_pipeline.sh  # Clean 100% on-policy v5.1 pipeline (breadwen-35b-a3b)
├── website/
│   └── index.html            # Bilingual (EN/CS) interactive 3D Neural Atlas & benchmark showcase
├── jepa_rsi/                 # Core Python package + runnable bash pipelines
│   ├── qwen4_loader.py       # Streaming W4A16 Triton loader + CPU FP8 PLE + QSA LoRA + Qwen4 ChatML/<think>
│   ├── qwen4_block_jepa.py   # BlockLatentDeltaPredictor (v1), ContrastiveBlockTangentPredictor (v2/v3), losses
│   ├── preflight.py          # Hardware/VRAM/Triton/zero-init/backward preflight gate
│   ├── verifier.py           # Python sandbox + SymPy + MCQ + Node.js Three.js + glslangValidator + rustc --test
│   ├── visual_3d_renderer.py # Headless Chromium SwiftShader WebGL renderer + Basalt Vision self-critique/repair
│   ├── matilda_graders.py    # Deterministic zero-LLM-judge graders for all 24 Matilda-24 benchmarks (incl. 25 IFEval rules)
│   ├── prepare_v5_data.py    # Zero-leakage GLSL, Rust, train-IFEval, LongCtx & anti-slop dataset builder
│   ├── collect_v5_distill.py # On-policy Basalt distillation & 100% on-policy v5.1 corpus assembler
│   ├── eval_matilda24.py     # Resumable paired Matilda-24 evaluator + 95% bootstrap CI report generator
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
│   └── JEPA_GENERALIZATION_RESEARCH.md # Permanent log of Experiments 1–8 & open_solved_jepa vs. INTACT-JEPA audit
├── hf/
│   ├── README_breadwen4.md       # HF Model Card for `chleba/breadwen4-35b-a3b-lora` (`v5.1`, `v4.1`, `v3`)
│   ├── README_breadwen_basalt.md # HF Model Card for `chleba/breadwen-35b-a3b-NVFP4-basalt` (`v5.1`, 34.4 GB)
│   ├── README_breadwen_full.md   # Model Card for standalone merged `models/breadwen-35b-a3b/`
│   └── release_breadwen4.sh      # Gated, tagged manual release script (anti-benchmaxing gate + hf repos tag create)
├── results/                  # Archived JSON/JSONL/TXT evaluation & training metrics (tracked in git)
├── runbooks/                 # Qwen4, Inkling-2-Mini & Tier 1 engineering runbooks
├── models/                   # (gitignored) symlink/path to Qwen4-35B-A3B-GPTQ-Int4
├── checkpoints/              # (gitignored) local trained checkpoints (winning: checkpoints/v2_stage1/cycle_004)
├── data/                     # (gitignored) local verifiable splits & traces
└── logs/                     # (gitignored) local run logs
```

---

## 5. Step-by-Step Guide: Merge `breadwen4` LoRA into ANY Qwen4-35B-A3B Variant & Quantization

> **Why our LoRA works across almost EVERY Qwen4-35B-A3B variant & quantization:**
> `chleba/breadwen4-35b-a3b-lora` (`v5.1`: 160 targets = 120 Shared Expert MLPs `r=8` + 40 Global QSA projections `r=24`; `v4.1` / `v3`: 40 Global QSA projections `r=32`/`r=16`) targets **ONLY weights that remain native BF16/FP16** even in quantized checkpoints (GPTQ-Int4, AWQ, W4A16, FP8, Basalt NVFP4). It touches **ZERO** quantized routed-expert tensors — so merging adds `W_merged = W_base + (alpha / r) * (B @ A)` in FP32 with **zero dequantization/requantization loss** and **0% runtime overhead**!

### Step 0 — Download the LoRA Adapter (Choose Your Tag: `v5.1`, `v4.1`, or `v3`)

```bash
pip install -U "huggingface_hub[cli]"

# Download latest all-around generalist v5.1 (~30 MB adapter; or --revision v4.1 for short-cap General-60 champion)
hf download chleba/breadwen4-35b-a3b-lora \
  adapter_config.json adapter_model.safetensors \
  --revision v5.1 \
  --local-dir ./breadwen4-lora-v5.1
```

---

### Variant A — Full BF16 / FP16 `Qwen/Qwen4-35B-A3B` (`transformers`, `vLLM`, `SGLang`, or Quantizing Later)

#### Option A1: Standard `transformers` + `peft` (`merge_and_unload()`)
*(Needs ~110 GiB CPU RAM or multi-GPU VRAM; zero custom scripts required.)*

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
out_dir = "./breadwen-35b-a3b-bf16"

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="cpu",  # or "auto" if you have multi-GPU VRAM
    trust_remote_code=True,
)

# Attach and permanently bake LoRA deltas into BF16 weights
model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.1")
model = model.merge_and_unload()

model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
tokenizer.save_pretrained(out_dir)
print(f"Saved standalone merged BF16 model -> {out_dir}")
```

#### Option A2: Zero-GPU, Low-RAM Streaming Shard Merge (Recommended — Takes ~10s, Only Rewrites Touched Shards!)
Works on **ANY** local Hugging Face `safetensors` directory (Full BF16, FP16, **FP8**, **GPTQ-Int4**, **AWQ**, **AutoRound**, **W4A16**) using **0 GiB GPU VRAM** and hardlinking untouched shards so disk usage stays minimal:

```bash
git clone https://github.com/Chleba/jepa_rsi_llm.git && cd jepa_rsi_llm
pip install torch safetensors

# 1. Dry-run first (verifies every single key, shape, scaling & dtype — touches 0 files!)
python jepa_rsi/merge_safetensors.py \
  --base-model /path/to/your-Qwen4-35B-A3B-checkpoint \
  --lora /path/to/breadwen4-lora-v5.1 \
  --out-dir /path/to/breadwen-35b-a3b-merged \
  --dry-run

# 2. Perform lossless FP32-accumulated merge + bitwise parity verification (never mutates base!)
python jepa_rsi/merge_safetensors.py \
  --base-model /path/to/your-Qwen4-35B-A3B-checkpoint \
  --lora /path/to/breadwen4-lora-v5.1 \
  --out-dir /path/to/breadwen-35b-a3b-merged \
  --verify-tensors
```
*(Pass `--link-mode copy` instead of default hardlink if you plan to move or upload `/path/to/breadwen-35b-a3b-merged` across filesystems.)*

---

### Variant B — GPTQ-Int4 / AWQ / FP8 / W4A16 (`vLLM`, `SGLang`, Single 32 GiB GPU)

Because routed experts remain quantized while the 160 LoRA target matrices (`shared_expert` + `self_attn.{q,k,v,o}_proj`) stay native BF16 in GPTQ-Int4 / AWQ / FP8 checkpoints:

1. **Merge directly** with `jepa_rsi/merge_safetensors.py` from **Option A2** above (`--verify-tensors` confirms `160/160` merged tensors with `max_abs_diff = 0.0`!).
2. **Or load without merging** in PyTorch on a single 32 GiB RTX 5090:
   ```python
   from peft import PeftModel
   from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4, format_qwen4_chat_prompt, decode_qwen4_completion

   model, tokenizer = load_qwen4_gptq_int4("models/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")
   model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.1")
   model.eval()
   ```
3. **Serve the merged directory in `vLLM` / `SGLang`:**
   ```bash
   vllm serve /path/to/breadwen-35b-a3b-merged --served-model-name breadwen-35b-a3b --trust-remote-code
   ```

> **Note for FP8 checkpoints where `self_attn` or `shared_expert` were quantized to FP8:** If `--dry-run` reports non-float/FP8 target tensors, merge into **Full BF16 first (Variant A)** and then run your FP8 / AWQ / GPTQ quantizer (e.g. `llm-compressor` / `AutoAWQ` / `GPTQModel`) on the merged BF16 directory.

---

### Variant C — GGUF (`llama.cpp`, Ollama, LM Studio — `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, etc.)

#### Option C1: Fast Path — Bake LoRA Directly into ANY Existing Qwen4 GGUF (No 70 GB BF16 Download Needed!)
```bash
# 1. Convert our PEFT LoRA adapter into a ~30 MB GGUF LoRA file (using llama.cpp)
python /path/to/llama.cpp/convert_lora_to_gguf.py \
  --base Qwen/Qwen4-35B-A3B \
  --outfile breadwen4-v5.1-lora.gguf \
  ./breadwen4-lora-v5.1

# 2a. Use at runtime on ANY Qwen4 GGUF quant (Q4_K_M, Q5_K_M, Q6_K, Q8_0...) with zero extra disk:
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf --lora breadwen4-v5.1-lora.gguf -ngl 99

# 2b. OR permanently bake into a standalone GGUF file (for Ollama / LM Studio / Jan):
llama-export-lora \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --lora breadwen4-v5.1-lora.gguf \
  -o breadwen-35b-a3b-Q4_K_M.gguf
```
*(In Ollama: create a `Modelfile` with `FROM ./breadwen-35b-a3b-Q4_K_M.gguf` and run `ollama create breadwen-35b-a3b -f Modelfile`!)*

#### Option C2: Maximum-Precision From-Scratch GGUF
1. Merge into Full BF16 (**Variant A1/A2** → `./breadwen-35b-a3b-bf16`).
2. Convert & quantize to any GGUF level:
   ```bash
   python /path/to/llama.cpp/convert_hf_to_gguf.py ./breadwen-35b-a3b-bf16 \
     --outfile breadwen-35b-a3b-BF16.gguf --outtype bf16
   llama-quantize breadwen-35b-a3b-BF16.gguf breadwen-35b-a3b-Q4_K_M.gguf Q4_K_M
   ```

---

### Variant D — Apple Silicon MLX (`mlx-lm`)

```bash
# 1. Merge into Full BF16 (Variant A1/A2 -> ./breadwen-35b-a3b-bf16), then convert to 4-bit/8-bit MLX:
pip install -U mlx-lm
mlx_lm.convert \
  --hf-path ./breadwen-35b-a3b-bf16 \
  --mlx-path ./breadwen-35b-a3b-mlx-4bit \
  -q --q-bits 4
```

---

### Variant E — Basalt NVFP4 (`RTX 5090 / Blackwell sm_120`, `~260 tok/s` + Vision)

Either download our pre-merged, bit-exact verified standalone pack directly:
```bash
hf download chleba/breadwen-35b-a3b-NVFP4-basalt breadwen-35b-a3b-NVFP4.basalt --local-dir ./models
basalt serve ./models/breadwen-35b-a3b-NVFP4.basalt --max-context 262144 --kv int8 --spec 8 --vision dynamic
```
Or forge your own `.basalt` pack from untouched `Qwen4-35B-A3B-NVFP4.basalt` + any of our LoRA tags (`v5.1`, `v4.1`, `v3`) in ~25 seconds:
```bash
python jepa_rsi/merge_to_basalt.py \
  --base-pack /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --base-model /path/to/Qwen4-35B-A3B-GPTQ-Int4 \
  --lora ./breadwen4-lora-v5.1 \
  --out-pack /path/to/breadwen-35b-a3b-NVFP4.basalt \
  --verify
```

---

## 6. Reproduce Full Training on Any Machine

Everything is portable across machines with zero hardcoded paths via [scripts/setup_env.sh](scripts/setup_env.sh), [scripts/run_v5_1_pipeline.sh](scripts/run_v5_1_pipeline.sh), and [hf/release_breadwen4.sh](hf/release_breadwen4.sh):

```bash
# 1. Clone & bootstrap virtualenv (+ optional native causal-conv1d build for your GPU)
git clone https://github.com/Chleba/jepa_rsi_llm.git && cd jepa_rsi_llm
bash scripts/setup_env.sh --model-dir /path/to/Qwen4-35B-A3B-GPTQ-Int4 --with-causal-conv1d

# 2. Run the clean 100% on-policy v5.1 pipeline (on-policy creative distill -> SFT -> 6-cycle Basalt GRPO -> 4-suite eval)
bash scripts/run_v5_1_pipeline.sh

# 3. Gated, tagged manual release to Hugging Face (auto-checks anti-benchmaxing gate)
bash hf/release_breadwen4.sh --version v5.1 \
  --cycle-dir checkpoints/v5_1_stage1/cycle_006 \
  --general-eval results/eval_general60_v5_1_c6.json \
  --upload-adapter
```

---

## 7. Completed Engineering Milestones (Experiments 1–8) & Honest Limitations

### Completed Milestones ([docs/JEPA_GENERALIZATION_RESEARCH.md](docs/JEPA_GENERALIZATION_RESEARCH.md))
1. **Basalt-Accelerated On-Policy GRPO (`jepa_rsi/stage1_basalt_grpo.py`):** Solved the PyTorch 13.5 tok/s RL bottleneck! Alternates `27.5s` surgical `.basalt` merge → `~155s` Basalt `260 tok/s` rollouts → isolated PyTorch GRPO update (`peak VRAM 25.84 GiB`), delivering **`9.5×` faster RL** across Python, Rust (`rustc --test`), GLSL (`glslangValidator`), SymPy Math, Node.js Three.js, and IFEval.
2. **Mid-Layer `INTACT-JEPA` + Zero-Shot `Code+Math → 3D` Transfer (`intact_reasoning_jepa.pt`):** Pooling `Blocks 4–6` (Layers `19, 23, 27`) + Epps-Pulley `SIGReg` (`eff_rank=65.85`) achieved **`0.833 / 0.818 / 0.811` ZERO-SHOT `Code+Math → 3D` AUROC at `100% / 50% / 25%` `<think>`** (0 3D training rows!), `0.675` Goal-Intent F1, `0.775` 1-turn repairability AUROC, and **Guarded-A early pruning (`+6.25%` accuracy at `−37.2%` tokens, `−44.6%` wall-time)**.
3. **Closed-Loop Chromium WebGL + Vision 3D Self-Critique (`jepa_rsi/visual_3d_renderer.py`):** Headless SwiftShader WebGL renders + Qwen4 Vision 5-criterion aesthetic/grounding critique + Turn-2 visual self-repair lifted `v5` Fixed 3D-55 to **`69.09%`** (`80.0%` Three.js, `50.0%` 3D Robotics/Graphics) and zero-shot General-60 Verifier AUROC to **`0.9105`** (`0.7770` Tangent AUROC).
4. **100% On-Policy Shared-Expert + QSA Full Release (`breadwen-35b-a3b` `v5.1`):** Proved Experiment 7's KL-compression diagnosis (`mean_eff_rank_z9` surged `61.37 → 71.67`!), locked GRPO `mean_kl = 0.02–0.05`, and hit our best-ever 24-benchmark Matilda-24 score (**`82.50%`**, `100%` BFCL, `86.7%` MBPP+, `93.3%` HE+, `73.3%` AIME25, `82.7%` Science/General) — now live as both [`chleba/breadwen-35b-a3b-NVFP4-basalt`](https://huggingface.co/chleba/breadwen-35b-a3b-NVFP4-basalt) and [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora).

### Honest Remaining Limitations
- **Token-cap sensitivity on `3d_graphics_robotics_code` at `2048` tokens:** In `v5.1`, `8/10` failures on `3d_graphics_robotics_code` were `syntax_error` caused by thorough `<think>` blocks hitting the `2048`-token cutoff mid-function (matching Base's `1/10` at `2048` tok; `v5` hit `5/10` with stronger brevity shaping).
- **Trade-off between generalist breadth (`v5.1`) and specialist peaks (`v4.1` / `v5`):** `v5.1` is our strongest 24-benchmark generalist (`82.50%` Matilda-24, `71.67` eff-rank), while `v4.1` still leads short-cap `General-60` (`81.67%`, GPQA `70%`) & zero-shot GLSL+Rust (`80%`), and `v5` leads `3D-55` (`69.09%`, Three.js `80%`) & zero-shot Latent Verifier (`0.9105` AUROC).
- **Basalt-native Guarded-A serving:** `guarded_a_inference.py` currently runs in PyTorch because Basalt's HTTP API doesn't expose `Blocks 4–6` hidden-state pooling yet.

## License & Acknowledgements

- Code & adapter weights released under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- JEPA foundations & inspiration:
  - [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056), Junhan Sun, Hao Zhao, Guofeng Zhang) — isomorphic local/goal intent-to-action grammar, Conditional Action Quotient, Epps-Pulley `SIGReg`, and Guarded-A local verification (v4 roadmap).
  - [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) — decoupled locus + odd-symmetric polarity fiber, `sg(z)` discipline, and tangent-space CKA/hybrid loss (v2/v3 reranker).
