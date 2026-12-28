# Full 24/24 Matilda-24 & Held-Out Frontier Report — `breadchonk-nano-95b` (`v4.0`) vs. Base `NemoChonk-Nano-95B`

> **Evaluation Mode:** `100%` Pure Baked Weights (standard safetensors, zero custom inference plugins or runtime steering hooks, deterministic zero-LLM-judge graders, `temp=1.0, top_p=0.95, top_k=20`, thinking ON).  
> **Paired Questions Evaluated:** `2,396` across `24/24` unseen Matilda-24 benchmarks + `120` held-out OpenFrontier-120 + `24` 8K CUDA/Triton Kernel-24 + `55` Fixed 3D-55 (`n = 2,595` paired tasks total).

---

## 1. Headline Summary (Pure Baked Weights)

| Suite (`n`, 100% Unseen, Deterministic Graders) | Base `NemoChonk-95B` | `breadchonk v3.0` (tag `v3.0`) | **`breadchonk v4.0` (`main`)** | **Δ (`v4.0` vs Base)** | **Δ (`v4.0` vs `v3.0`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Matilda-24 Macro-24 (`n = 2,396`)** | `83.74%` | **`84.90%`** | `84.84%` | **`+1.10 pp`** | `-0.06 pp` |
| **Full Matilda-24 Micro (`n = 2,396`)** | `83.60%` (`2,003`) | **`84.85%`** (`2,033`) | `84.77%` (`2,031`) | **`+1.17 pp` (`+28`)** | `-0.08 pp` (`-2`) |
| **Full Matilda-24 Avg Output Tokens** | `1,445.6` | `975.4` (`-32.5%`) | **`907.2` (`-37.2%`!)** | **`-538.4 tok`** | **`-68.2 tok (-7.0%)`** |
| **Full Matilda-24 Fail Cap-Hits** | `176` | `93` (`-47.2%`) | **`74` (`-58.0%`!)** | **`-102 caps`** | **`-19 caps`** |
| **Matilda Gate-11 (`n = 958`: Hardest 11)** | `79.87%` | `81.29%` | **`82.04%` (RECORD!)** | **`+2.17 pp`** *(CI `[+0.20, +4.11]`)* | **`+0.75 pp`** |
| **Held-Out OpenFrontier-120 (`n = 120`, 4.6K)** | `29.17%` (`35/120`) | `30.00%` (`36/120`) | **`33.33%` (`40/120`)** | **`+4.16 pp`** | **`+3.33 pp` (`4W/0L`, CI `[+0.83, +6.67]`)** |
| **Held-Out 8K CUDA/Triton Kernel-24 (`n = 24`)** | `0.0%` (`0/24`) | `8.3%` (`2/24`) | **`16.7%` (`4/24`, `2×`)** | **`+16.7 pp`** | **`+8.3 pp` (`3W/1L`)** |
| **Fixed 3D-55 (`n = 55`, Node Three.js + Python)** | `96.4%` (`53/55`) | **`96.4%` (`53/55`)** | `94.5%` (`52/55`) | `-1.8 pp` | `-1.8 pp` (`100%` Three.js/Solid/Spatial) |

---

## 2. Complete 24/24 Paired Matilda-24 Breakdown (`n = 2,396`, Pure Baked Weights)

| Benchmark (`n`) | Base `NemoChonk-Nano-95B` | **`breadchonk v4.0` (Pure)** | **Local Δ** | Status |
| :--- | :---: | :---: | :---: | :---: |
| ***Maths (avg of 5)*** | ***`90.2%`*** | ***`91.1%`*** | ***`+0.9%`*** | — |
| AIME 2025 (`n=30`) | `93.3%` | **`96.7%`** | **`+3.3%`** | *(100% unseen)* |
| HMMT 2025 (`n=30`) | `93.3%` | **`93.3%`** | `+0.0%` | *(100% unseen)* |
| MATH-500 (`n=150`) | `96.0%` | `95.3%` | `-0.7%` | *(100% unseen)* |
| MGSM (`n=90`) | `91.1%` | **`91.1%`** | `+0.0%` | *(100% unseen)* |
| TheoremQA (`n=100`) | `77.0%` | **`79.0%`** | **`+2.0%`** | *(100% unseen)* |
| ***Code and tools (avg of 5 — 5/5 Sweep!)*** | ***`84.8%`*** | ***`90.4%`*** | ***`+5.5%`*** | — |
| BFCL (`n=90`) | `91.1%` | **`92.2%`** | **`+1.1%`** | *(100% unseen)* |
| CRUXEval (`n=100`) | `92.0%` | **`93.0%`** | **`+1.0%`** | *(100% unseen)* |
| HumanEval+ (`n=164`) | `87.2%` | **`95.7%`** | **`+8.5%`** | *(100% unseen)* |
| LiveCodeBench (`n=80`) | `61.2%` | **`75.0%`** | **`+13.8%`** | *(100% unseen)* |
| MBPP+ (`n=120`) | `92.5%` | **`95.8%`** | **`+3.3%`** | *(100% unseen)* |
| ***Science and general knowledge (avg of 5)*** | ***`79.1%`*** | ***`79.8%`*** | ***`+0.6%`*** | — |
| GPQA Diamond (`n=198`) | `81.3%` | **`81.3%`** | `+0.0%` | *(100% unseen)* |
| SciBench (`n=100`) | `73.0%` | **`77.0%`** | **`+4.0%`** | *(100% unseen)* |
| SuperGPQA (`n=120`) | `63.3%` | **`65.8%`** | **`+2.5%`** | *(100% unseen)* |
| MMLU-Pro (`n=140`) | `85.0%` | **`85.7%`** | **`+0.7%`** | *(100% unseen)* |
| Global-MMLU (`n=100`) | `93.0%` | `89.0%` | `-4.0%` | *(100% unseen)* |
| ***Professional (avg of 3)*** | ***`84.5%`*** | ***`82.5%`*** | ***`-2.0%`*** | — |
| FinQA (`n=100`) | `69.0%` | `68.0%` | `-1.0%` | *(100% unseen)* |
| LegalBench (`n=96`) | `87.5%` | `85.4%` | `-2.1%` | *(100% unseen)* |
| MedQA (`n=100`) | `97.0%` | `94.0%` | `-3.0%` | *(100% unseen)* |
| ***Reasoning (avg of 2)*** | ***`68.9%`*** | ***`73.1%`*** | ***`+4.3%`*** | — |
| BBEH (`n=92`) | `40.2%` | **`50.0%`** | **`+9.8%`** | *(100% unseen)* |
| ZebraLogic (`n=80`) | `97.5%` | `96.2%` | `-1.2%` | *(100% unseen)* |
| ***Instructions, long context and reading (avg of 4)*** | ***`87.0%`*** | ***`84.1%`*** | ***`-2.9%`*** | — |
| IFEval (`n=120`) | `87.5%` | `80.0%` | `-7.5%` | *(100% unseen)* |
| LongBench v2 (`n=48`) | `64.6%` | `60.4%` | `-4.2%` | *(100% unseen)* |
| RULER (`n=48`) | `100.0%` | **`100.0%`** | `+0.0%` | *(100% unseen)* |
| Belebele (`n=100`) | `96.0%` | **`96.0%`** | `+0.0%` | *(100% unseen)* |
| ***Average (24 benchmarks)*** | ***`83.74%`*** | ***`84.84%`*** | ***`+1.10%`*** | `95% CI [-0.01, +2.23]` |

**Win / Loss / Tie across 24 benchmarks:** **`11` wins / `8` losses / `5` ties**.

---

## 3. Held-Out Frontier Suites: OpenFrontier-120 & 8K CUDA/Triton Kernel-24

Evaluated on 120 strictly disjoint held-out tasks carved out prior to training (100% deterministic AST/compiler/`g++`/`bash -n`/diff/SymPy/abstention graders, zero LLM judge):

| Held-Out Slice (`n`, Pure Baked Weights) | Base `NemoChonk-95B` | `breadchonk v3.0` | **`breadchonk v4.0`** | Δ vs Base / vs `v3.0` |
| :--- | :---: | :---: | :---: | :---: |
| **OpenFrontier-120 Total (`n=120`, 4.6K cap)** | `29.2%` (`35/120`) | `30.0%` (`36/120`) | **`33.3%` (`40/120`)** | **`+4.2%` / `+3.3%` (`4W/0L`)** |
| &nbsp;&nbsp;↳ `of_swe_cli` (`n=24`) | `20.8%` (`5/24`) | `29.2%` (`7/24`) | **`37.5%` (`9/24`)** | **`+16.7%` / `+8.3%`** |
| &nbsp;&nbsp;↳ `of_low_refusal` (`n=12`) | `100.0%` (`12/12`) | `91.7%` (`11/12`) | **`100.0%` (`12/12`)** | `0.0%` / **`+8.3%`** |
| &nbsp;&nbsp;↳ `of_cyber` (`n=24`) | `12.5%` (`3/24`) | `8.3%` (`2/24`) | **`12.5%` (`3/24`)** | `0.0%` / **`+4.2%`** |
| &nbsp;&nbsp;↳ `of_abstention` (`n=12`) | `75.0%` (`9/12`, `719` tok) | `83.3%` (`10/12`, `329` tok) | **`83.3%` (`10/12`, `231` tok)** | **`+8.3%` (`-68%` tok!)** / `0.0%` |
| **Non-Truncated 8K CUDA/Triton Kernel-24 (`n=24`)** | `0.0%` (`0/24`) | `8.3%` (`2/24`) | **`16.7%` (`4/24`)** | **`+16.7%` / `+8.3%` (`2×` `v3.0`)** |

---

## 4. Fixed 3D-55 (`n = 55`, Deterministic Node.js Three.js + Python Graders)

| 3D Sub-Suite (`n`) | Base `NemoChonk-95B` | `breadchonk v3.0` | **`breadchonk v4.0`** |
| :--- | :---: | :---: | :---: |
| **3D Solid Geometry (`n=15`)** | `100.0%` (`15/15`) | `100.0%` (`15/15`) | **`100.0%` (`15/15`)** |
| **3D Spatial Rotation (`n=15`)** | `100.0%` (`15/15`) | `100.0%` (`15/15`) | **`100.0%` (`15/15`)** |
| **Three.js Verified Scene Code (`n=15`)** | `100.0%` (`15/15`) | `100.0%` (`15/15`) | **`100.0%` (`15/15`)** |
| **3D Graphics & Robotics Code (`n=10`)** | `80.0%` (`8/10`) | `80.0%` (`8/10`) | `70.0%` (`7/10`) |
| ***Fixed 3D-55 Total (`n=55`)*** | `96.4%` (`53/55`) | **`96.4%` (`53/55`)** | `94.5%` (`52/55`) |

*Prior `v3.0` paired Matilda-24 archive: [`MATILDA24_FULL_V3_1_SOUP_VS_BASE.md`](./MATILDA24_FULL_V3_1_SOUP_VS_BASE.md).*
