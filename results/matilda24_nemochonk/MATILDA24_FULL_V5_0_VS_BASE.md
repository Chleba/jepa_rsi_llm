# Matilda-24 Paired Benchmark Report: Untouched Base `NemoChonk-Nano-95B` vs. `breadchonk-nano-95b` `v5.0` (Pure Baked Weights)

- **Paired questions evaluated:** `2,396` across `24/24` benchmarks in the exact same local harness (`temp=1.0`, thinking ON, strict deterministic grading, **0 LLM judge**, `jepa_mode="off"` pure baked weights).
- **Headline:** **`85.33%` Macro (`+1.59%`, `95% CI [+0.45%, +2.70%]`)**, **`85.18%` Micro (`2,041 / 2,396`, `+38` net solved)**, **6 / 6 category pillars positive vs. Base**, **`892.0` avg completion tokens (`−38.3%` vs. Base `1,445.6`)**.

| Benchmark (`n`) | Base `NemoChonk-Nano-95B` (local) | **`breadchonk v5.0` (Pure Baked Weights)** | **Paired Local Δ** | Unseen Status |
| :--- | :---: | :---: | :---: | :---: |
| ***Maths (avg of 5)*** | ***`90.2%`*** | ***`90.5%`*** | ***`+0.3%`*** | — |
| AIME 2025 (`n=30`) | `93.3%` | **`93.3%`** | **`+0.0%`** | *(100% unseen)* |
| HMMT 2025 (`n=30`) | `93.3%` | **`93.3%`** | **`+0.0%`** | *(100% unseen)* |
| MATH-500 (`n=150`) | `96.0%` | `94.7%` | `-1.3%` | *(100% unseen)* |
| MGSM (`n=90`) | `91.1%` | `90.0%` | `-1.1%` | *(100% unseen)* |
| TheoremQA (`n=100`) | `77.0%` | **`81.0%`** | **`+4.0%`** | *(100% unseen)* |
| ***Code and tools (avg of 5)*** | ***`84.8%`*** | ***`88.0%`*** | ***`+3.1%`*** | — |
| BFCL (`n=90`) | `91.1%` | `88.9%` | `-2.2%` | *(100% unseen)* |
| CRUXEval (`n=100`) | `92.0%` | `87.0%` | `-5.0%` | *(100% unseen)* |
| HumanEval+ (`n=164`) | `87.2%` | **`95.1%`** | **`+7.9%`** | *(100% unseen)* |
| LiveCodeBench (`n=80`) | `61.2%` | **`73.8%`** | **`+12.5%`** | *(100% unseen)* |
| MBPP+ (`n=120`) | `92.5%` | **`95.0%`** | **`+2.5%`** | *(100% unseen)* |
| ***Science and general knowledge (avg of 5)*** | ***`79.1%`*** | ***`80.1%`*** | ***`+1.0%`*** | — |
| GPQA Diamond (`n=198`) | `81.3%` | `80.8%` | `-0.5%` | *(100% unseen)* |
| SciBench (`n=100`) | `73.0%` | **`76.0%`** | **`+3.0%`** | *(100% unseen)* |
| SuperGPQA (`n=120`) | `63.3%` | **`67.5%`** | **`+4.2%`** | *(100% unseen)* |
| MMLU-Pro (`n=140`) | `85.0%` | `84.3%` | `-0.7%` | *(100% unseen)* |
| Global-MMLU (`n=100`) | `93.0%` | `92.0%` | `-1.0%` | *(100% unseen)* |
| ***Professional (avg of 3)*** | ***`84.5%`*** | ***`85.9%`*** | ***`+1.4%`*** | — |
| FinQA (`n=100`) | `69.0%` | **`71.0%`** | **`+2.0%`** | *(100% unseen)* |
| LegalBench (`n=96`) | `87.5%` | **`91.7%`** | **`+4.2%`** | *(100% unseen)* |
| MedQA (`n=100`) | `97.0%` | `95.0%` | `-2.0%` | *(100% unseen)* |
| ***Reasoning (avg of 2)*** | ***`68.9%`*** | ***`72.2%`*** | ***`+3.3%`*** | — |
| BBEH (`n=92`) | `40.2%` | **`45.7%`** | **`+5.4%`** | *(100% unseen)* |
| ZebraLogic (`n=80`) | `97.5%` | **`98.8%`** | **`+1.2%`** | *(100% unseen)* |
| ***Instructions, long context and reading (avg of 4)*** | ***`87.0%`*** | ***`88.3%`*** | ***`+1.2%`*** | — |
| IFEval (`n=120`) | `87.5%` | **`88.3%`** | **`+0.8%`** | *(100% unseen)* |
| LongBench v2 (`n=48`) | `64.6%` | **`68.8%`** | **`+4.2%`** | *(100% unseen)* |
| RULER (`n=48`) | `100.0%` | **`100.0%`** | **`+0.0%`** | *(100% unseen)* |
| Belebele (`n=100`) | `96.0%` | **`96.0%`** | **`+0.0%`** | *(100% unseen)* |
| ***Average (24 benchmarks)*** | ***`83.74%`*** | ***`85.33%`*** | ***`+1.59%`*** | `95% CI [+0.45, +2.70]` |

**Win / Loss / Tie across 24 benchmarks:** **`12` wins / `8` losses / `4` ties** · **6 / 6 pillars positive vs. Base**.
