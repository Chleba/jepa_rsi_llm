# `jepa_rsi_llm` — Latent JEPA + Verifiable RSI Evaluation & Reference Framework

![JEPA-RSI Banner](assets/jepa_rsi_banner.png)

<p align="center">
  <a href="results/terminal_bench_2_1/TB21_PURE_WEIGHTS_REPORT.md"><strong>Terminal-Bench 2.1 Report (91.7%)</strong></a> ·
  <a href="results/matilda24_nemochonk/MATILDA24_FULL_V5_0_VS_BASE.md"><strong>Full Matilda-24 Report (95B v5.0)</strong></a> ·
  <a href="results/matilda24/MATILDA24_FULL_V5_4_REPORT.md"><strong>Full Matilda-24 Report (35B)</strong></a> ·
  <a href="https://huggingface.co/chleba/breadchonk-nano-95b"><strong>Hugging Face (`breadchonk-nano-95b`)</strong></a>
</p>

## Overview

`jepa_rsi_llm` pairs a detached Latent JEPA / Sequence-Aware **`MoJEPA v5`** (8-Focus-Master Mixture-of-JEPA) representation model with deterministic, execution-verified Recursive Self-Improvement (RSI) post-training—avoiding LLM-as-a-judge drift and catastrophic forgetting while distilling reasoning precision and conciseness permanently into standard model weights. This public repository provides the reference architecture components, deterministic zero-LLM-judge graders, and reproducible evaluation harnesses used to independently verify [`chleba/breadchonk-nano-95b`](https://huggingface.co/chleba/breadchonk-nano-95b) (**`v5.0`** and pinned `v4.0` / `v3.0`) against untouched base [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

> **Public vs. Private Scope:** The 95B scaling recipe, data curation and on-policy harvesting pipelines, `MoJEPA v5` Focus-Master / Temporal Step-PRM / Dual-Probe distillation schedules, orthogonal weight souping scripts, and final production hyperparameters are kept in a private repository maintained by **CHD Data s.r.o.** and can be shared privately with research teams for verification.

---

## Verified Results: `chleba/breadchonk-nano-95b` (`v5.0`, `v4.0`, `v3.0`) vs. Base `NemoChonk-Nano-95B`

![Breadchonk-Nano-95B v5.0 Promo Banner](assets/breadchonk_v5_0_promo_en.png)

All numbers below are evaluated strictly head-to-head on **pure baked model weights** (standard safetensors, zero custom inference plugins or runtime steering hooks, 100% deterministic zero-LLM-judge graders).

### 1. Terminal-Bench 2.1 (`TB21-Eval-24`, Harbor `v0.31.0` + `terminus-2`)

Evaluated on a deterministic **24-task stratified subset** of `terminal-bench/terminal-bench-2-1` spanning 13 categories (19 medium, 4 hard, 1 easy; 0 GPU tasks; `agent_timeout <= 1200s`; exact task list in [`results/terminal_bench_2_1/split_plan.json`](results/terminal_bench_2_1/split_plan.json)), using `reasoning_effort="max"` and `temperature=1.0`.

Because Mistral v15 natively **preserves `[THINK]...[/THINK]` history across multi-turn tool calls** (whereas Harbor's `terminus-2` defaults to `interleaved_thinking=false`), we report **both** the canonical Mistral v15 preserved-thinking comparison (`--ak interleaved_thinking=true`) and the legacy stripped-thinking comparison:

| Model (Pure Baked Weights · Identical Harbor `terminus-2` Setup) | Preserved `[THINK]` | Pass Rate | Absolute Δ vs Base | Paired W / L / T vs Base | Timeouts | Total Output Tokens | Input/KV Tokens | Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `mistralai/NemoChonk-Nano-95B-A7B-Preview` | **Yes** (`true`) | `17 / 24` (`70.8%`) | baseline | — | `7` | `369,545` | `6,199,541` | `48m 27s` |
| `chleba/breadchonk-nano-95b` (`v3.0`, tag `v3.0`) | **Yes** (`true`) | `20 / 24` (`83.3%`) | `+12.5 pp` | `4W / 1L / 19T` | `2` (`−71.4%`) | `242,177` (`−34.5%`) | `3,517,100` (`−43.3%`) | `32m 28s` |
| `chleba/breadchonk-nano-95b` (`v4.0`, tag `v4.0`) | **Yes** (`true`) | `21 / 24` (`87.5%`) | `+16.7 pp` | `5W / 1L / 18T` | `1` (`−85.7%`) | **`184,345` (`−50.1%`)** | **`2,593,420` (`−58.2%`)** | `33m 17s` |
| **`chleba/breadchonk-nano-95b` (`v5.0`, `main`)** | **Yes** (`true`) | **`22 / 24` (`91.67%`!)** | **`+20.8 pp`** | **`5W / 0L / 19T` (0 regressions!)** | **`1` (`−85.7%`)** | **`195,456` (`−47.1%`)** | **`3,072,829` (`−50.4%`)** | **`36m 26s`** |
| *Base `NemoChonk-Nano-95B` (legacy stripped)* | *No (`false`)* | *`12 / 24` (`50.0%`)* | *baseline* | *—* | *`12`* | *`300,545`* | *—* | *`58m 17s`* |
| *`chleba/breadchonk-nano-95b` (`v3.0`, legacy stripped)* | *No (`false`)* | *`21 / 24` (`87.5%`)* | *`+37.5 pp`* | *`9W / 0L / 15T`* | *`3` (`−75.0%`)* | *`255,854` (`−14.9%`)* | *—* | *`35m 02s`* |
| *`chleba/breadchonk-nano-95b` (`v4.0`, legacy stripped)* | *No (`false`)* | *`20 / 24` (`83.3%`)* | *`+33.3 pp`* | *`8W / 0L / 16T`* | *`4` (`−66.7%`)* | *`268,619` (`−10.6%`)* | *—* | *`~36m`* |

- Under canonical Mistral v15 preserved thinking, **`v5.0` reaches `22 / 24` (`91.67%`, `5W / 0L` vs. Base — zero regressions!)**, uniquely solving `adaptive-rejection-sampler` and fixing both `pytorch-model-cli` and `sparql-university`. Full 24-task paired breakdown: [`results/terminal_bench_2_1/TB21_PURE_WEIGHTS_REPORT.md`](results/terminal_bench_2_1/TB21_PURE_WEIGHTS_REPORT.md).

### 2. Full 24/24 Matilda-24 (`n = 2,396`, Unseen), Held-Out Frontier Suites & Fixed 3D-55 (`n = 55`)

| Benchmark Suite (`temp=1.0`, Zero LLM Judge) | Base `NemoChonk-95B` | `breadchonk v3.0` | `breadchonk v4.0` | **`breadchonk v5.0` (`main`)** | **Δ (`v5.0` vs Base)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Matilda-24 Macro-24 (`n = 2,396`)** | `83.74%` | `84.90%` | `84.84%` | **`85.33%` (RECORD!)** | **`+1.59 pp`** *(95% CI `[+0.45, +2.70]`)* |
| **Full Matilda-24 Micro (`n = 2,396`)** | `83.60%` (`2,003`) | `84.85%` (`2,033`) | `84.77%` (`2,031`) | **`85.18%` (`2,041`, RECORD!)** | **`+1.58 pp` (`+38` solved)** |
| **Full Matilda-24 Avg Output Tokens** | `1,446` | `975` (`−32.5%`) | `907` (`−37.2%`) | **`892` (`−38.3%`, FASTEST!)** | **`−554 tok`** |
| &nbsp;&nbsp;↳ **Maths (`5` benchmarks)** | `90.2%` | **`91.7%`** | `91.1%` | **`90.5%`** | **`+0.3 pp`** (`TheoremQA 81.0% [+4.0]`, `AIME 93.3%`, `HMMT 93.3%`) |
| &nbsp;&nbsp;↳ **Code & Tools (`5` benchmarks)** | `84.8%` | `89.2%` | **`90.4%`** | **`88.0%`** | **`+3.1 pp`** (`LCB 73.8% [+12.5]`, `HE+ 95.1% [+7.9]`, `MBPP+ 95.0%`) |
| &nbsp;&nbsp;↳ **Science & General (`5` benchmarks)** | `79.1%` | `79.4%` | `79.8%` | **`80.1%` (RECORD!)** | **`+1.0 pp`** (`SuperGPQA 67.5% [+4.2]`, `SciBench 76.0% [+3.0]`, `Global-MMLU 92.0%`) |
| &nbsp;&nbsp;↳ **Professional (`3` benchmarks)** | `84.5%` | `83.2%` | `82.5%` | **`85.9%` (RECORD!)** | **`+1.4 pp`** (`LegalBench 91.7% [+4.2]`, `FinQA 71.0% [+2.0]`, `MedQA 95.0%`) |
| &nbsp;&nbsp;↳ **Reasoning (`2` benchmarks)** | `68.9%` | `70.5%` | **`73.1%`** | **`72.2%`** | **`+3.3 pp`** (`ZebraLogic 98.8%` RECORD, `BBEH 45.7% [+5.4]`) |
| &nbsp;&nbsp;↳ **Instructions & Long Ctx (`4` benchmarks)** | `87.0%` | `86.4%` | `84.1%` | **`88.3%` (RECORD!)** | **`+1.2 pp`** (`IFEval 88.3%`, `LongBench v2 68.8% [+4.2]`, `RULER 100.0%`) |
| **Held-Out OpenFrontier-120 (`n = 120`, 4.6K)** | `29.2%` (`35/120`) | `30.0%` (`36/120`) | **`33.3%` (`40/120`)** | `30.0%` (`36/120`) | **`+0.8 pp`** (`of_low_refusal 100%`, `of_abstention 75%`) |
| **Held-Out 8K CUDA/Triton Kernel-24 (`n = 24`)** | `0.0%` (`0/24`) | `8.3%` (`2/24`) | **`16.7%` (`4/24`)** | **`12.5%` (`3/24`)** | **`+12.5 pp`** |
| **Fixed 3D-55 (`n = 55`, Node Three.js + Python)** | `96.4%` (`53/55`) | **`96.4%` (`53/55`)** | `94.5%` (`52/55`) | `92.7%` (`51/55`) | `-3.6 pp` (`100%` Solid & Spatial, `93.3%` Three.js) |

Full 24-benchmark paired reports: [`results/matilda24_nemochonk/MATILDA24_FULL_V5_0_VS_BASE.md`](results/matilda24_nemochonk/MATILDA24_FULL_V5_0_VS_BASE.md) (**`v5.0`**, default), [`results/matilda24_nemochonk/MATILDA24_FULL_V4_0_VS_BASE.md`](results/matilda24_nemochonk/MATILDA24_FULL_V4_0_VS_BASE.md) (`v4.0`), and [`results/matilda24_nemochonk/MATILDA24_FULL_V3_1_SOUP_VS_BASE.md`](results/matilda24_nemochonk/MATILDA24_FULL_V3_1_SOUP_VS_BASE.md) (`v3.0`).
*(Earlier 35B reference proof on Qwen4-35B-A3B: [`results/matilda24/MATILDA24_FULL_V5_4_REPORT.md`](results/matilda24/MATILDA24_FULL_V5_4_REPORT.md).)*

---

## Reproducing the Evaluations Against Hugging Face

### 1. Serve `chleba/breadchonk-nano-95b` (`vLLM`, `llama.cpp`, or `BreadGin`)

> **Canonical Mistral v15 `chat_template.jinja` Included:** `chleba/breadchonk-nano-95b` ships the official `mistral-common` v15 `chat_template.jinja` preserving `[THINK]...[/THINK]` across multi-turn tool calls by default. For `llama.cpp` / GGUF, launch with `--jinja --reasoning-format deepseek --reasoning-effort high` (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`).

```bash
# Option A: Standard vLLM (H100 / H200 / Blackwell)
vllm serve chleba/breadchonk-nano-95b \
  --tokenizer-mode mistral \
  --served-model-name breadchonk-nano-95b \
  --port 8000

# Option B: Native Rust+CUDA BreadGin (https://github.com/Chleba/breadgin)
hf download chleba/breadchonk-nano-95b --local-dir ./models/breadchonk-nano-95b
breadgin serve --model-dir ./models/breadchonk-nano-95b \
  --served-model-name breadchonk-nano-95b --parallel auto --port 8000
```

### 2. Run Terminal-Bench 2.1 (`TB21-Eval-24`)

```bash
uv tool install harbor
MODEL_NAME=breadchonk-nano-95b JOB_NAME=breadchonk_v5_0 bash scripts/eval_terminal_bench_2_1.sh
```

*(Defaults to `INTERLEAVED_THINKING=true` matching official Mistral v15; set `INTERLEAVED_THINKING=false` to reproduce legacy stripped-thinking runs.)*

Repeat with `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MODEL_NAME=nemochonk-base-95b`) for an exact paired baseline.

### 3. Run Full Matilda-24 (`n = 2,396`, Deterministic Graders)

```bash
bash scripts/setup_machine.sh
PYTHON_BIN=.venv-v54/bin/python API_BASE=http://127.0.0.1:8000/v1 LABEL=breadchonk_v5_0 \
  bash scripts/run_matilda24_eval.sh
```

---

## Repository Structure

```text
jepa_rsi_llm/
├── configs/example_eval.yaml                  # Sanitized evaluation config template
├── jepa_rsi/
│   ├── eval_matilda24.py                      # Resumable OpenAI-compatible Matilda-24 evaluator
│   ├── matilda_graders.py                     # 100% deterministic zero-LLM-judge graders (24 suites)
│   ├── prepare_matilda24.py                   # Reproducible Matilda-24 dataset builder
│   ├── verifier.py                            # Python / SymPy / Rust / GLSL / Three.js verifiers
│   ├── eval_three_nicefy.py                   # Headless Node.js Three.js evaluator
│   ├── rollout_backends.py                    # OpenAI-compatible HTTP client
│   ├── rewards_v54.py                         # Reference deadzone + anti-loop reward
│   ├── dry_test_optimizer.py                  # Analytical BF16 ULP dry-test utility
│   └── intact_reasoning_jepa.py               # Reference detached JEPA verifier module
├── results/
│   ├── terminal_bench_2_1/                    # TB21-Eval-24 split manifest + pure-weight summaries
│   ├── matilda24_nemochonk/                   # Full 24/24 Matilda-24 paired reports (95B v5.0/v4.0/v3.0)
│   └── matilda24/                             # Full 24/24 Matilda-24 paired report (35B)
├── scripts/
│   ├── eval_terminal_bench_2_1.sh             # Reproducible Harbor terminus-2 TB21-Eval-24 runner
│   ├── run_matilda24_eval.sh                  # Reproducible Matilda-24 runner
│   └── setup_machine.sh                       # Portable Python venv bootstrap
└── docs/MERGE_AND_DEPLOYMENT.md               # Deployment guide
```

---

## Where to find us

- **Website:** [chdata.cz](https://chdata.cz) (CHD Data s.r.o.)
- **LinkedIn:** [Lukas Franek (Chleba)](https://www.linkedin.com/in/lukas-franek-82120423/)
- **GitHub:** [github.com/Chleba](https://github.com/Chleba)
- **Hugging Face:** [huggingface.co/chleba](https://huggingface.co/chleba)

**Need even more efficiency or domain-specific accuracy?** The open releases are production-ready. Our enterprise versions at [**CHD Data s.r.o.**](https://chdata.cz) go further — fewer thinking tokens still, custom Latent JEPA post-training and online adaptation tuned to your exact workload, and native on-premise inference deployment so your data never leaves your network. Built for AI labs, inference providers, and enterprises running models at scale. Deployed on your infrastructure, or in the cloud and region you choose. [**Talk to our team → info@chdata.cz**](mailto:info@chdata.cz)

## License

- Repository source code: **Apache 2.0** ([LICENSE](LICENSE)).
- Released `breadchonk-nano-95b` and `breadchonk-nano-95b-lora` weights: **Mistral 5 Ecosystem Open-Weight License** (see `LICENSE.md` in the Hugging Face model repositories; Attribution notice: `2026 - Mistral`).

## Citation

```bibtex
@misc{jepa_rsi_chdata_2026,
  title     = {JEPA-RSI: Native Latent JEPA + Verifiable Recursive Self-Improvement},
  author    = {Lukas Franek and {CHD Data s.r.o.}},
  year      = {2026},
  url       = {https://chdata.cz},
}
```
