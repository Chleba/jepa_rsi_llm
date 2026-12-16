# Tier 1 Engineering Runbook: Lifting Hard Algorithms & Olympiad Math (`jepa_rsi` v3)

> **Audience:** Autonomous coding agents and engineers executing Tier 1 of [ROADMAP.md](../ROADMAP.md) on a single RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Every invariant, schema, command, and verification gate is written out explicitly so any model can execute this plan cleanly without re-hitting v1/v2 failure modes.

---

## 0. Diagnosis: Starting State (v2) & Why Tier 1 Is Needed

Confirmed v2 held-out results (`checkpoints/v2_stage1/cycle_004/`, 104 unseen tasks, `reasoning_effort=low`, `max_new_tokens=640`, `temp=0.6`):

| Benchmark | `n` | Base `pass@1` | v2 `pass@1` | Delta | Base `pass@4` | v2 `pass@4` | Root Cause / Tier 1 Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Overall (104)** | 104 | 53.61% | **65.87%** | **+12.26%** | 67.31% | **77.88%** | Strong baseline (`p = 0.0031`) |
| HumanEval+ | 25 | 86.0% | **90.0%** | +4.0% | 92.0% | **100.0%** | **Preserve** (`>= 88%` pass@1) |
| MBPP+ | 57 | 45.6% | **68.0%** | +22.4% | 66.7% | **82.5%** | **Preserve** (`>= 66%` pass@1) |
| **LiveCodeBench v6** | **18** | **45.8%** | **40.3%** | **−5.6%** | **50.0%** | **50.0%** | **Only 18 LCB SFT rows** (of 102 train tasks); `low`-effort 640-tok truncation |
| **AIME 2025** | **4** | **0.0%** | **0.0%** | 0.0% | **0.0%** | **0.0%** | **Only 2 AIME SFT rows**; Olympiad math needs `reasoning_effort=high` + 2k tokens |
| **Zero-Exec Rerank** | 104 | — | `bo4_ver=72.12%` | — | — | `bo4_dual=70.19%` | Uncalibrated fixed 65/35 blend (`ver AUROC 0.857` vs `tan AUROC 0.770`) |

### Four Concrete Gaps Tier 1 Fixes
1. **Symbolic math equivalence:** `jepa_rsi/verifier.py:verify_math_boxed` only does string/Fraction/float equality — it fails on algebraically equivalent LaTeX expressions (`\frac{\sqrt{2}}{2}` vs `1/\sqrt{2}`, `2\pi/3` vs `\frac{2}{3}\pi`, `(x+1)^2` vs `x^2+2x+1`) needed for MATH-500 (Levels 4–5).
2. **Hard-task verified data starvation:** `data/verified_sft.jsonl` has 485 MBPP+/HumanEval+ rows vs only 18 LCB and 2 AIME rows. We need sandbox-verified `high`-effort traces on LiveCodeBench v6 (102 train tasks), AIME 2024+2025 (train), and MATH (Levels 4–5 train).
3. **Single reasoning-effort budget (`low` / 640 tok):** Training solely on `low`-effort short traces compresses `<think>` too aggressively for contest algorithms and Olympiad math. Training **jointly** on `low` (fast crisp coding ≤ 640 tok) and `high` (deep contest/math ≤ 2048 tok) gives both speed and depth.
4. **Uncalibrated latent reranker blend:** Replace hardcoded `0.65 / 0.35` in `eval_rsi.py` with a 5-fold cross-validated 2-weight logistic combiner (`w_ver * logit(p_ver) + w_tan * z_margin`) saved inside `contrastive_jepa_verifier.pt`.

---

## 1. Non-Negotiable Invariants (DO NOT VIOLATE)

Any agent executing this plan **MUST** enforce all 8 rules:

1. **Never modify base weights in place:** `models/Qwen4-35B-A3B-GPTQ-Int4` and `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt` are strictly read-only. Never write into them.
2. **Never break v2 checkpoints:** Save all Tier 1 artifacts under new directories (`checkpoints/v3_sft/`, `checkpoints/v3_stage1/`, `data/tier1_*`, `results/eval_v3_*`). Never overwrite `checkpoints/v2_stage1/cycle_004/`.
3. **Zero validation leakage:** Before admitting ANY task or distilled trace to training, assert `task_id not in val_task_ids` AND deduplicate normalized prompt text against `data/tasks_val.jsonl` (and any new MATH-500 val split).
4. **100% deterministic verification before admission:** Every single SFT trace (on-policy or teacher-distilled) MUST pass `verify_task()` (real Python subprocess sandbox or `sympy` symbolic math verifier). Never admit unverified text.
5. **Strict `detach_state=True` (`sg(z_b)`):** Never inject JEPA or verifier gradients into Qwen4's residual stream. Only KL-anchored SFT and GRPO update the 10-layer QSA LoRA weights.
6. **Preserve `<think>` / `</think>` tokens:** Always decode with `decode_qwen4_completion()` in `jepa_rsi/qwen4_loader.py` (never `skip_special_tokens=True`).
7. **Always keep KL anchor (`kl_coef >= 0.05` in SFT, `>= 0.08` in GRPO):** This is what prevents MBPP+/LCB/MATH from degrading HumanEval+.
8. **Environment:** Always run Python commands with `/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python` (has `torch 2.11.0+cu128`, `fla 0.6.1`, `causal_conv1d 1.7.0` for `sm_120`, `sympy 1.14.0`, `datasets 4.8.5`). Never use `glm53f-sm80` or `nvidia/OpenCodeReasoning-2`.

---

## 2. Architecture & Data Schemas

### Task Record Schema (`data/tasks_train_tier1.jsonl`, `data/tasks_val_tier1.jsonl`)
Every line is a JSON object compatible with `jepa_rsi/verifier.py:verify_task`:
```json
{
  "task_id": "math_l45_train_0001",
  "source": "math_l45",
  "domain": "math_boxed",
  "difficulty": "level_5",
  "recommended_effort": "high",
  "system_prompt": "You are an International Mathematical Olympiad gold medalist...",
  "prompt": "Find all real numbers x such that ...",
  "ground_truth": "\\frac{3\\sqrt{2}}{4}"
}
```
Supported `domain` values:
- `"python_assert"` (`test_code`, `entry_point`, optional `code_prefix`, optional `canonical_solution`)
- `"python_io"` (`io_tests`, optional `entry_point`)
- `"math_boxed"` (`ground_truth` — verified via exact normalization + `sympy` symbolic equivalence)

### Distilled Trace Schema (`data/tier1_distill_verified.jsonl`)
Compatible directly with `jepa_rsi/build_verified_sft.py --extra-distill-jsonl`:
```json
{
  "task_id": "lcb_v6_0012",
  "source": "livecodebench_v6",
  "reasoning_effort": "high",
  "teacher": "qwen4-35b-a3b-high-pass16",
  "completion": "<think>\n...\n</think>\n```python\n...\n```",
  "passed": true,
  "reward": 1.0,
  "elapsed_s": 0.14
}
```

---

## 3. Step-by-Step Execution Plan & Verification Gates

### Phase 1A — Upgrade `jepa_rsi/verifier.py` with `sympy` Symbolic Math Verifier
**Files modified:** `jepa_rsi/verifier.py`

1. Add a deterministic, timeout-safe `sympy` algebraic equivalence path inside `verify_math_boxed()`:
   - **Fast path (exact):** Existing `_norm_math_ans()` handles plain integers, fractions, decimals, and normalized strings in `< 0.1 ms`.
   - **LaTeX canonicalizer (`_latex_to_sympy_str`):** Strips `\left`, `\right`, `\!`, `\,`, `\;`, `\text{...}`, `\mathrm{...}`, `\mathbf{...}`, `\boxed{...}`, `$`, trailing `.`; converts `\dfrac`/`\tfrac`/`\frac{a}{b}` (with balanced-brace parsing, supporting nested fractions!) to `((a)/(b))`; converts `\sqrt{a}` and `\sqrt[n]{a}` to `sqrt(a)` and `(a)**(1/(n))`; maps `\pi` → `pi`, `\cdot`/`\times` → `*`, `\div` → `/`, `^` → `**`, `\%` → `/100`, `^\circ` → `*pi/180`, `\infty` → `oo`, trig/log functions (`\sin`, `\cos`, `\tan`, `\ln`, `\log`, `\exp`).
   - **Tuple / interval / comma-list handling:** If both `pred` and `gt` are comma-separated lists (e.g., `1, 2` vs `2, 1` or ordered pairs `(1/2, 3/2)` vs `(0.5, 1.5)`), compare elementwise (unordered for plain comma sets, ordered for parentheses/brackets).
   - **Symbolic check (`sympy.parsing.sympy_parser.parse_expr` with `implicit_multiplication_application`):**
     - Check `sympy.simplify(expr_pred - expr_gt) == 0` OR (if floats/trig remain) high-precision numerical check `abs(complex(expr_pred.evalf(30)) - complex(expr_gt.evalf(30))) < 1e-9` on constant expressions.
     - Guard against pathological expressions (`len > 400` chars or slow `simplify`) using a strict timeout / try-except so `verify_math_boxed` can **never** hang or crash the sandbox pool!
2. **Gate 1A (MUST PASS before moving to 1B):**
   Run a unit test suite covering at least 18 positive & negative cases:
   - Positive: `042 == 42`, `\frac{\sqrt{2}}{2} == \frac{1}{\sqrt{2}}`, `\dfrac{2\pi}{3} == \frac{2}{3}\pi`, `(x+1)^2 == x^2+2x+1`, `0.5 == \frac{1}{2}`, `\sqrt[3]{8} == 2`, `50\% == \frac{1}{2}`, `(\frac{1}{2}, \sqrt{4}) == (0.5, 2)`, `\text{120}^\circ == \frac{2\pi}{3}`, `\frac{1+\sqrt{5}}{2} == (1+sqrt(5))/2`.
   - Negative: `42 != 43`, `\sqrt{2} != \sqrt{3}`, `(1, 2) != (2, 1)`, `x+1 != x-1`, missing `\boxed{}` fails, truncated inside `<think>` without `\boxed{}` fails.

---

### Phase 1B — Build Tier 1 Expanded Benchmark Dataset (`jepa_rsi/prepare_tier1_data.py`)
**Files created:** `jepa_rsi/prepare_tier1_data.py`
**Outputs:** `data/tasks_train_tier1.jsonl`, `data/tasks_val_tier1.jsonl` (keeps original `data/tasks_train.jsonl` and `data/tasks_val.jsonl` 100% intact!)

1. Load ALL existing tasks from `data/tasks_train.jsonl` (588 tasks) and `data/tasks_val.jsonl` (104 tasks), tagging each with `recommended_effort`:
   - `"low"` for `mbpp_plus` and `humaneval_plus`
   - `"high"` for `livecodebench_v6` and `aime25`
2. Add **AIME 2024** (30 Olympiad integer problems from Hugging Face `HuggingFaceH4/aime_2024` or `math-ai/aime24`) strictly into `tasks_train_tier1.jsonl` (`source="aime24"`, `domain="math_boxed"`, `recommended_effort="high"`).
3. Add **MATH-500 (Levels 4–5)** from `HuggingFaceH4/MATH-500` (and optionally `hendrycks/competition_math` train split if available):
   - Filter to `level in (4, 5)` (the hard contest-level problems).
   - Stratify deterministically (seed `42`) into **train** (`~80%`) and **held-out val** (`~20%`, e.g., `~50` unseen MATH L4–5 problems added to `data/tasks_val_tier1.jsonl`), verifying every `ground_truth` parses cleanly with `verify_math_boxed(f"\\boxed{{{gt}}}", gt).passed == True`.
   - Deduplicate normalized prompts against all existing train + val tasks so there is **ZERO** overlap between train and val!
4. **Gate 1B (MUST PASS before moving to 1C):**
   - Assert `len(set(train_ids) & set(val_ids)) == 0`.
   - Assert `0` normalized-prompt collisions between train and val.
   - Assert every `math_boxed` task passes self-verification (`verify_task(t, f"\\boxed{{{t['ground_truth']}}}").passed`).
   - Print exact counts per `(split, source, recommended_effort)`.

---

### Phase 1C — High-Effort Verified Rejection Sampling / Distillation (`jepa_rsi/collect_tier1_distill.py`)
**Files created:** `jepa_rsi/collect_tier1_distill.py`
**Outputs:**
- `data/tier1_distill_verified.jsonl` (ONLY verified passing traces, up to 2 shortest clean traces per task with closed `</think>`)
- `data/tier1_traces_all.jsonl` (ALL pass + fail traces for Contrastive Tangent JEPA + Verifier + Reranker calibration!)

1. Support two inference backends via CLI flags (no base weights ever modified!):
   - **`--backend openai`** *(recommended — 100+ tok/s via local Basalt `basalt-qwen4-35b.sh` on `http://127.0.0.1:8080/v1`, or any external frontier teacher API)*:
     - Concurrent worker pool (`--workers 4`) hitting `/v1/chat/completions` with `reasoning_effort` (passed via `extra_body` or ChatML system prompt matching `format_qwen4_chat_prompt`), `max_tokens=2048`, `temperature=0.7`.
     - Reconstructs `<think>\n{reasoning_content}\n</think>\n{content}` whenever an OpenAI server splits `reasoning_content` from `content`! *(Critical gotcha: Basalt/vLLM often return reasoning in `message.reasoning_content` — always check both!)*
   - **`--backend pytorch`** *(zero server dependency, uses our `fla` + `causal_conv1d` accelerated Qwen4 loader)*:
     - Batched `model.generate` (`--batch-size 4`) with `decode_qwen4_completion()`.
2. **Target tasks:** Filter `data/tasks_train_tier1.jsonl` to `source in ("livecodebench_v6", "aime24", "aime25", "math_l45")` (skipping any task that already has `>= 2` passing traces in `--out-verified` so the script is **100% resumable**!).
3. **Pass@K Rejection Sampling (`--n-samples 8` or `16`):**
   - Generate up to `K` candidates per task (early-stop once `>= 2` verified passing traces with closed `</think>` are collected to save compute!).
   - Verify every candidate with `batch_verify()`.
   - Append ALL candidates (pass & fail) to `data/tier1_traces_all.jsonl`, and append the best (shortest clean `</think>`) passing traces to `data/tier1_distill_verified.jsonl`.
4. **Gate 1C (MUST PASS before training):**
   - Independently re-verify `data/tier1_distill_verified.jsonl` with `verify_task()`: **100.0% pass rate**.
   - Assert **0%** overlap with `data/tasks_val.jsonl` and `data/tasks_val_tier1.jsonl`.
   - Target coverage: `>= 50` solved LCB v6 train tasks (up from 18!), `>= 15` solved AIME 24/25 train tasks (up from 2!), `>= 100` solved MATH L4–5 train tasks.

---

### Phase 1D — Calibrated Reranker + Dual Reasoning-Effort SFT & GRPO Code Upgrades
**Files created/modified:**
- `jepa_rsi/calibrate_reranker.py` *(new)*
- `jepa_rsi/build_verified_sft.py` *(allow passing `--tasks-train data/tasks_train_tier1.jsonl`, keep higher `--max-chars-high 8000` for `high`-effort traces so deep reasoning traces aren't silently dropped!)*
- `jepa_rsi/stage0_5_sft.py` *(support `--max-seq-len 2560`, `--high-effort-max-len 2048`, auto-preserve `reasoning_effort` per example, and optionally save calibrated reranker weights)*
- `jepa_rsi/stage1_rsi_v2.py` *(add `--dual-effort` flag: `low` tasks use `prefix=256, answer=384, max_seq_len=1024`; `high` tasks use `prefix=1024, answer=1024, max_seq_len=2560`)*
- `jepa_rsi/eval_rsi.py` *(automatically use calibrated `reranker_weights` from `contrastive_jepa_verifier.pt` when present, plus log per-source breakdown and `--efforts-from-task` option)*

#### Calibrated 2-Weight Reranker Specification (`jepa_rsi/calibrate_reranker.py`)
1. Given a checkpoint (`--cycle-dir`) and calibration traces (`--traces`, e.g., held-out fold or `warmstart_traces.jsonl` + `tier1_traces_all.jsonl` grouped by `task_id` with **5-fold cross-validation by `task_id`**):
   - Extract per-trace features `(logit_ver, margin_tan)` using `LatentTrajectoryVerifier` and `ContrastiveBlockTangentPredictor` (`detach=True`).
   - Within each task group (with `>= 2` traces), standardize `margin_tan` (`z_margin`) and keep `logit_ver` (or group-standardized `z_logit_ver` + `z_margin` — compare both in CV!).
   - Fit a 2-parameter L2-regularized logistic regression (`w_ver, w_tan, b`, constraining `w_ver >= 0, w_tan >= 0` or checking sign) in pure PyTorch (`LBFGS`, zero `sklearn` dependency!).
   - Measure 5-fold OOF AUROC and OOF Best-of-K accuracy vs `bo4_ver` alone and vs fixed `0.65 / 0.35`.
   - Save `reranker_weights` into a copy (or `--out-ckpt`) of `contrastive_jepa_verifier.pt` ONLY if OOF Best-of-K >= `bo4_ver`!
2. **Gate 1D:**
   - Unit test `calibrate_reranker.py` on synthetic scores (recovers optimal weights, beats suboptimal 65/35 blend).
   - Verify `build_verified_sft.py --tasks-train data/tasks_train_tier1.jsonl --extra-distill-jsonl data/tier1_distill_verified.jsonl --out data/verified_sft_tier1.jsonl` produces balanced `low` + `high` rows with 100% pass rate and 0 val leakage.
   - Verify 1-step forward+backward at `S=2048` on Qwen4 with `fla` + `causal_conv1d` fits comfortably inside `< 29 GiB` VRAM!

---

### Phase 1E — Train v3 (Dual-Effort KL-SFT + Contrastive JEPA + Stabilized GRPO) & Full Held-Out Eval

1. **Stage 0.5 (v3 Dual-Effort KL-SFT + Contrastive Tangent JEPA):**
   ```bash
   VENV=/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python
   $VENV jepa_rsi/stage0_5_sft.py \
     --sft-data data/verified_sft_tier1.jsonl \
     --traces data/tier1_traces_combined.jsonl \
     --out-dir checkpoints/v3_sft \
     --sft-steps 180 --grad-accum 4 --lr-lora 3e-5 --kl-coef 0.05 \
     --jepa-steps 1000 --max-seq-len 2048
   ```
2. **Calibrate Reranker (OOF 5-fold CV):**
   ```bash
   $VENV jepa_rsi/calibrate_reranker.py \
     --cycle-dir checkpoints/v3_sft \
     --traces data/tier1_traces_combined.jsonl \
     --out-ckpt checkpoints/v3_sft/contrastive_jepa_verifier.pt
   ```
3. **Stage 1 (v3 Dual-Effort Stabilized GRPO + Detached JEPA):**
   ```bash
   $VENV jepa_rsi/stage1_rsi_v2.py \
     --tasks-train data/tasks_train_tier1.jsonl \
     --init-lora checkpoints/v3_sft/lora \
     --init-jepa checkpoints/v3_sft/contrastive_jepa_verifier.pt \
     --out-dir checkpoints/v3_stage1 \
     --cycles 4 --tasks-per-cycle 12 --grpo-accum-tasks 4 \
     --kl-coef 0.08 --dual-effort --max-seq-len 2048
   ```
4. **Promotion Gate (MUST PASS ALL before declaring v3 > v2):**
   - **Apples-to-apples 104-task held-out eval (`low` effort, `640` tok):**
     - Overall `pass@1` **> 65.87%** (beats v2!)
     - HumanEval+ `pass@1` **>= 88.0%** (no regression)
     - MBPP+ `pass@1` **>= 66.0%** (no regression)
     - LiveCodeBench v6 `pass@1` **>= 45.8%** (fully eliminates v2's −5.6% dip; target **>= 50%**)
     - Calibrated `bo4_dual` **>= `bo4_ver`**
   - **High-effort hard-reasoning held-out eval (`high` effort, `2048` tok on LCB v6 + AIME 2025 + MATH-500 L4–5 val):**
     - Beats unmodified Base Qwen4 at `high` effort on LCB v6, AIME 2025 (`> 0%`), and MATH-500 L4–5!

---

## 4. Quick Troubleshooting Checklist (For Smaller Agents)

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `OOM` at `S=2048` during SFT/GRPO | `max_seq_len` too large without grad ckpt or cache left on | Confirm `gradient_checkpointing_enable(..., use_reentrant=False)`, `use_cache=False`, and cap `--max-seq-len 2048` |
| `0%` pass on all tasks after OpenAI collection | Server put `<think>` in `message.reasoning_content` instead of `message.content` | Reconstruct `<think>\n{reasoning_content}\n</think>\n{content}` before saving |
| `verify_math_boxed` hangs on weird LaTeX | Pathological `sympy.simplify()` call | Keep strict char limit (`<= 400`) and subprocess/timeout fallback in `verifier.py` |
| HumanEval+ drops while LCB/MATH rises | `kl_coef` too low or source sampling imbalanced | Keep `kl_coef >= 0.05` (SFT) / `>= 0.08` (GRPO) and `sqrt(count)` domain weighting |
| `verify_task` rejects valid `high`-effort traces in `build_verified_sft.py` | Default `--max-chars 2800` dropped long `high`-effort traces | Use `--max-chars-high 9000` for `reasoning_effort="high"` rows |
