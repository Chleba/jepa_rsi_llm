# EVAL_PLAN.md — Skeptical Audit of `breadwen4-35b-a3b` (v2 / v3 / v4.1) vs Base Qwen4-35B-A3B

**Frozen: 2026-12-17.** This file is committed before any test run and must not be changed.
Any deviation is logged in `results/audit/DEVIATIONS.md` with reason and timestamp.
Question: is the adapter (v3, also v2) really better than base Qwen4-35B-A3B, and does the
JEPA/verifier reranker add anything over trivial baselines?

## 1. Models & Engine

| Label | Source | Path |
|---|---|---|
| `base` | Original base pack (untouched) | `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt` |
| `v2` | NEW pack merged from `checkpoints/v2_stage1/cycle_004/lora` (r=16) | `.../Inkling-2-Mini/audit-v2-Qwen4-35B-A3B-NVFP4.basalt` |
| `v3` | Existing merged v3 pack | `.../Inkling-2-Mini/breadwen4-35b-a3b-NVFP4.basalt` |
| `v3_sft` | NEW pack merged from `checkpoints/v3_sft/lora` (SFT-only ablation) | `.../Inkling-2-Mini/audit-v3sft-Qwen4-35B-A3B-NVFP4.basalt` |
| `v4_1` | Existing v4.1 champion pack | `.../Inkling-2-Mini/breadwen4-35b-a3b-v4_1-NVFP4.basalt` |

- Engine: Basalt HTTP (`/v1/chat/completions`), one pack loaded at a time on port 8080.
  The user's running v4.1 server is stopped during audit runs and **restored afterwards**.
- Original `.basalt` packs are never modified; merges create new files only, with `--verify`.
- **Parity gate (before any Basalt result is accepted):** greedy (temp=0) decode of 30 fixed
  tasks (10 python_assert, 10 math_boxed, 10 mcq) through (a) PyTorch GPTQ path
  (`load_qwen4_gptq_int4` ± LoRA) and (b) Basalt pack. Gate: verifier-result agreement ≥ 85%
  and Basalt pass-rate not more than 5 points below PyTorch, for both `base` and `v3`.
  Quantizations differ (GPTQ-Int4 vs NVFP4), so parity is functional, not bitwise. If the gate
  fails → all generation falls back to the PyTorch path with a reduced matrix (same suites,
  seeds {0}, 4 samples).
- Sampling: `temperature=0.6`, `top_p=0.95` (matches the repo's `eval_rsi.py` methodology),
  `n=4` samples per task per seed. Sample `i` of seed `s` uses Basalt `seed = 1000*s + i`.
  Parity gate uses temp=0.

## 2. Suites

Fresh = never in any training file (verified by `audit/leakage_scan.py` logic against all 17
training-side files) and never used in any `results/eval_*.json` selection run.

| ID | Suite | n | Source | Effort | Token cap |
|---|---|---|---|---|---|
| P1 | `fresh_lcb_v6` | all unused LCB v6 problems (target ≈55) | livecodebench test6 rows beyond the 120 already consumed | high | 4096 |
| P2 | `fresh_aime26` | all available AIME 2026 I (+II if found) | MathArena/aime_2026_I etc. | high | 6144 |
| P3 | `fresh_bigcodebench` | 150 sampled | bigcode/bigcodebench (complete), test_code executed in sandbox | low | 4096 |
| P4 | `fresh_math_l123` | all MATH-500 L1–3 not in any train file | HuggingFaceH4/MATH-500 | low | 4096 |
| N1 | `fresh_gpqa` | all GPQA-Diamond unused (≈158) | fingertap/GPQA-Diamond minus the 40 used | low + high | 4096 |
| N2 | `fresh_mmlu_pro` | 200 sampled unused | TIGER-Lab/MMLU-Pro minus the 70 used | low | 4096 |
| N3 | `fresh_bbh` | 200 sampled unused | lukaemon/bbh minus the 60 used | low | 4096 |
| S1 | `old_104` (developer-seen) | 104 | data/tasks_val.jsonl | low | 4096 + 640 replication |
| S2 | `old_hard42` (developer-seen) | 42 | data/tasks_val_hard_42.jsonl | per-task recommended | 4096/6144 |
| S3 | `old_general60` (developer-seen) | 60 | data/tasks_val_general_60.jsonl | per-task recommended | 4096 |
| S4 | `old_3d55` (developer-seen) | 55 | data/tasks_val_3d.jsonl | per-task recommended | 4096 |

Primary coding+math fresh = P1+P2+P3+P4 (≥300 required — expected ≈540). Non-coding fresh =
N1+N2+N3 (≈558). Every fresh task gets a uniqueness check (normalized prompt + 8-gram shingle
Jaccard < 0.5) against all 17 training files before inclusion; failures are dropped and logged.

## 3. Generation matrix & 24 h budget ladder

All cells use 4 samples/task. "seeds {0,1,2}" = 3 independent seeds × 4 samples = 12 rollouts.

| Cell | Models | Suites | Effort | Tokens | Seeds | Priority |
|---|---|---|---|---|---|---|
| C1 | base, v3 | P1–P4, N1–N3, S1 | low | 4096/6144 | {0,1,2} | 1 (core) |
| C2 | v2, v4_1 | P1–P4, N1–N3, S1 | low | 4096/6144 | {0} | 2 |
| C3 | base, v3 | S1 + P1+P3 | low | 640 | {0} | 3 (truncation effect) |
| C4 | base, v3 | P1, P2, N1 | high | 4096/6144 | {0} | 4 |
| C5 | v3_sft | P1–P4, S1 | low | 4096/6144 | {0} | 5 (ablation) |
| C6 | base, v3 | S2, S3, S4 | per-task | 4096/6144 | {0} | 6 (developer-seen extras) |

**Pilot:** 10 tasks (4 coding, 3 math, 3 MCQ) × {base, v3} × low+high, 1 seed × 4 samples,
plus 2 AIME-style tasks at 6144 tokens. Measures tokens/rollout and s/rollout per effort.
Estimated total GPU-hours = Σ_cells (rollouts × measured s/rollout). **If estimate > 24 h,
prune in strict priority order (lowest priority first): C6 → C4 → C5 → C2 (v4_1 first, then
v2) → N2/N3 reduced to 100 each → C1 seeds {0,1}.** The core claim test (C1 base vs v3 on
P1–P4 + S1, ≥2 seeds) is never pruned. Final executed matrix is recorded in
`results/audit/DEVIATIONS.md` (execution record, not a plan change).

## 4. Verifier & logging

- Verification: repo `verify_task()` **plus an audit patch**: a `python_assert` pass whose
  extracted code contains a module-level `sys.exit(0)`/`os._exit(0)`/`exit(0)`/`quit()`
  before test execution is re-scored as FAIL (`exploit_early_exit`). Both verdicts logged.
- Every rollout saved as JSONL under `results/audit/runs/<cell>/<model>/<suite>.jsonl`:
  `{model, pack, suite, task_id, seed, sample_idx, effort, max_tokens, prompt, completion,
  reasoning_tokens, completion_tokens, prompt_tokens, finish_reason, verifier_passed,
  verifier_error, verifier_passed_patched, elapsed_s, temperature, top_p}`.
- Append-only; existing `results/` files are never modified. Pilot files under
  `results/audit/pilot/`.

## 5. Metrics & statistics (Step 3)

- Per suite × model × effort: pass@1 (unbiased Chen estimator over 4 samples, averaged over
  seeds), pass@4 (per seed, averaged), truncation rate (finish_reason=length), mean completion
  tokens, absolute counts next to every percentage.
- Primary comparison: paired per-task difference (adapter − base) in per-seed pass@1, averaged
  over seeds; 95% CI by bootstrap over tasks (10,000 resamples, seed 12345). McNemar exact test
  on paired flips (pass/fail at pass@1, pooled over seeds; also reported per seed). Holm
  correction across the suite-level tests within each claim.
- "Adapter helps" (pre-registered): pass@1 gain ≥ 3 points on the primary fresh set at ≥4096
  tokens, bootstrap 95% CI > 0, and no suite or non-coding set worse by > 3 points (CI reported;
  "inconclusive" if CI spans the 3-point boundary).
- "GRPO helps" (pre-registered): v3 (SFT+GRPO) beats v3_sft (SFT-only), 95% CI > 0.
- 640-token replication quantifies how much of the old headline gain is truncation artifact.

## 6. Reranker comparison (Step 4) — same completions, no regeneration

On C1 completions (base & v3, low effort, 4096) restricted to tasks with mixed pass/fail among
the 4 samples of a seed:
- Baselines: random, shortest completion, longest completion, mean token logprob (from Basalt
  logprobs), majority answer (math_boxed only: modal `\boxed{}` value, ties→random).
- Latent: untrained verifier (5 random inits), trained verifier, JEPA tangent margin, combined
  (checkpoint `reranker_weights` and 65/35 fixed).
- Latent scoring runs in PyTorch (GPU) on saved completions; Basalt server stopped during this.
- Metrics: within-task AUROC (mixed tasks only) and best-of-4 accuracy vs random-pass@1 baseline.
- "JEPA helps" (pre-registered): verifier+tangent beats verifier-alone AND best trivial baseline
  on best-of-4, 95% CI > 0 (bootstrap over tasks).

## 7. Ablation (Step 5) — existing checkpoints only, no training

base → v3_sft (stage 0.5 SFT-only) → v3 (SFT+GRPO cycle 4). Cannot be isolated with existing
artifacts: GRPO-without-SFT (no checkpoint), JEPA-head-only effect on generation (heads are
detached; LoRA deltas come from SFT+GRPO only), v2-lineage SFT-only (v2_sft exists; run only if
budget remains after C5).

## 8. Known limitations carried into the report

- Old suites are developer-seen (Step 0.2); fresh suites are the decision-relevant evidence.
- 3D suite (S4) is template-leaked (Step 0.1); reported but not decision-relevant.
- Basalt NVFP4 vs PyTorch GPTQ quantization difference is shared by all 4 models (fair
  comparison) and gated by the parity check.
- BigCodeBench tasks whose tests need missing system libraries are dropped at build time and
  the drop list is published.
