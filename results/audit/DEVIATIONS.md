# DEVIATIONS & Execution Log (EVAL_PLAN.md is frozen; this file records execution facts)

## 2026-12-17 — Pilot results and executed matrix

Pilot (10 tasks × {base, v3} × {low, high} × 1 seed × 4 samples, Basalt port 8091):

| cell | n | s/roll | tok/roll | trunc% | pass% |
|---|---|---|---|---|---|
| base low 4096 | 40 | 2.64 | 1625 | 17.5 | 70.0 |
| base high 4096 | 40 | 2.71 | 1653 | 25.0 | 70.0 |
| v3 low 4096 | 40 | 2.14 | 1370 | 5.0 | 67.5 |
| v3 high 4096 | 40 | 2.60 | 1706 | 7.5 | 80.0 |

Per-source s/rollout: lcb 6.44, bigcodebench 4.74, aime26 1.40, gpqa 0.56, math_l123 0.32,
mmlu_pro 0.15, bbh 0.08.

**Estimated total GPU-hours: ~18.4 h generation (C1 10.4 + C2 3.5 + C3 1.8 + C4 1.2 + C5 1.6)
+ ~0.9 h C6 + ~0.5 h parity + ~1.5 h reranker latent scoring ≈ 21.3 h — under the 24 h cap.
No pruning from the pre-registered ladder is required.** All cells C1–C6 execute as planned.

Execution notes (operational, not plan changes):
- Pilot output dir nested as `results/audit/pilot/pilot/<model>/` (cell id `pilot`).
- audit_eval.py output files qualified by `__<effort>__tok<max>__s<seeds>` after a resume
  collision was found between the low/high pilot cells (fixed before any main-run data).
- BigCodeBench (P3) tasks use 30 s / 4 GB sandbox limits (heavy pandas/matplotlib imports);
  applied identically to every model. All other suites use the repo defaults (5 s / 1 GB).
- BigCodeBench canonical-solution quirk: first body line often dedented in the HF dataset;
  builder lifts line 1 to body indent before validation (1104→0 drops from this fix).
- The user's v4.1 Basalt server (port 8080) was stopped for the audit and will be restored
  after the final audit run.
- Pack merges for `v2` and `v3_sft` run in background (CPU/disk only) from read-only sources
  with `--verify`; originals untouched.

## 2026-12-17 20:40 — N3 BBH suite corrected mid-run (before its cell executed)

QA found 9 `fresh_bbh` tasks (all `dyck_languages`) whose free-form answers broke the MCQ
hint/choices contract, plus 4 open-ended subtasks (dyck_languages, word_sorting,
object_counting, multistep_arithmetic_two) with no fixed label space. Builder patched to
exclude open-ended subtasks and detect label spaces from the full split. `fresh_bbh` is now
180 tasks (was 200); total fresh 996. The chain had not yet reached the BBH suite, so no
generated data is affected; earlier suites are byte-identical (deterministic build).

## 2026-12-17 ~23:59 — USER-DIRECTED SCOPE CHANGE: drop v2 and v3; compare only base vs v4.1

Per user instruction ("we don't need a v2 and v3 - only base and v4.1"):
- v4.1 is now THE adapter under test -> it receives the full cell set (C1 seeds {0,1,2},
  C3 640-token replication, C4 high effort, C6 old-extras), mirroring base.
- The pre-registered "GRPO helps" ablation switches lineage: v4_1_sft (SFT-only, r=32) vs
  v4.1 (SFT+GRPO cycle 4) — both checkpoints exist; no training.
- Step 4 reranker runs on v4.1 C1 completions with checkpoints/v4_1_stage1/cycle_004.
- v3/v2/v3_sft cells cancelled before any of their rollouts were generated (zero data wasted).
- Suites, settings, seeds, metrics, and pass/fail criteria are unchanged.
