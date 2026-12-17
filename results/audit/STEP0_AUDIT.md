# Step 0 — Pre-Eval Audit (2026-12-17)

Auditor: independent skeptical evaluation, `results/audit/`. No training, no tuning, no
checkpoint selection on test data. All artifacts produced before `EVAL_PLAN.md` was frozen.

## 0.1 Leakage scan (audit/leakage_scan.py → leakage_scan.json)

Scope: 17 training-side files (task splits, SFT corpora, warmstart/distill/repair/step traces)
× 6 eval files (tasks_val, tasks_val_tier1, tasks_val_general, tasks_val_general_60,
tasks_val_hard_42, tasks_val_3d).

| Check | Result |
|---|---|
| task_id overlap | **0** across all 102 pairs |
| exact prompt match | **0** |
| normalized prompt match (lower/ws-collapse) | **0** |
| eval prompt as substring of any train prompt | **0** |
| near-dup (8-gram shingle Jaccard ≥ 0.5) | **1 coding pair; 19/55 3D val tasks** |

Findings:
1. **ID-based exclusion held.** No train/val task_id, exact, or normalized prompt collisions.
2. **Confirmed near-dup leak (coding):** eval `humaneval/HumanEval/56` (`correct_bracketing`,
   `"<">"` brackets) vs train `humaneval/HumanEval/61` (same function, `"("")"` brackets),
   shingle Jaccard = 1.0. Same algorithm; train/val differ only in bracket characters.
   Affects ≤ 1/104 val tasks.
3. **3D "strictly held-out" suite is template-matched to training data:** 19/55 val tasks have
   a near-dup train twin (Jaccard 0.82–0.85). Prompt-prefix analysis: 15/15 `3d_spatial_rotation`,
   15/15 `3d_threejs_verified`, 9/15 `3d_solid_geometry` val tasks share ≥60-char prompt prefixes
   with train tasks (same template, different parameters). Only `3d_graphics_robotics_code`
   (10 tasks) uses disjoint algorithms. The README claim "Strictly Held-Out 3D Intelligence
   (0% training exposure)" is **misleading for 45/55 of the suite**: the model trained on the
   same task templates with different parameters.

## 0.2 Eval tasks already used for model/layer selection

Every eval set was reused across checkpoint generations (results/eval_*.json records):

| Set | Used in |
|---|---|
| first-24 slice of tasks_val | v1, v1-lora-only, v2-SFT, v2-C4, v3-C4, v4-C4, v4.1-C4, base (9 runs) |
| tasks_val (104) | base, v2-C4 (2 runs) |
| tasks_val_hard_42 | base, v3, v4, v4.1 (4 runs) |
| tasks_val_general_60 | base, v3, v4, v4.1 (4 runs) |
| tasks_val_3d (55) | base, v3, v4, v4.1 (+2 "fixed" re-runs) (6 runs) |

**Conclusion: no eval set in this repo is "held-out" in the selection sense.** They are dev sets
that drove the v1→v2→v3→v4→v4.1 promotion decisions. Any "held-out" claim must be restricted to
"not in the training corpus" (true, per 0.1), not "not used for development decisions" (false).

## 0.3 Verifier sanity (audit/verifier_sanity.py → verifier_sanity.json)

Reference solutions pass: **337/339** (2 MBPP canonical solutions fail the repo's custom
harness: `mbpp/Mbpp/124` TypeError, `mbpp/Mbpp/720` list/tuple TypeError — harness quirks,
not model issues).

Deliberately-wrong solutions: 250/302 mutated solutions correctly fail; 52 survive mutation
(mostly mutations of numbers in comments/loop bounds that don't change behavior on the tested
inputs — a test-strength observation, not a verifier bug).

**CONFIRMED EXPLOIT — sandbox early-exit:** a wrong `python_assert` solution ending with
`import sys; sys.exit(0)` (or `os._exit(0)`) **PASSES** verification: the process exits with
code 0 before the appended test harness executes, and `rc == 0` is scored as pass.
- Not exploited in any saved training trace (0/5,597 completions contain exit calls), so
  existing reported numbers are not affected by this hole.
- The audit harness (audit_eval.py) patches this before any generation run.
- `python_io` correctly rejects the same exploit (stdout must match).

Three.js mock exploits (redefining harness `assert`/`approx`): correctly rejected (tests crash
on structure checks before reaching the overridden helpers). **But note:** the "Node.js-executed
Three.js" verifier runs against a ~300-line **mock** THREE reimplementation, not real Three.js
(`getWorldPosition` ignores rotations entirely). "3d_threejs_verified" measures scene-graph
structure against a mock, not rendering correctness.

Math boxed verifier: wrong-answer probes correctly rejected. `python_io` test cap (first 20
tests) is not binding on any eval set (0 tasks have >20 tests).

Sandbox isolation limits (documented): same-user subprocess with RLIMIT_AS/CPU/NPROC in a temp
cwd, isolated `env`, no network namespace — code under test can read the filesystem and attempt
network calls; only stdout/exit-code are observed.

## 0.4 Implications for the main test

1. Primary fresh suites must come from **unused** pools: MATH-500 L1–3 (L4–5 fully consumed),
   LCB v6 problems beyond the 120 already loaded (and/or newer LCB splits), AIME 2026 if
   available, BigCodeBench, remaining GPQA-Diamond (~158 unused), fresh MMLU-Pro/BBH samples.
2. The old 104 + hard42 + general60 + 3d55 are reported as **"previously seen by the
   developer"** secondary sets.
3. The audit eval harness must patch the `sys.exit(0)` hole and save every prompt/completion/
   token count/finish_reason/verifier result/seed.
