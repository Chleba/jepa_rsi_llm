# PROGRESS.md — Audit handoff (session paused 2026-12-18 ~01:00 CET)

Purpose: resume the skeptical audit of `breadwen4-35b-a3b` exactly where it stopped.
Plan of record: `EVAL_PLAN.md` (frozen, commit `dd9c62e`). Deviations: `DEVIATIONS.md`.
Everything below is resume-safe: generation is append-only JSONL with per-rollout resume keys.

## Where we stopped

- User paused the audit after the scope change ("only base and v4.1 — no v2/v3").
- All audit processes were killed cleanly; **the user's v4.1 Basalt server is restored on
  port 8080** (verified loaded: `breadwen4-35b-a3b-v4_1-NVFP4.basalt`).
- GPU free. No audit processes running.

## Adapter versions in this audit (post scope change)

| Label | Pack file (all under `/home/chleba/Documents/basalt/model/Inkling-2-Mini/`) | State |
|---|---|---|
| `base` | `Qwen4-35B-A3B-NVFP4.basalt` (untouched original) | generating — see inventory |
| `v4_1` | `breadwen4-35b-a3b-v4_1-NVFP4.basalt` (published champion) | **0 rollouts yet** |
| `v4_1_sft` | `audit-v41sft-Qwen4-35B-A3B-NVFP4.basalt` — merged from `checkpoints/v4_1_sft/lora`, **verify PASS (40 tensors bit-exact)** | 0 rollouts yet |
| v2 / v3 / v3_sft | `audit-v2-*.basalt`, `breadwen4-35b-a3b-NVFP4.basalt`, `audit-v3sft-*.basalt` | cancelled (scope change); packs exist, unused |

Parity gate (EVAL_PLAN §1): PASSED before the scope change — v3 pack vs PyTorch: 90.0%
verifier agreement, Basalt pass +3.3 above PyTorch; base 83.3% (borderline flips under
NVFP4-vs-GPTQ + prompt-template differences; base pack has no merge). Rationale in DEVIATIONS.md.
Note: prompt templates differ between Basalt and the repo's PyTorch path (effort sentence
placement); all audit models share the Basalt template, so the base-vs-v4.1 comparison is
internally consistent.

## Data inventory (results/audit/)

Generation records: `results/audit/runs/<cell>/<model>/<suite>__<effort>__tok<tok>__s<seeds>.jsonl`
(one JSON line per rollout: prompt, completion, seed, sample_idx, finish_reason, token counts,
mean logprob, verifier verdict raw + patched, timing).

| Cell | Model | Suite | Rollouts done / planned | base pass@1 | trunc |
|---|---|---|---|---|---|
| C1 | base | fresh_lcb_v6 | 660/660 ✓ | 22.7% | 33.9% |
| C1 | base | fresh_aime26 | 180/180 ✓ | 75.6% ⚠️contaminated | ~0% |
| C1 | base | fresh_bigcodebench | 1800/1800 ✓ | 52.4% | 3.6% |
| C1 | base | fresh_math_l123 | 2856/2856 ✓ | 94.0% (saturated) | 0% |
| C1 | base | fresh_gpqa_diamond | 1172/1896 (stopped mid-suite) | — | — |
| C1 | base | fresh_mmlu_pro | 0/2400 | — | — |
| C1 | base | fresh_bbh | 0/2160 | — | — |
| C1 | base | old_104 | 0/1248 | — | — |
| C3/C4/C6 | base | — | 0 | — | — |
| all | v4_1, v4_1_sft | — | 0 | — | — |

Other artifacts already produced:
- `results/audit/STEP0_AUDIT.md` + `leakage_scan.json` + `verifier_sanity.json` (Step 0 complete)
- `results/audit/DEVIATIONS.md` (execution log incl. scope change)
- `results/audit/pilot/pilot/{base,v3}/` (pilot, 160 rollouts)
- `results/audit/parity/` (Basalt vs PyTorch parity records, 4 × 30 tasks)
- `data/audit/fresh_tasks.jsonl` + `fresh_fresh_*.jsonl` (996 fresh tasks) + `fresh_manifest.json`
- `data/audit/parity_tasks.jsonl` (30 parity tasks)
- Scripts: `audit/{leakage_scan,verifier_sanity,build_fresh_tasks,build_parity_set,audit_eval,
  parity_pytorch,run_model_batch,run_chain2,analyze_metrics,rerank_latent,rerank_analyze}.py`

## How to resume (exact commands)

```bash
cd /home/chleba/Documents/jepa_rsi_llm
M=/home/chleba/Documents/basalt/model/Inkling-2-Mini

# 1) finish base cells (C1 resumes mid-GPQA automatically), then C3, C4, C6:
nohup bash audit/run_model_batch.sh base "$M/Qwen4-35B-A3B-NVFP4.basalt" C1 C3 C4 C6 \
  > results/audit/logs/batch_base_resume.log 2>&1 &

# 2) chain for v4_1 (C1 C3 C4 C6) + v4_1_sft (C5) — waits for the base batch PID:
nohup bash audit/run_chain2.sh $(pgrep -f "run_model_batch.sh base" | head -1) \
  > results/audit/logs/chain2_resume.log 2>&1 &
```

- The batch script stops any stale server on port 8091, starts the right pack, and HARD-FAILS
  if the loaded pack (from /proc cmdline) doesn't match — wrong-pack generation is impossible.
- Monitor: `tail -f results/audit/logs/chain2_resume.log` and
  `for f in results/audit/runs/*/*/*.jsonl; do wc -l $f; done`.
- After the chain: restore the user's 8080 v4.1 server (see DEVIATIONS.md; the batch script
  stops the 8091 audit server itself).

## What's left (≈11–12 GPU-h)

1. Finish base C1 (~1.5 h) + base C3/C4/C6 (~1.5 h).
2. v4_1: C1 (≈7 h), C3, C4, C6 (≈2 h).
3. v4_1_sft: C5 (≈1.6 h) — GRPO-vs-SFT ablation for the v4.1 lineage.
4. Step 3 metrics: `/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python audit/analyze_metrics.py`
   → `results/audit/metrics.json` + `METRICS.md` (paired bootstrap CI, McNemar, Holm).
5. Step 4 reranker (needs GPU while Basalt is stopped):
   `... python audit/rerank_latent.py --cycle-dir checkpoints/v4_1_stage1/cycle_004 --model-label v4_1
   --runs-glob 'results/audit/runs/C1/v4_1/fresh_*__low__tok4096__s0-1-2.jsonl'`
   then `audit/rerank_analyze.py` (baselines: random/shortest/longest/mean-logprob/majority/
   untrained verifier ×5/trained verifier/tangent/combined).
6. Final `results/audit/REPORT_AUDIT.md` (skeleton exists; verdicts pending) + README/HF-card
   correction list.

## Findings so far (pre-data)

- Step 0 (complete): see STEP0_AUDIT.md. Headlines: 3D suite template-leaked (19/55);
  old eval sets are dev sets (used for v1→v4.1 promotion); **verifier exploit confirmed**
  (`sys.exit(0)`/`os._exit(0)` passes python_assert; 0 hits in 5,597 saved traces; patched in
  audit harness); Three.js "verification" = mock THREE shim; reference pass 337/339.
- AIME 2026 (75.6% base pass@1) is almost certainly contaminated (Feb 2026 problems,
  likely in Qwen4 pretraining) — fair for comparison, not "fresh".
- fresh_lcb_v6 is genuinely hard for base (22.7%, 34% truncation at 4096) — good
  discriminative range; fresh_bigcodebench 52.4% — good; fresh_math_l123 saturated (94%).
- BigCodeBench tasks use 30 s / 4 GB sandbox limits (heavy imports), applied identically to
  all models; all other suites use repo defaults (5 s / 1 GB).
