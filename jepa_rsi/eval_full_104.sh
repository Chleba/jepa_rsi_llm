#!/usr/bin/env bash
# Full 104-task held-out validation comparison: Base Qwen4-35B-A3B vs. v2 Cycle 4.
#
# Evaluates all 104 unseen tasks in `data/tasks_val.jsonl`:
#   - 57 EvalPlus MBPP+
#   - 25 EvalPlus HumanEval+
#   - 18 LiveCodeBench v6 (6 easy / 6 medium / 6 hard)
#   -  4 AIME 2025
# with n=4 samples per task (416 rollouts per model, 832 total) at identical settings,
# archives both JSONs into `results/`, and prints a full
# per-benchmark + paired win/loss statistical summary.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
MODEL_DIR="${MODEL_DIR:-models/Qwen4-35B-A3B-GPTQ-Int4}"
CYCLE_DIR="${CYCLE_DIR:-checkpoints/v2_stage1/cycle_004}"
TASKS_VAL="${TASKS_VAL:-data/tasks_val.jsonl}"
N_SAMPLES="${N_SAMPLES:-4}"
MAX_TOKENS="${MAX_TOKENS:-640}"
TEMPERATURE="${TEMPERATURE:-0.6}"
EFFORT="${EFFORT:-low}"

LOG_DIR="logs"
EVID_DIR="results"
mkdir -p "$LOG_DIR" "$EVID_DIR"

BASE_JSON="$LOG_DIR/eval_full104_base.json"
V2_JSON="$LOG_DIR/eval_full104_v2_c4.json"
REPORT_TXT="$EVID_DIR/eval_full104_summary.txt"

echo "====================================================================="
echo "[eval-104] Full 104-Task Held-Out Confirmation started: $(date)"
echo "[eval-104] Tasks: $TASKS_VAL | n_samples=$N_SAMPLES | max_tokens=$MAX_TOKENS | temp=$TEMPERATURE | effort=$EFFORT"
echo "====================================================================="

# 1. Evaluate Base Qwen4-35B-A3B across all 104 unseen tasks
echo ""
echo "[eval-104] [1/2] Evaluating BASE Qwen4-35B-A3B across all 104 held-out tasks..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val "$TASKS_VAL" \
    --max-tasks 104 \
    --n-samples "$N_SAMPLES" \
    --max-new-tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --reasoning-effort "$EFFORT" \
    --out-json "$BASE_JSON"
cp "$BASE_JSON" "$EVID_DIR/eval_full104_base.json"

# 2. Evaluate v2 Cycle 4 (LoRA + open_solved_jepa Contrastive Tangent Reranker) across all 104 unseen tasks
echo ""
echo "[eval-104] [2/2] Evaluating V2 Cycle 4 ($CYCLE_DIR) across all 104 held-out tasks..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val "$TASKS_VAL" \
    --cycle-dir "$CYCLE_DIR" \
    --max-tasks 104 \
    --n-samples "$N_SAMPLES" \
    --max-new-tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --reasoning-effort "$EFFORT" \
    --out-json "$V2_JSON"
cp "$V2_JSON" "$EVID_DIR/eval_full104_v2_c4.json"

# 3. Side-by-side statistical summary
echo ""
echo "====================================================================="
echo "[eval-104] FULL 104-TASK HEAD-TO-HEAD SUMMARY (BASE vs V2 CYCLE 4)"
echo "====================================================================="
"$PYTHON" - "$BASE_JSON" "$V2_JSON" <<'PY' | tee "$REPORT_TXT"
import json, math, sys

base = json.load(open(sys.argv[1]))
v2 = json.load(open(sys.argv[2]))
bs, vs = base["summary"], v2["summary"]

print(f"Tasks evaluated : {bs['num_tasks']} (n_samples={bs['n_samples']}, total={bs['num_tasks']*bs['n_samples']} rollouts each)")
print(f"BASE   : pass@1={100*bs['pass@1']:6.2f}% | pass@4={100*bs['pass@4']:6.2f}% | time={bs['elapsed_s']:.0f}s")
print(f"V2_C4  : pass@1={100*vs['pass@1']:6.2f}% | bo4_ver={100*vs['latent_bo4@1_verifier']:6.2f}% | bo4_dual={100*vs['latent_bo4@1_dual']:6.2f}% | pass@4={100*vs['pass@4']:6.2f}% | time={vs['elapsed_s']:.0f}s")
print(f"DELTA  : pass@1={100*(vs['pass@1']-bs['pass@1']):+6.2f}% | bo4_dual_vs_base_p1={100*(vs['latent_bo4@1_dual']-bs['pass@1']):+6.2f}% | pass@4={100*(vs['pass@4']-bs['pass@4']):+6.2f}%")
print(f"RERANK : verifier_auroc={vs['verifier_auroc']} | tangent_margin_auroc={vs['tangent_margin_auroc']} | eff_rank_z9={vs['mean_eff_rank_z9']} | sigreg={vs['mean_sigreg']}")
print()

bm = {r["task_id"]: r for r in base["records"]}
vm = {r["task_id"]: r for r in v2["records"]}

by_src = {}
wins, losses, ties = 0, 0, 0
p4_wins, p4_losses = 0, 0
for tid, br in bm.items():
    vr = vm[tid]
    src = tid.split("/")[0]
    by_src.setdefault(src, []).append((br, vr))
    if vr["passed"] > br["passed"]:
        wins += 1
    elif vr["passed"] < br["passed"]:
        losses += 1
    else:
        ties += 1
    if (vr["passed"] > 0) and (br["passed"] == 0):
        p4_wins += 1
    elif (vr["passed"] == 0) and (br["passed"] > 0):
        p4_losses += 1

print("=== PER-BENCHMARK BREAKDOWN ===")
for src, pairs in sorted(by_src.items()):
    n = len(pairs)
    bp1 = sum(b["pass@1"] for b, _ in pairs) / n
    vp1 = sum(v["pass@1"] for _, v in pairs) / n
    bp4 = sum(b["pass@4"] for b, _ in pairs) / n
    vp4 = sum(v["pass@4"] for _, v in pairs) / n
    vbo4 = sum(v["bo4_dual"] for _, v in pairs) / n
    print(
        f"  {src:10s} (n={n:2d}) | pass@1: {100*bp1:5.1f}% -> {100*vp1:5.1f}% ({100*(vp1-bp1):+5.1f}%) "
        f"| bo4_dual: {100*vbo4:5.1f}% | pass@4: {100*bp4:5.1f}% -> {100*vp4:5.1f}% ({100*(vp4-bp4):+5.1f}%)"
    )

# Exact two-sided binomial sign test on paired task wins vs losses
def binom_two_sided_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

p_pass = binom_two_sided_p(wins, wins + losses)
p_p4 = binom_two_sided_p(p4_wins, p4_wins + p4_losses)
print()
print(f"=== PAIRED TASK SIGNIFICANCE (104 tasks) ===")
print(f"  Pass-count delta : improved={wins}, regressed={losses}, tied={ties} (two-sided sign-test p={p_pass:.6f})")
print(f"  pass@4 flips     : newly_solved={p4_wins}, lost={p4_losses} (two-sided McNemar exact p={p_p4:.6f})")
PY

echo "====================================================================="
echo "[eval-104] DONE: $(date)"
echo "[eval-104] Archived results in $EVID_DIR/"
echo "====================================================================="
