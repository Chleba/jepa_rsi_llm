#!/usr/bin/env bash
# End-to-end Qwen4-35B-A3B Latent JEPA + Verifiable RSI pipeline (single RTX 5090).
#
# Phases:
#   1. Phase A: Build full verifiable task pool (MBPP+ / HumanEval+ / AIME25 / LiveCodeBench v6)
#      and collect exact on-policy verified Qwen4 reasoning traces via batched PyTorch decode
#      (reasoning_effort=low so traces complete cleanly within 640 tokens).
#   2. Phase B: Stage 0 warm-start (1,000 steps) of BlockLatentDeltaPredictor + LatentTrajectoryVerifier.
#   3. Phase C: Held-out baseline eval (base Qwen4, pass@1 & pass@4 on tasks_val.jsonl).
#   4. Phase D: Stage 1 Verifiable RSI (5 cycles: prefix rollouts -> block-9 verifier pruning ->
#      sandbox verification -> clipped GRPO + frozen-base KL + Block JEPA + verifier BCE).
#   5. Phase E: Held-out post-RSI eval (cycle_005 vs base).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
MODEL_DIR="${MODEL_DIR:-models/Qwen4-35B-A3B-GPTQ-Int4}"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

echo "====================================================================="
echo "[pipeline] Qwen4-35B-A3B Latent JEPA + Verifiable RSI started: $(date)"
echo "====================================================================="

# ---------------------------------------------------------------------
# Phase A: Task pool (incl. LiveCodeBench v6) + Exact PyTorch traces
# ---------------------------------------------------------------------
echo "[pipeline] Phase A: Collecting exact on-policy verified Qwen4 traces (80 tasks x 4 rollouts = 320 traces)..."
"$PYTHON" jepa_rsi/prepare_data.py \
    --out-dir data \
    --include-lcb --lcb-per-diff 40 \
    --collect-traces \
    --backend pytorch \
    --model-dir "$MODEL_DIR" \
    --reasoning-effort low \
    --max-tasks 80 \
    --rollouts-per-task 4 \
    --max-tokens 640 \
    --temperature 0.7 \
    2>&1 | tee "$LOG_DIR/phaseA_traces.log"

# ---------------------------------------------------------------------
# Phase B: Stage 0 Warm-Start (1,000 steps)
# ---------------------------------------------------------------------
echo "[pipeline] Phase B: Stage 0 warm-start (1,000 steps)..."
"$PYTHON" jepa_rsi/stage0_warmstart.py \
    --model-dir "$MODEL_DIR" \
    --traces data/warmstart_traces.jsonl \
    --out-dir checkpoints/stage0 \
    --steps 1000 \
    --lr 3e-4 \
    --max-seq-len 1024 \
    --log-every 25 \
    --save-every 250 \
    2>&1 | tee "$LOG_DIR/phaseB_stage0.log"

# ---------------------------------------------------------------------
# Phase C: Held-Out Baseline Eval (base Qwen4)
# ---------------------------------------------------------------------
echo "[pipeline] Phase C: Held-out baseline eval (24 val tasks x 4 samples)..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val.jsonl \
    --max-tasks 24 \
    --n-samples 4 \
    --max-new-tokens 640 \
    --temperature 0.6 \
    --reasoning-effort low \
    --out-json "$LOG_DIR/eval_base.json" \
    2>&1 | tee "$LOG_DIR/phaseC_eval_base.log"

# ---------------------------------------------------------------------
# Phase D: Stage 1 Verifiable RSI (5 cycles)
# ---------------------------------------------------------------------
echo "[pipeline] Phase D: Stage 1 Verifiable RSI (5 cycles x 12 tasks, M=8 -> K=4)..."
"$PYTHON" jepa_rsi/stage1_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-train data/tasks_train.jsonl \
    --stage0-ckpt checkpoints/stage0/jepa_verifier_latest.pt \
    --out-dir checkpoints/stage1 \
    --cycles 5 \
    --tasks-per-cycle 12 \
    --rollout-backend pytorch \
    --reasoning-effort low \
    --m-candidates 8 \
    --k-keep 4 \
    --rollout-batch 4 \
    --prefix-tokens 256 \
    --answer-tokens 384 \
    --max-seq-len 1024 \
    --kl-coef 0.025 \
    --jepa-coef 0.5 \
    --verifier-coef 0.25 \
    2>&1 | tee "$LOG_DIR/phaseD_stage1.log"

# ---------------------------------------------------------------------
# Phase E: Held-Out Post-RSI Eval (cycle_005)
# ---------------------------------------------------------------------
echo "[pipeline] Phase E: Held-out post-RSI eval (cycle_005, 24 val tasks x 4 samples)..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val.jsonl \
    --cycle-dir checkpoints/stage1/cycle_005 \
    --max-tasks 24 \
    --n-samples 4 \
    --max-new-tokens 640 \
    --temperature 0.6 \
    --reasoning-effort low \
    --out-json "$LOG_DIR/eval_cycle_005.json" \
    2>&1 | tee "$LOG_DIR/phaseE_eval_c5.log"

echo "====================================================================="
echo "[pipeline] ALL PHASES COMPLETE: $(date)"
echo "====================================================================="
