#!/usr/bin/env bash
# v2 Qwen4-35B-A3B Pipeline:
#   KL-Anchored Verified RFT/Distillation SFT
#   + `open_solved_jepa` Contrastive Tangent-Bundle JEPA (`sg(z_b)`, locus + polarity fiber)
#   + Stabilized Gradient-Accumulated GRPO + Zero-Execution Latent Best-of-4 Eval.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
MODEL_DIR="${MODEL_DIR:-models/Qwen4-35B-A3B-GPTQ-Int4}"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

echo "====================================================================="
echo "[v2-pipeline] Qwen4-35B-A3B v2 JEPA-RSI started: $(date)"
echo "====================================================================="

# 1. Build 100%-sandbox-verified RFT + canonical SFT dataset (fast CPU pass)
echo "[v2-pipeline] Step 1: Building verified SFT dataset..."
"$PYTHON" jepa_rsi/build_verified_sft.py \
    --tasks-train data/tasks_train.jsonl \
    --traces data/warmstart_traces.jsonl \
    --out data/verified_sft.jsonl \
    2>&1 | tee "$LOG_DIR/v2_step1_sftdata.log"

# 2. Stage 0.5: KL-Anchored Verified SFT + Contrastive Tangent-Bundle JEPA
echo "[v2-pipeline] Step 2: KL-Anchored Verified SFT (120 steps x 4 accum) + Contrastive Tangent JEPA (800 steps)..."
"$PYTHON" jepa_rsi/stage0_5_sft.py \
    --model-dir "$MODEL_DIR" \
    --sft-data data/verified_sft.jsonl \
    --traces data/warmstart_traces.jsonl \
    --out-dir checkpoints/v2_sft \
    --sft-steps 120 \
    --grad-accum 4 \
    --lr-lora 3e-5 \
    --kl-coef 0.05 \
    --jepa-steps 800 \
    --lr-jepa 3e-4 \
    --max-seq-len 1024 \
    2>&1 | tee "$LOG_DIR/v2_step2_sft_jepa.log"

# 3. Held-out Eval of v2 SFT + Contrastive Tangent Reranker (exact same 24 val tasks)
echo "[v2-pipeline] Step 3: Held-out eval of v2_sft + zero-execution latent Best-of-4..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val.jsonl \
    --cycle-dir checkpoints/v2_sft \
    --max-tasks 24 \
    --n-samples 4 \
    --max-new-tokens 640 \
    --temperature 0.6 \
    --reasoning-effort low \
    --out-json "$LOG_DIR/eval_v2_sft.json" \
    2>&1 | tee "$LOG_DIR/v2_step3_eval_sft.log"

# 4. Stage 1 v2: Stabilized Balanced GRPO + Online Contrastive Tangent Reranking (4 cycles)
echo "[v2-pipeline] Step 4: Stage 1 v2 Stabilized GRPO (4 cycles x 12 balanced tasks, accum=4, kl=0.08)..."
"$PYTHON" jepa_rsi/stage1_rsi_v2.py \
    --model-dir "$MODEL_DIR" \
    --tasks-train data/tasks_train.jsonl \
    --init-lora checkpoints/v2_sft/lora \
    --init-jepa checkpoints/v2_sft/contrastive_jepa_verifier.pt \
    --out-dir checkpoints/v2_stage1 \
    --cycles 4 \
    --tasks-per-cycle 12 \
    --grpo-accum-tasks 4 \
    --m-candidates 8 \
    --k-keep 4 \
    --rollout-batch 4 \
    --prefix-tokens 256 \
    --answer-tokens 384 \
    --max-seq-len 1024 \
    --lr-lora 1e-5 \
    --lr-jepa 1e-4 \
    --kl-coef 0.08 \
    --format-bonus 0.05 \
    --reasoning-effort low \
    2>&1 | tee "$LOG_DIR/v2_step4_stage1.log"

# 5. Final Held-out Eval of v2 Cycle 4
echo "[v2-pipeline] Step 5: Final held-out eval of v2_stage1/cycle_004..."
"$PYTHON" jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val.jsonl \
    --cycle-dir checkpoints/v2_stage1/cycle_004 \
    --max-tasks 24 \
    --n-samples 4 \
    --max-new-tokens 640 \
    --temperature 0.6 \
    --reasoning-effort low \
    --out-json "$LOG_DIR/eval_v2_cycle_004.json" \
    2>&1 | tee "$LOG_DIR/v2_step5_eval_c4.log"

echo "====================================================================="
echo "[v2-pipeline] ALL V2 PHASES COMPLETE: $(date)"
echo "====================================================================="
