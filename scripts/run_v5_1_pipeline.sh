#!/usr/bin/env bash
# Clean 100% On-Policy `breadwen4 v5.1` Pipeline (Gentle r=8 Shared Experts + r=24 QSA, Strict Low-KL Ceiling).
#
# Built directly from Experiment 7's smoking-gun diagnosis:
#   - 0% off-policy external-model SFT (self-distills 100 anti-slop creative responses ON-POLICY from untouched Base Qwen4!)
#   - 160 bit-exact Basalt targets: r=8, alpha=16 Shared Experts (2.46M) + r=24, alpha=48 QSA (5.16M) = 7.62M params
#   - Strict KL regularization: SFT kl_coef=0.18, lr=1.0e-5, 140 steps; GRPO kl_coef=0.15, lr=5e-6, max_rollout_kl=1.5, 6 cycles
#   - Resumable at every stage + guaranteed interactive Basalt restore (`--vision dynamic`) on EXIT!

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
BASE_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt"
V4_1_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v4_1-NVFP4.basalt"
V5_1_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5_1-NVFP4.basalt"
BASALT_BIN="/home/chleba/Documents/basalt/engine/bin/basalt"
BASALT_SCRIPT="/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh"
PORT="${PORT:-8080}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SFT_MAX_SEQ_LEN="${SFT_MAX_SEQ_LEN:-2048}"
GRPO_CYCLES="${GRPO_CYCLES:-6}"
V5_1_VERIFIED_FLAG="$REPO_ROOT/results/v5_1_pack_verified.ok"

mkdir -p logs results results/matilda24 checkpoints

ts() { date "+%Y-%m-%d %H:%M:%S"; }

stop_basalt() {
  Q4_ENGINE_BIN="$BASALT_BIN" Q4_PACK_FILE="$V4_1_PACK" Q4_PORT="$PORT" "$BASALT_SCRIPT" stop || true
  sleep 2
}

restore_interactive_basalt() {
  local rc=$?
  echo ""
  echo "[$(ts)] === [EXIT TRAP rc=$rc] Restoring interactive Basalt (0.0.0.0:$PORT, vision=dynamic) ==="
  stop_basalt
  local serve_pack="$V4_1_PACK"
  if [[ -f "$V5_1_PACK" && -f "$V5_1_VERIFIED_FLAG" ]]; then
    serve_pack="$V5_1_PACK"
    echo "[$(ts)] Serving verified breadwen4 v5.1 pack: $serve_pack"
  else
    echo "[$(ts)] Restoring fallback breadwen4 v4.1 pack: $serve_pack"
  fi
  Q4_ENGINE_BIN="$BASALT_BIN" \
    Q4_PACK_FILE="$serve_pack" \
    Q4_HOST=0.0.0.0 \
    Q4_PORT="$PORT" \
    Q4_VISION=dynamic \
    Q4_PARALLEL=1 \
    "$BASALT_SCRIPT" start || true
}
trap restore_interactive_basalt EXIT

echo "================================================================================"
echo "[$(ts)] BREADWEN4 v5.1 CLEAN 100% ON-POLICY PIPELINE START"
echo "  Shared Experts: r=8, alpha=16 | QSA: r=24, alpha=48 | S=$SFT_MAX_SEQ_LEN | GRPO_CYCLES=$GRPO_CYCLES"
echo "================================================================================"

# ------------------------------------------------------------------------------
# Stage 1: Self-Distill 100 Anti-Slop Creative Rows ON-POLICY from Base Qwen4
# ------------------------------------------------------------------------------
if [[ ! -s data/v5_1_creative_onpolicy.jsonl ]]; then
  echo "[$(ts)] === [Stage 1] Starting untouched Base Qwen4 on 127.0.0.1:$PORT for ON-POLICY creative self-distill ==="
  stop_basalt
  Q4_ENGINE_BIN="$BASALT_BIN" \
    Q4_PACK_FILE="$BASE_PACK" \
    Q4_HOST=127.0.0.1 \
    Q4_PORT="$PORT" \
    Q4_VISION=off \
    Q4_PARALLEL=1 \
    "$BASALT_SCRIPT" start

  "$PYTHON" -u jepa_rsi/collect_v5_distill.py \
    --collect-onpolicy-creative \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --max-creative-prompts 160 \
    --target-creative 100 \
    --out-creative data/v5_1_creative_onpolicy.jsonl

  stop_basalt
fi

echo "[$(ts)] --- [Stage 1b] Assembling strictly 100% ON-POLICY verified_sft_v5_1.jsonl ---"
"$PYTHON" -u jepa_rsi/collect_v5_distill.py --assemble-v51

# ------------------------------------------------------------------------------
# Stage 2: Strict Low-KL SFT (r=8 Shared + r=24 QSA, 140 steps) + Contrastive JEPA
# ------------------------------------------------------------------------------
stop_basalt
if [[ ! -f checkpoints/v5_1_sft/lora/adapter_model.safetensors || ! -f checkpoints/v5_1_sft/contrastive_jepa_verifier.pt ]]; then
  echo "[$(ts)] === [Stage 2] Running v5.1 Low-KL On-Policy SFT (140 steps, kl_coef=0.18) + JEPA (800 steps) ==="
  "$PYTHON" -u jepa_rsi/stage0_5_sft.py \
    --sft-data data/verified_sft_v5_1.jsonl \
    --traces data/v5_traces_combined.jsonl \
    --out-dir checkpoints/v5_1_sft \
    --include-shared-experts \
    --lora-r 8 --lora-alpha 16 \
    --qsa-r 24 --qsa-alpha 48 \
    --domain-balanced-v51 \
    --sft-steps 140 --grad-accum 4 \
    --lr-lora 1.0e-5 --kl-coef 0.18 \
    --jepa-steps 800 --lr-jepa 3e-4 \
    --max-seq-len "$SFT_MAX_SEQ_LEN" \
    --seed 511
else
  echo "[$(ts)] === [Stage 2] checkpoints/v5_1_sft already present — skipping SFT ==="
fi

if [[ ! -f checkpoints/v5_1_sft/reranker_calibrated.ok ]]; then
  echo "[$(ts)] --- [Stage 2b] 5-fold CV Reranker Calibration ---"
  "$PYTHON" -u jepa_rsi/calibrate_reranker.py \
    --cycle-dir checkpoints/v5_1_sft \
    --traces data/v5_traces_combined.jsonl \
    --out-ckpt checkpoints/v5_1_sft/contrastive_jepa_verifier.pt \
    --max-seq-len 1280
  touch checkpoints/v5_1_sft/reranker_calibrated.ok
fi

# ------------------------------------------------------------------------------
# Stage 3: Basalt-Accelerated Low-KL On-Policy GRPO (6 cycles x 24 x 4 = 576 rollouts)
# ------------------------------------------------------------------------------
FINAL_CYC_DIR=$(printf "checkpoints/v5_1_stage1/cycle_%03d" "$GRPO_CYCLES")
echo "[$(ts)] === [Stage 3] Running v5.1 Low-KL Basalt GRPO ($GRPO_CYCLES cycles, kl_coef=0.15, max_rollout_kl=1.5) ==="
"$PYTHON" -u jepa_rsi/stage1_basalt_grpo.py \
  --tasks-train data/tasks_train_v5.jsonl \
  --init-lora checkpoints/v5_1_sft/lora \
  --init-jepa checkpoints/v5_1_sft/contrastive_jepa_verifier.pt \
  --out-dir checkpoints/v5_1_stage1 \
  --cycles "$GRPO_CYCLES" \
  --tasks-per-cycle 24 \
  --k-rollouts 4 \
  --grpo-accum-tasks 4 \
  --low-tokens 640 \
  --threejs-tokens 1536 \
  --high-tokens 2560 \
  --low-max-seq-len 1024 \
  --high-max-seq-len 2048 \
  --kl-coef 0.15 \
  --lr-lora 5e-6 \
  --lr-jepa 1e-4 \
  --length-bonus 0.04 \
  --max-rollout-kl 1.5 \
  --seed 521

if [[ -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt ]]; then
  cp -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt "$FINAL_CYC_DIR/intact_reasoning_jepa.pt"
fi

# ------------------------------------------------------------------------------
# Stage 4: Forge Standalone `v5.1` Pack + Full 4-Suite Head-to-Head Evaluation
# ------------------------------------------------------------------------------
if [[ ! -f "$V5_1_VERIFIED_FLAG" ]]; then
  echo "[$(ts)] === [Stage 4a] Forging & Verifying Standalone $V5_1_PACK (160/160 bit-exact) ==="
  "$PYTHON" -u jepa_rsi/merge_to_basalt.py \
    --base-pack "$BASE_PACK" \
    --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
    --lora "$FINAL_CYC_DIR/lora" \
    --out-pack "$V5_1_PACK" \
    --overwrite \
    --verify
  touch "$V5_1_VERIFIED_FLAG"
fi

echo "[$(ts)] === [Stage 4b] Matilda-24 Paired Eval (MAX_PER_BENCH=15, 360 tasks) on breadwen4 v5.1 ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$V5_1_PACK" \
  --label v5_1 \
  --manage-basalt --port "$PORT" \
  --max-per-benchmark 15

"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --compare results/matilda24/base_records.jsonl results/matilda24/v5_1_records.jsonl \
  --cand-name "breadwen4 v5.1" \
  --out-md results/matilda24/MATILDA24_V5_1_REPORT.md

echo "[$(ts)] === [Stage 4c] Fixed 55-Task 3D Benchmark on breadwen4 v5.1 ==="
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_1_PACK" --label breadwen4_v5_1 \
  --tasks-val data/tasks_val_3d.jsonl \
  --out-json results/eval_3d55_fixed_v5_1.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4d] Suite 5 (40 Held-Out GLSL + Rust Tasks) on breadwen4 v5.1 ==="
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_1_PACK" --label breadwen4_v5_1 \
  --tasks-val data/tasks_val_v5_extra.jsonl \
  --out-json results/eval_v5_extra_v5_1.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4e] PyTorch Suite 3 (60 Strictly Held-Out General Non-Coding Tasks) on v5.1 ==="
stop_basalt
if [[ ! -f results/eval_general60_v5_1_c6.json ]]; then
  "$PYTHON" -u jepa_rsi/eval_rsi.py \
    --cycle-dir "$FINAL_CYC_DIR" \
    --tasks-val data/tasks_val_general_60.jsonl \
    --max-tasks 60 \
    --n-samples 1 \
    --max-new-tokens 1024 \
    --high-max-new-tokens 2048 \
    --reasoning-effort auto \
    --temperature 0.0 \
    --out-json results/eval_general60_v5_1_c6.json
fi

echo "================================================================================"
echo "[$(ts)] BREADWEN4 v5.1 CLEAN 100% ON-POLICY PIPELINE COMPLETE!"
echo "================================================================================"
