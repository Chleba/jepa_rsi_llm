#!/usr/bin/env bash
# Definitive `breadwen-35b-a3b` v5.2 Overnight Pipeline:
#   - Closes every remaining v5.1 gap (FinQA clean-scalar, IFEval RLVR casing/format,
#     LegalBench clean bare answers, MedQA, Multilingual Math incl. Czech, ZebraLogic CSP,
#     3D-Code truncation fix, GLSL & Rust systems)
#   - Adds bonus Hard Verifiable Math (DeepMath-103K diff 5.5-8.5 + NuminaMath-1.5)
#     and Next-Level 3D/CAD/WebGL (ThreeJS-3D-Scenes-v2 Chromium+Vision + Parametric CAD + SDF)
#   - Strictly 100% ON-POLICY with Difficulty-Sweet-Spot GRPO filtering (10 cycles x 96 = 960 rollouts)
#   - Full 5-Suite + FULL 2,396-Task Paired Matilda-24 Verification + Guaranteed Interactive Basalt Restore!

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
BASE_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt"
V5_1_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5_1-NVFP4.basalt"
V5_2_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5_2-NVFP4.basalt"
BASALT_BIN="/home/chleba/Documents/basalt/engine/bin/basalt"
BASALT_SCRIPT="/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh"
PORT="${PORT:-8080}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SFT_MAX_SEQ_LEN="${SFT_MAX_SEQ_LEN:-2048}"
SFT_STEPS="${SFT_STEPS:-180}"
GRPO_CYCLES="${GRPO_CYCLES:-10}"
INIT_LORA="${INIT_LORA:-}"
V5_2_VERIFIED_FLAG="$REPO_ROOT/results/v5_2_pack_verified.ok"

mkdir -p logs results results/matilda24 checkpoints

ts() { date "+%Y-%m-%d %H:%M:%S"; }

stop_basalt() {
  Q4_ENGINE_BIN="$BASALT_BIN" Q4_PACK_FILE="$V5_1_PACK" Q4_PORT="$PORT" "$BASALT_SCRIPT" stop || true
  sleep 2
}

restore_interactive_basalt() {
  local rc=$?
  echo ""
  echo "[$(ts)] === [EXIT TRAP rc=$rc] Restoring interactive Basalt (0.0.0.0:$PORT, vision=dynamic) ==="
  stop_basalt
  local serve_pack="$V5_1_PACK"
  if [[ -f "$V5_2_PACK" && -f "$V5_2_VERIFIED_FLAG" ]]; then
    serve_pack="$V5_2_PACK"
    echo "[$(ts)] Serving verified breadwen4 v5.2 pack: $serve_pack"
  else
    echo "[$(ts)] Restoring banked breadwen4 v5.1 pack: $serve_pack"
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
echo "[$(ts)] BREADWEN-35B-A3B v5.2 DEFINITIVE OVERNIGHT PIPELINE START"
echo "  Shared: r=8, a=16 | QSA: r=24, a=48 | SFT_STEPS=$SFT_STEPS | GRPO_CYCLES=$GRPO_CYCLES"
echo "  INIT_LORA=${INIT_LORA:-<fresh zero-init from Base Qwen4>}"
echo "================================================================================"

# ------------------------------------------------------------------------------
# Stage 0: Ensure Zero-Leakage v5.2 Task Pool Exists
# ------------------------------------------------------------------------------
if [[ ! -s data/v5_2_new_tasks.jsonl ]]; then
  echo "[$(ts)] === [Stage 0] Building zero-leakage v5.2 task pool ==="
  "$PYTHON" -u jepa_rsi/prepare_v5_2_data.py
fi

# ------------------------------------------------------------------------------
# Stage 1a: 100% On-Policy Distillation & Difficulty-Sweet-Spot Screening (K=3)
# ------------------------------------------------------------------------------
TOTAL_NEW=$(wc -l < data/v5_2_new_tasks.jsonl)
DONE_NEW=0
[[ -f data/v5_2_distill_stats.jsonl ]] && DONE_NEW=$(wc -l < data/v5_2_distill_stats.jsonl)
if (( DONE_NEW < TOTAL_NEW )); then
  echo "[$(ts)] === [Stage 1a] Starting v5.1 on 127.0.0.1:$PORT for 100% on-policy distill + difficulty filter ($DONE_NEW/$TOTAL_NEW done) ==="
  stop_basalt
  Q4_ENGINE_BIN="$BASALT_BIN" \
    Q4_PACK_FILE="$V5_1_PACK" \
    Q4_HOST=127.0.0.1 \
    Q4_PORT="$PORT" \
    Q4_VISION=off \
    Q4_PARALLEL=1 \
    "$BASALT_SCRIPT" start

  "$PYTHON" -u jepa_rsi/collect_v5_2_onpolicy.py \
    --distill-and-filter \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --tasks-in data/v5_2_new_tasks.jsonl \
    --out-sft data/v5_2_distill_verified.jsonl \
    --out-traces data/v5_2_distill_traces.jsonl \
    --out-stats data/v5_2_distill_stats.jsonl \
    --k-samples 3

  stop_basalt
else
  echo "[$(ts)] === [Stage 1a] On-policy distill already complete ($DONE_NEW/$TOTAL_NEW) — skipping ==="
fi

# ------------------------------------------------------------------------------
# Stage 1b: Headless Chromium WebGL + Basalt Vision Self-Critique on ThreeJS-v2
# ------------------------------------------------------------------------------
if [[ ! -s data/v5_2_visual3d_sft.jsonl ]]; then
  echo "[$(ts)] === [Stage 1b] Starting v5.1 with Vision ON for Chromium+Vision Three.js 3D self-critique ==="
  stop_basalt
  Q4_ENGINE_BIN="$BASALT_BIN" \
    Q4_PACK_FILE="$V5_1_PACK" \
    Q4_HOST=127.0.0.1 \
    Q4_PORT="$PORT" \
    Q4_VISION=dynamic \
    Q4_PARALLEL=1 \
    "$BASALT_SCRIPT" start

  "$PYTHON" -u jepa_rsi/visual_3d_renderer.py \
    --collect-visual-sft \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --prompts-file data/v5_2_threejs_prompts.jsonl \
    --max-scenes 36 \
    --min-score 7.0 \
    --out-sft data/v5_2_visual3d_sft.jsonl \
    --out-repair data/v5_2_visual3d_repairs.jsonl \
    --render-dir logs/v5_2_visual3d_renders || true

  stop_basalt
else
  echo "[$(ts)] === [Stage 1b] data/v5_2_visual3d_sft.jsonl already present — skipping ==="
fi

# ------------------------------------------------------------------------------
# Stage 1c: Assemble Strictly 100% On-Policy SFT + Difficulty-Filtered GRPO Pool
# ------------------------------------------------------------------------------
echo "[$(ts)] === [Stage 1c] Assembling verified_sft_v5_2.jsonl & difficulty-filtered tasks_train_v5_2_grpo.jsonl ==="
"$PYTHON" -u jepa_rsi/collect_v5_2_onpolicy.py --assemble-v52

# ------------------------------------------------------------------------------
# Stage 2: 9-Domain Low-KL On-Policy SFT (160 BF16 Targets) + Contrastive JEPA
# ------------------------------------------------------------------------------
stop_basalt
if [[ ! -f checkpoints/v5_2_sft/lora/adapter_model.safetensors || ! -f checkpoints/v5_2_sft/contrastive_jepa_verifier.pt ]]; then
  echo "[$(ts)] === [Stage 2] Running v5.2 9-Domain Low-KL On-Policy SFT ($SFT_STEPS steps, kl_coef=0.20) + JEPA (800 steps) ==="
  SFT_INIT_ARGS=()
  if [[ -n "$INIT_LORA" ]]; then
    SFT_INIT_ARGS=(--init-lora "$INIT_LORA")
  fi
  "$PYTHON" -u jepa_rsi/stage0_5_sft.py \
    --sft-data data/verified_sft_v5_2.jsonl \
    --traces data/v5_2_traces_combined.jsonl \
    --out-dir checkpoints/v5_2_sft \
    --include-shared-experts \
    --lora-r 8 --lora-alpha 16 \
    --qsa-r 24 --qsa-alpha 48 \
    --domain-balanced-v52 \
    --sft-steps "$SFT_STEPS" --grad-accum 4 \
    --lr-lora 8.0e-6 --kl-coef 0.20 \
    --jepa-steps 800 --lr-jepa 3e-4 \
    --max-seq-len "$SFT_MAX_SEQ_LEN" \
    --seed 522 \
    "${SFT_INIT_ARGS[@]}"
else
  echo "[$(ts)] === [Stage 2] checkpoints/v5_2_sft already present — skipping SFT ==="
fi

if [[ ! -f checkpoints/v5_2_sft/reranker_calibrated.ok ]]; then
  echo "[$(ts)] --- [Stage 2b] 5-fold CV Reranker Calibration ---"
  "$PYTHON" -u jepa_rsi/calibrate_reranker.py \
    --cycle-dir checkpoints/v5_2_sft \
    --traces data/v5_2_traces_combined.jsonl \
    --out-ckpt checkpoints/v5_2_sft/contrastive_jepa_verifier.pt \
    --max-seq-len 1280
  touch checkpoints/v5_2_sft/reranker_calibrated.ok
fi

# ------------------------------------------------------------------------------
# Stage 3: 10-Cycle Difficulty-Filtered Basalt-Accelerated Low-KL GRPO (960 rollouts)
# ------------------------------------------------------------------------------
FINAL_CYC_DIR=$(printf "checkpoints/v5_2_stage1/cycle_%03d" "$GRPO_CYCLES")
echo "[$(ts)] === [Stage 3] Running v5.2 Basalt GRPO ($GRPO_CYCLES cycles x 24 x 4 = $((GRPO_CYCLES*96)) rollouts, kl_coef=0.16) ==="
"$PYTHON" -u jepa_rsi/stage1_basalt_grpo.py \
  --tasks-train data/tasks_train_v5_2_grpo.jsonl \
  --init-lora checkpoints/v5_2_sft/lora \
  --init-jepa checkpoints/v5_2_sft/contrastive_jepa_verifier.pt \
  --out-dir checkpoints/v5_2_stage1 \
  --cycles "$GRPO_CYCLES" \
  --tasks-per-cycle 24 \
  --k-rollouts 4 \
  --grpo-accum-tasks 4 \
  --low-tokens 768 \
  --threejs-tokens 1792 \
  --high-tokens 3072 \
  --low-max-seq-len 1024 \
  --high-max-seq-len 2048 \
  --kl-coef 0.16 \
  --lr-lora 4.5e-6 \
  --lr-jepa 1e-4 \
  --length-bonus 0.05 \
  --max-rollout-kl 1.4 \
  --seed 532

if [[ -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt ]]; then
  cp -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt "$FINAL_CYC_DIR/intact_reasoning_jepa.pt"
fi

# ------------------------------------------------------------------------------
# Stage 4: Forge Standalone `v5.2` Pack (160/160 Bit-Exact) + Full 5-Suite Gate
# ------------------------------------------------------------------------------
if [[ ! -f "$V5_2_VERIFIED_FLAG" ]]; then
  echo "[$(ts)] === [Stage 4a] Forging & Verifying Standalone $V5_2_PACK (160/160 bit-exact) ==="
  "$PYTHON" -u jepa_rsi/merge_to_basalt.py \
    --base-pack "$BASE_PACK" \
    --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
    --lora "$FINAL_CYC_DIR/lora" \
    --out-pack "$V5_2_PACK" \
    --overwrite \
    --verify
  touch "$V5_2_VERIFIED_FLAG"
fi

echo "[$(ts)] === [Stage 4b] Fixed 55-Task 3D Benchmark on breadwen4 v5.2 ==="
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_2_PACK" --label breadwen4_v5_2 \
  --tasks-val data/tasks_val_3d.jsonl \
  --out-json results/eval_3d55_fixed_v5_2.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4c] Suite 5 (40 Held-Out GLSL + Rust Tasks) on breadwen4 v5.2 ==="
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_2_PACK" --label breadwen4_v5_2 \
  --tasks-val data/tasks_val_v5_extra.jsonl \
  --out-json results/eval_v5_extra_v5_2.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4d] FULL 2,396-Task Paired Matilda-24 Benchmark on breadwen4 v5.2 (~90m, Base already banked!) ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$V5_2_PACK" \
  --label v5_2 \
  --out-dir results/matilda24 \
  --manage-basalt --port "$PORT" \
  --max-per-benchmark 0

"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --compare results/matilda24/base_records.jsonl results/matilda24/v5_2_records.jsonl \
  --cand-name "breadwen-35b-a3b (v5.2)" \
  --out-md results/matilda24/MATILDA24_FULL_V5_2_REPORT.md

echo "[$(ts)] === [Stage 4e] PyTorch Suite 3 (60 Strictly Held-Out General Non-Coding + eff_rank_z9) on v5.2 ==="
stop_basalt
if [[ ! -f results/eval_general60_v5_2.json ]]; then
  "$PYTHON" -u jepa_rsi/eval_rsi.py \
    --cycle-dir "$FINAL_CYC_DIR" \
    --tasks-val data/tasks_val_general_60.jsonl \
    --max-tasks 60 \
    --n-samples 1 \
    --max-new-tokens 1024 \
    --high-max-new-tokens 2048 \
    --reasoning-effort auto \
    --temperature 0.0 \
    --out-json results/eval_general60_v5_2.json
fi

echo "================================================================================"
echo "[$(ts)] BREADWEN-35B-A3B v5.2 DEFINITIVE OVERNIGHT PIPELINE COMPLETE!"
echo "================================================================================"
