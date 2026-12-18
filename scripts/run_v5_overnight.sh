#!/usr/bin/env bash
# Fully Automated Overnight `breadwen4 v5` Pipeline (Shared Experts + Gentle QSA + Rich 3D/GLSL/Rust/Creative/IF).
#
# Resumable at every stage, zero base-pack modification, guaranteed interactive Basalt restore (`--vision dynamic`) on EXIT!
#
# Stages:
#   1. Basalt v4.1 (`vision=dynamic`) Distillation on 170 new train tasks (GLSL, Rust, IFEval, LongCtx)
#      + 36 Chromium WebGL rendered & Vision-critiqued 3D scenes + visual self-repairs (~20 min)
#   2. Phase 5D: KL-Anchored 6-Domain SFT (160 targets: r=32 Shared Experts + r=16 QSA, 220 steps)
#      + Contrastive Tangent JEPA (1000 steps) + 5-fold CV Reranker Calibration (~2.2 hrs)
#   3. Phase 5E: Basalt-Accelerated On-Policy Dual-Effort GRPO (10 cycles x 24 tasks x 4 rollouts = 960 rollouts) (~2.0 hrs)
#   4. Phase 5F: Forge standalone `breadwen4-35b-a3b-v5-NVFP4.basalt` (`--verify`), then evaluate:
#      - Matilda-24 Paired Eval (`MAX_PER_BENCH=15`, 360 tasks vs cached Base)
#      - Fixed 55-Task 3D Benchmark
#      - Suite 5 (40 GLSL + Rust Held-Out Tasks: Base vs v4.1 vs v5)
#      - PyTorch Suite 3 (60 Strictly Held-Out General Tasks: GPQA-D, MMLU-Pro, BBH)
#   5. EXIT trap restores interactive Basalt (`--vision dynamic` on 0.0.0.0:8080, serving `v5` if verified else `v4.1`).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
BASE_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt"
V4_1_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v4_1-NVFP4.basalt"
V5_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5-NVFP4.basalt"
BASALT_BIN="/home/chleba/Documents/basalt/engine/bin/basalt"
BASALT_SCRIPT="/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh"
PORT="${PORT:-8080}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SFT_MAX_SEQ_LEN="${SFT_MAX_SEQ_LEN:-2048}"
GRPO_CYCLES="${GRPO_CYCLES:-10}"
V5_VERIFIED_FLAG="$REPO_ROOT/results/v5_pack_verified.ok"

mkdir -p logs results results/matilda24 checkpoints

ts() { date "+%Y-%m-%d %H:%M:%S"; }

stop_basalt() {
  Q4_ENGINE_BIN="$BASALT_BIN" Q4_PACK_FILE="$V4_1_PACK" Q4_PORT="$PORT" "$BASALT_SCRIPT" stop || true
  # Wait up to 15s for GPU VRAM to fully clear
  sleep 2
}

restore_interactive_basalt() {
  local rc=$?
  echo ""
  echo "[$(ts)] === [EXIT TRAP rc=$rc] Restoring interactive Basalt (0.0.0.0:$PORT, vision=dynamic) ==="
  stop_basalt
  local serve_pack="$V4_1_PACK"
  if [[ -f "$V5_PACK" && -f "$V5_VERIFIED_FLAG" ]]; then
    serve_pack="$V5_PACK"
    echo "[$(ts)] Serving verified breadwen4 v5 pack: $serve_pack"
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
echo "[$(ts)] BREADWEN4 v5 AUTOMATED OVERNIGHT PIPELINE START"
echo "  SFT_MAX_SEQ_LEN=$SFT_MAX_SEQ_LEN | GRPO_CYCLES=$GRPO_CYCLES"
echo "================================================================================"

# ------------------------------------------------------------------------------
# Stage 0: Ensure zero-leakage v5 task & HF SFT files exist
# ------------------------------------------------------------------------------
if [[ ! -f data/tasks_train_v5.jsonl || ! -f data/v5_new_train_tasks.jsonl || ! -f data/v5_hf_sft_slice.jsonl ]]; then
  echo "[$(ts)] === [Stage 0] Building zero-leakage v5 datasets ==="
  "$PYTHON" -u jepa_rsi/prepare_v5_data.py
fi

# ------------------------------------------------------------------------------
# Stage 1: Basalt v4.1 (vision=dynamic) Distillation + Visual-3D Self-Critique
# ------------------------------------------------------------------------------
NEED_DISTILL=0
if [[ ! -s data/v5_distill_verified.jsonl || ! -s data/v5_distill_traces_all.jsonl ]]; then
  NEED_DISTILL=1
fi
NEED_VIS3D=0
if [[ ! -s data/v5_visual3d_sft.jsonl ]]; then
  NEED_VIS3D=1
fi

if [[ "$NEED_DISTILL" -eq 1 || "$NEED_VIS3D" -eq 1 ]]; then
  echo "[$(ts)] === [Stage 1] Starting local Basalt v4.1 (127.0.0.1:$PORT, vision=dynamic) for v5 distillation ==="
  stop_basalt
  Q4_ENGINE_BIN="$BASALT_BIN" \
    Q4_PACK_FILE="$V4_1_PACK" \
    Q4_HOST=127.0.0.1 \
    Q4_PORT="$PORT" \
    Q4_VISION=dynamic \
    Q4_PARALLEL=1 \
    "$BASALT_SCRIPT" start

  if [[ "$NEED_DISTILL" -eq 1 ]]; then
    echo "[$(ts)] --- [Stage 1a] Distilling 170 new v5 train tasks (GLSL, Rust, IFEval, LongCtx) ---"
    "$PYTHON" -u jepa_rsi/collect_v5_distill.py \
      --collect \
      --api-base "http://127.0.0.1:${PORT}/v1" \
      --tasks-in data/v5_new_train_tasks.jsonl \
      --k-samples 2 \
      --out-sft data/v5_distill_verified.jsonl \
      --out-traces data/v5_distill_traces_all.jsonl
  fi

  if [[ "$NEED_VIS3D" -eq 1 ]]; then
    echo "[$(ts)] --- [Stage 1b] Collecting 36 Chromium+Vision verified Three.js 3D scenes & visual repairs ---"
    "$PYTHON" -u jepa_rsi/visual_3d_renderer.py \
      --collect-visual-sft \
      --api-base "http://127.0.0.1:${PORT}/v1" \
      --max-scenes 36 \
      --min-score 7.0 \
      --out-sft data/v5_visual3d_sft.jsonl \
      --out-repair data/v5_visual3d_repairs.jsonl \
      --render-dir logs/v5_visual3d_renders
  fi

  echo "[$(ts)] --- Stopping Basalt to free all 32 GiB VRAM before PyTorch SFT ---"
  stop_basalt
fi

echo "[$(ts)] --- [Stage 1c] Assembling zero-leakage verified_sft_v5.jsonl & v5_traces_combined.jsonl ---"
"$PYTHON" -u jepa_rsi/collect_v5_distill.py --assemble

# ------------------------------------------------------------------------------
# Stage 2 (Phase 5D): KL-Anchored 6-Domain SFT (160 targets) + Contrastive JEPA
# ------------------------------------------------------------------------------
stop_basalt
if [[ ! -f checkpoints/v5_sft/lora/adapter_model.safetensors || ! -f checkpoints/v5_sft/contrastive_jepa_verifier.pt ]]; then
  echo "[$(ts)] === [Stage 2/Phase 5D] Running 6-Domain Shared-Expert + Gentle-QSA SFT + Contrastive JEPA ==="
  "$PYTHON" -u jepa_rsi/stage0_5_sft.py \
    --sft-data data/verified_sft_v5.jsonl \
    --traces data/v5_traces_combined.jsonl \
    --out-dir checkpoints/v5_sft \
    --include-shared-experts \
    --lora-r 32 --lora-alpha 64 \
    --qsa-r 16 --qsa-alpha 32 \
    --domain-balanced-v5 \
    --sft-steps 220 --grad-accum 4 \
    --lr-lora 2.0e-5 --kl-coef 0.08 \
    --jepa-steps 1000 --lr-jepa 3e-4 \
    --max-seq-len "$SFT_MAX_SEQ_LEN" \
    --seed 505
else
  echo "[$(ts)] === [Stage 2/Phase 5D] checkpoints/v5_sft already present — skipping SFT ==="
fi

if [[ ! -f checkpoints/v5_sft/reranker_calibrated.ok ]]; then
  echo "[$(ts)] --- [Stage 2b] 5-fold CV Reranker Calibration on v5_traces_combined.jsonl ---"
  "$PYTHON" -u jepa_rsi/calibrate_reranker.py \
    --cycle-dir checkpoints/v5_sft \
    --traces data/v5_traces_combined.jsonl \
    --out-ckpt checkpoints/v5_sft/contrastive_jepa_verifier.pt \
    --max-seq-len 1280
  touch checkpoints/v5_sft/reranker_calibrated.ok
fi

# ------------------------------------------------------------------------------
# Stage 3 (Phase 5E): Basalt-Accelerated On-Policy Dual-Effort GRPO (10 cycles)
# ------------------------------------------------------------------------------
FINAL_CYC_DIR=$(printf "checkpoints/v5_stage1/cycle_%03d" "$GRPO_CYCLES")
echo "[$(ts)] === [Stage 3/Phase 5E] Running Basalt-Accelerated On-Policy GRPO ($GRPO_CYCLES cycles x 24 x 4) ==="
"$PYTHON" -u jepa_rsi/stage1_basalt_grpo.py \
  --tasks-train data/tasks_train_v5.jsonl \
  --init-lora checkpoints/v5_sft/lora \
  --init-jepa checkpoints/v5_sft/contrastive_jepa_verifier.pt \
  --out-dir checkpoints/v5_stage1 \
  --cycles "$GRPO_CYCLES" \
  --tasks-per-cycle 24 \
  --k-rollouts 4 \
  --grpo-accum-tasks 4 \
  --low-tokens 640 \
  --threejs-tokens 1536 \
  --high-tokens 2560 \
  --low-max-seq-len 1024 \
  --high-max-seq-len 2048 \
  --kl-coef 0.10 \
  --lr-lora 8e-6 \
  --lr-jepa 1e-4 \
  --length-bonus 0.06 \
  --seed 515

# Copy 3-domain INTACT-JEPA verifier artifact into final v5 cycle directory
if [[ -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt ]]; then
  cp -f checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt "$FINAL_CYC_DIR/intact_reasoning_jepa.pt"
fi

# ------------------------------------------------------------------------------
# Stage 4 (Phase 5F): Forge Standalone `v5` Pack + Full Multi-Suite Evaluations
# ------------------------------------------------------------------------------
if [[ ! -f "$V5_VERIFIED_FLAG" ]]; then
  echo "[$(ts)] === [Stage 4a] Forging & Verifying Standalone $V5_PACK (160/160 bit-exact) ==="
  "$PYTHON" -u jepa_rsi/merge_to_basalt.py \
    --base-pack "$BASE_PACK" \
    --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
    --lora "$FINAL_CYC_DIR/lora" \
    --out-pack "$V5_PACK" \
    --overwrite \
    --verify
  touch "$V5_VERIFIED_FLAG"
fi

echo "[$(ts)] === [Stage 4b] Matilda-24 Paired Eval (MAX_PER_BENCH=15, 360 tasks) on breadwen4 v5 ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$V5_PACK" \
  --label v5 \
  --manage-basalt --port "$PORT" \
  --max-per-benchmark 15

"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --compare results/matilda24/base_records.jsonl results/matilda24/v5_records.jsonl \
  --cand-name "breadwen4 v5" \
  --out-md results/matilda24/MATILDA24_V5_REPORT.md

echo "[$(ts)] === [Stage 4c] Fixed 55-Task 3D Benchmark on breadwen4 v5 ==="
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_PACK" --label breadwen4_v5 \
  --tasks-val data/tasks_val_3d.jsonl \
  --out-json results/eval_3d55_fixed_v5.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4d] Suite 5 (40 Held-Out GLSL + Rust Tasks): Base vs v4.1 vs v5 ==="
if [[ ! -f results/eval_v5_extra_base.json ]]; then
  "$PYTHON" -u jepa_rsi/eval_basalt.py \
    --pack "$BASE_PACK" --label base \
    --tasks-val data/tasks_val_v5_extra.jsonl \
    --out-json results/eval_v5_extra_base.json \
    --port "$PORT"
fi
if [[ ! -f results/eval_v5_extra_v4_1.json ]]; then
  "$PYTHON" -u jepa_rsi/eval_basalt.py \
    --pack "$V4_1_PACK" --label breadwen4_v4_1 \
    --tasks-val data/tasks_val_v5_extra.jsonl \
    --out-json results/eval_v5_extra_v4_1.json \
    --port "$PORT"
fi
"$PYTHON" -u jepa_rsi/eval_basalt.py \
  --pack "$V5_PACK" --label breadwen4_v5 \
  --tasks-val data/tasks_val_v5_extra.jsonl \
  --out-json results/eval_v5_extra_v5.json \
  --port "$PORT"

echo "[$(ts)] === [Stage 4e] PyTorch Suite 3 (60 Strictly Held-Out General Non-Coding Tasks) on v5 ==="
stop_basalt
if [[ ! -f results/eval_general60_v5_c10.json ]]; then
  "$PYTHON" -u jepa_rsi/eval_rsi.py \
    --cycle-dir "$FINAL_CYC_DIR" \
    --tasks-val data/tasks_val_general_60.jsonl \
    --max-tasks 60 \
    --n-samples 1 \
    --max-new-tokens 1024 \
    --high-max-new-tokens 2048 \
    --reasoning-effort auto \
    --temperature 0.0 \
    --out-json results/eval_general60_v5_c10.json
fi

echo "================================================================================"
echo "[$(ts)] BREADWEN4 v5 AUTOMATED OVERNIGHT PIPELINE COMPLETE!"
echo "================================================================================"
