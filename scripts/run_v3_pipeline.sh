#!/usr/bin/env bash
# Portable end-to-end LoRA + Contrastive JEPA pipeline (clone -> train -> eval -> optional merge/HF upload).
#
# Never modifies base model weights in place! All outputs go into fresh directories.
#
# Common usages:
#   # 1. Full v3 train + calibrate + eval (auto-detects ./.venv or local venv):
#   bash scripts/run_v3_pipeline.sh
#
#   # 2. Train with external/Basalt OpenAI server for fast distillation (260 tok/s):
#   API_BASE=http://127.0.0.1:8080/v1 bash scripts/run_v3_pipeline.sh
#
#   # 3. Skip distillation (reuse existing data/verified_sft_tier1.jsonl) & only train + eval:
#   SKIP_DISTILL=1 bash scripts/run_v3_pipeline.sh
#
#   # 4. Also merge LoRA into a NEW standalone safetensors dir and upload compact adapter to HF:
#   bash scripts/run_v3_pipeline.sh \
#     --merge-safetensors models/Qwen4-35B-A3B-GPTQ-Int4-jepa-rsi-v3 \
#     --upload-hf your-user/qwen4-35b-a3b-jepa-rsi-v3

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Auto-resolve Python binary portably
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
  elif [[ -x "/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python" ]]; then
    PYTHON="/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python"
  else
    PYTHON="$(command -v python3)"
  fi
fi

MODEL_DIR="${MODEL_DIR:-models/Qwen4-35B-A3B-GPTQ-Int4}"
OUT_PREFIX="${OUT_PREFIX:-checkpoints/v3}"
SFT_DIR="${SFT_DIR:-${OUT_PREFIX}_sft}"
GRPO_DIR="${GRPO_DIR:-${OUT_PREFIX}_stage1}"
SFT_STEPS="${SFT_STEPS:-150}"
JEPA_STEPS="${JEPA_STEPS:-1000}"
GRPO_CYCLES="${GRPO_CYCLES:-4}"
DISTILL_BACKEND="${DISTILL_BACKEND:-pytorch}"   # or "openai"
API_BASE="${API_BASE:-http://127.0.0.1:8080/v1}"
SKIP_DISTILL="${SKIP_DISTILL:-0}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_GRPO="${SKIP_GRPO:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

MERGE_ST_OUT=""
MERGE_BASALT_PACK=""
MERGE_BASALT_OUT=""
UPLOAD_HF_REPO=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --merge-safetensors) MERGE_ST_OUT="$2"; shift 2 ;;
    --basalt-pack) MERGE_BASALT_PACK="$2"; shift 2 ;;
    --merge-basalt) MERGE_BASALT_OUT="$2"; shift 2 ;;
    --upload-hf) UPLOAD_HF_REPO="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p logs results

echo "=== [Config] PYTHON=$PYTHON | MODEL_DIR=$MODEL_DIR | SFT_DIR=$SFT_DIR | GRPO_DIR=$GRPO_DIR ==="

# 1. Prepare deterministic train/val + general intelligence splits (idempotent)
if [[ ! -f data/tasks_train.jsonl || ! -f data/tasks_val.jsonl ]]; then
  echo "=== [1a] Preparing base coding + AIME splits ==="
  "$PYTHON" jepa_rsi/prepare_data.py --include-lcb --no-traces
fi
if [[ ! -f data/tasks_train_tier1.jsonl || ! -f data/tasks_val_tier1.jsonl ]]; then
  echo "=== [1b] Preparing Tier 1 dual-effort splits (LCB v6 + AIME 24/25 + MATH-500 L4-5) ==="
  "$PYTHON" jepa_rsi/prepare_tier1_data.py
fi
if [[ ! -f data/tasks_val_general.jsonl ]]; then
  echo "=== [1c] Preparing strictly held-out non-coding General Eval Suite (GPQA + MMLU-Pro + BBH) ==="
  "$PYTHON" jepa_rsi/prepare_general_eval.py
fi

# 2. High-effort verified distillation + SFT dataset build
if [[ "$SKIP_DISTILL" -eq 0 && ! -f data/verified_sft_tier1.jsonl ]]; then
  echo "=== [2a] Collecting high-effort verified traces (backend=$DISTILL_BACKEND) ==="
  EXTRA_BACKEND_ARGS=(--backend "$DISTILL_BACKEND")
  if [[ "$DISTILL_BACKEND" == "openai" ]]; then
    EXTRA_BACKEND_ARGS+=(--api-base "$API_BASE" --workers 1)
  else
    EXTRA_BACKEND_ARGS+=(--model-dir "$MODEL_DIR" --batch-size 4)
  fi
  "$PYTHON" -u jepa_rsi/collect_tier1_distill.py \
    --sources aime24 aime25 livecodebench_v6 math_l45 \
    --n-samples 4 --keep-per-task 2 --reasoning-effort high --max-tokens 6144 \
    "${EXTRA_BACKEND_ARGS[@]}"

  echo "=== [2b] Building 100%-sandbox-verified dual-effort SFT dataset ==="
  "$PYTHON" -u jepa_rsi/build_verified_sft.py \
    --tasks-train data/tasks_train_tier1.jsonl \
    --traces data/warmstart_traces.jsonl \
    --extra-distill-jsonl data/tier1_distill_verified.jsonl \
    --out data/verified_sft_tier1.jsonl \
    --max-chars 2800 --max-chars-high 10000
fi

# Ensure combined trace pool exists
if [[ ! -f data/tier1_traces_combined.jsonl ]]; then
  cat data/warmstart_traces.jsonl data/tier1_traces_all.jsonl > data/tier1_traces_combined.jsonl 2>/dev/null || \
    cp data/tier1_traces_all.jsonl data/tier1_traces_combined.jsonl
fi

# 3. Dual-effort KL-SFT + Contrastive Tangent JEPA + 5-fold CV Reranker Calibration
if [[ "$SKIP_SFT" -eq 0 ]]; then
  echo "=== [3a] Dual-Effort KL-Anchored SFT + Contrastive Tangent JEPA -> $SFT_DIR ==="
  "$PYTHON" -u jepa_rsi/stage0_5_sft.py \
    --model-dir "$MODEL_DIR" \
    --sft-data data/verified_sft_tier1.jsonl \
    --traces data/tier1_traces_combined.jsonl \
    --out-dir "$SFT_DIR" \
    --sft-steps "$SFT_STEPS" --grad-accum 4 --lr-lora 3e-5 --kl-coef 0.05 \
    --jepa-steps "$JEPA_STEPS" --lr-jepa 3e-4 --max-seq-len 2048 --seed 42

  echo "=== [3b] 5-Fold CV Reranker Calibration ==="
  "$PYTHON" -u jepa_rsi/calibrate_reranker.py \
    --model-dir "$MODEL_DIR" \
    --cycle-dir "$SFT_DIR" \
    --traces data/tier1_traces_combined.jsonl \
    --out-ckpt "$SFT_DIR/contrastive_jepa_verifier.pt" \
    --max-seq-len 2048 --folds 5
fi

# 4. Dual-Effort Stabilized GRPO
FINAL_CKPT="$SFT_DIR"
if [[ "$SKIP_GRPO" -eq 0 ]]; then
  echo "=== [4] Dual-Effort Stabilized GRPO ($GRPO_CYCLES cycles) -> $GRPO_DIR ==="
  "$PYTHON" -u jepa_rsi/stage1_rsi_v2.py \
    --model-dir "$MODEL_DIR" \
    --tasks-train data/tasks_train_tier1.jsonl \
    --init-lora "$SFT_DIR/lora" \
    --init-jepa "$SFT_DIR/contrastive_jepa_verifier.pt" \
    --out-dir "$GRPO_DIR" \
    --cycles "$GRPO_CYCLES" --tasks-per-cycle 12 --grpo-accum-tasks 4 \
    --m-candidates 6 --k-keep 4 --rollout-batch 4 \
    --prefix-tokens 256 --answer-tokens 384 --max-seq-len 1024 \
    --dual-effort --high-prefix-tokens 768 --high-answer-tokens 1024 --high-max-seq-len 2048 \
    --kl-coef 0.08 --lr-lora 1e-5 --lr-jepa 1e-4 --seed 202
  FINAL_CKPT="$(printf '%s/cycle_%03d' "$GRPO_DIR" "$GRPO_CYCLES")"
fi

# 5. Held-out evaluations (Coding/Math + Non-Coding General Intelligence)
if [[ "$SKIP_EVAL" -eq 0 ]]; then
  echo "=== [5a] Held-out Coding/Math Eval (104 unseen tasks, low effort) ==="
  "$PYTHON" -u jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val.jsonl \
    --cycle-dir "$FINAL_CKPT" \
    --max-tasks 104 --n-samples 4 --max-new-tokens 640 --temperature 0.6 --reasoning-effort low \
    --out-json results/eval_v3_full104.json

  echo "=== [5b] Strictly Held-Out General Intelligence Eval (GPQA + MMLU-Pro + BBH) ==="
  "$PYTHON" -u jepa_rsi/eval_rsi.py \
    --model-dir "$MODEL_DIR" \
    --tasks-val data/tasks_val_general.jsonl \
    --cycle-dir "$FINAL_CKPT" \
    --max-tasks 170 --n-samples 1 --temperature 0.0 \
    --reasoning-effort auto --max-new-tokens 640 --high-max-new-tokens 2048 \
    --out-json results/eval_v3_general.json
fi

# 6. Optional non-destructive merges & Hugging Face upload
if [[ -n "$MERGE_ST_OUT" ]]; then
  echo "=== [6a] Lossless non-destructive safetensors merge -> $MERGE_ST_OUT ==="
  "$PYTHON" jepa_rsi/merge_safetensors.py \
    --base-model "$MODEL_DIR" \
    --lora "$FINAL_CKPT/lora" \
    --out-dir "$MERGE_ST_OUT" \
    --verify-tensors
fi

if [[ -n "$MERGE_BASALT_OUT" ]]; then
  echo "=== [6b] Surgical non-destructive Basalt .basalt merge -> $MERGE_BASALT_OUT ==="
  BASALT_ARGS=(--base-model "$MODEL_DIR" --lora "$FINAL_CKPT/lora" --out-pack "$MERGE_BASALT_OUT" --verify)
  if [[ -n "$MERGE_BASALT_PACK" ]]; then
    BASALT_ARGS+=(--base-pack "$MERGE_BASALT_PACK")
  fi
  "$PYTHON" jepa_rsi/merge_to_basalt.py "${BASALT_ARGS[@]}"
fi

if [[ -n "$UPLOAD_HF_REPO" ]]; then
  echo "=== [6c] Staging & uploading compact adapter + JEPA bundle -> $UPLOAD_HF_REPO ==="
  CYCLE_DIR="$FINAL_CKPT" bash hf/prepare_hf_release.sh --upload "$UPLOAD_HF_REPO"
fi

echo "=== Pipeline DONE! Winning checkpoint: $FINAL_CKPT ==="
