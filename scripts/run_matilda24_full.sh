#!/usr/bin/env bash
set -euo pipefail

REPO="/home/chleba/Documents/jepa_rsi_llm"
PY="/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python"
BASALT_SCRIPT="/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh"
BASE_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt"
V51_PACK="/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5_1-NVFP4.basalt"

cd "$REPO"
mkdir -p logs results/matilda24/quick360_backup

# Preserve 360-task quick snapshots if not already backed up
if [[ ! -f results/matilda24/quick360_backup/base_records.jsonl && -f results/matilda24/base_records.jsonl ]]; then
  cp results/matilda24/base_records.jsonl results/matilda24/quick360_backup/base_records.jsonl
fi
if [[ ! -f results/matilda24/quick360_backup/v5_1_records.jsonl && -f results/matilda24/v5_1_records.jsonl ]]; then
  cp results/matilda24/v5_1_records.jsonl results/matilda24/quick360_backup/v5_1_records.jsonl
fi

restore_interactive() {
  echo "[matilda24-full] Restoring interactive Basalt server (breadwen4 v5.1, 0.0.0.0:8080, --vision dynamic)..."
  Q4_ENGINE_BIN="/home/chleba/Documents/basalt/engine/bin/basalt" \
  Q4_PACK_FILE="$V51_PACK" Q4_HOST="0.0.0.0" Q4_PORT="8080" Q4_VISION="dynamic" Q4_PARALLEL="1" \
    "$BASALT_SCRIPT" start || true
}
trap restore_interactive EXIT

echo "========================================================================"
echo "[matilda24-full] START $(date -Is)"
echo "  Suite: data/matilda24_suite.jsonl (2,396 tasks across 24 benchmarks)"
echo "  Step 1/3: breadwen-35b-a3b (v5.1) — resuming from existing records"
echo "  Step 2/3: Base Qwen4-35B-A3B     — resuming from existing records"
echo "  Step 3/3: Paired bootstrap report -> results/matilda24/MATILDA24_FULL_V5_1_REPORT.md"
echo "========================================================================"

"$PY" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$V51_PACK" \
  --label v5_1 \
  --out-dir results/matilda24 \
  --max-per-benchmark 0 \
  --manage-basalt

echo "[matilda24-full] v5.1 DONE $(date -Is) — starting Base Qwen4-35B-A3B..."

"$PY" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$BASE_PACK" \
  --label base \
  --out-dir results/matilda24 \
  --max-per-benchmark 0 \
  --manage-basalt

echo "[matilda24-full] Base DONE $(date -Is) — generating full paired report..."

"$PY" -u jepa_rsi/eval_matilda24.py \
  --compare results/matilda24/base_records.jsonl results/matilda24/v5_1_records.jsonl \
  --cand-name "breadwen-35b-a3b (v5.1)" \
  --out-md results/matilda24/MATILDA24_FULL_V5_1_REPORT.md

echo "========================================================================"
echo "[matilda24-full] ALL DONE $(date -Is)"
echo "========================================================================"
