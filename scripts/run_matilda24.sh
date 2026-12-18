#!/usr/bin/env bash
# End-to-end paired Matilda-24 evaluation comparing untouched Base Qwen4-35B-A3B vs. breadwen4 v4.1
# on Basalt NVFP4 (260 tok/s), then automatically restores breadwen4 v4.1 with Vision ON!
#
# Usage:
#   # Dry-run (builds dataset if missing, verifies all 24 benchmarks, touches ZERO GPU):
#   bash scripts/run_matilda24.sh --dry-run
#
#   # Full paired run (~3.5-5h total for BOTH v4.1 and Base across all 24 benchmarks; 100% resumable!):
#   bash scripts/run_matilda24.sh
#
#   # Fast 15-per-benchmark smoke run (~20 min total):
#   MAX_PER_BENCH=15 bash scripts/run_matilda24.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python}"
BASE_PACK="${BASE_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt}"
CAND_PACK="${CAND_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v4_1-NVFP4.basalt}"
CAND_LABEL="${CAND_LABEL:-v4_1}"
CAND_NAME="${CAND_NAME:-breadwen4 v4.1}"
PRESET="${PRESET:-standard}"
MAX_PER_BENCH="${MAX_PER_BENCH:-0}"
PORT="${PORT:-8080}"
BASALT_BIN="${BASALT_BIN:-/home/chleba/Documents/basalt/engine/bin/basalt}"
BASALT_SCRIPT="${BASALT_SCRIPT:-/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh}"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

if [[ ! -f data/matilda24_suite.jsonl ]]; then
  echo "=== [0] Building 24-benchmark Matilda-Quokka suite (preset=$PRESET) ==="
  "$PYTHON" -u jepa_rsi/prepare_matilda24.py --preset "$PRESET" --out data/matilda24_suite.jsonl
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  "$PYTHON" -u jepa_rsi/eval_matilda24.py --suite data/matilda24_suite.jsonl --label "$CAND_LABEL" --max-per-benchmark "$MAX_PER_BENCH" --dry-run
  exit 0
fi

restore_interactive_basalt() {
  echo "=== [RESTORE] Restoring interactive $CAND_NAME Basalt server on 0.0.0.0:$PORT (vision=dynamic) ==="
  Q4_ENGINE_BIN="$BASALT_BIN" Q4_PACK_FILE="$CAND_PACK" Q4_PORT="$PORT" "$BASALT_SCRIPT" stop || true
  Q4_ENGINE_BIN="$BASALT_BIN" Q4_PACK_FILE="$CAND_PACK" Q4_HOST=0.0.0.0 Q4_PORT="$PORT" Q4_VISION=dynamic Q4_PARALLEL=1 "$BASALT_SCRIPT" start || true
}
trap restore_interactive_basalt EXIT

echo "=== [1/3] Evaluating $CAND_NAME across all 24 Matilda benchmarks ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$CAND_PACK" --label "$CAND_LABEL" \
  --manage-basalt --port "$PORT" --max-per-benchmark "$MAX_PER_BENCH"

echo "=== [2/3] Evaluating untouched Base Qwen4-35B-A3B across all 24 Matilda benchmarks ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --suite data/matilda24_suite.jsonl \
  --pack "$BASE_PACK" --label base \
  --manage-basalt --port "$PORT" --max-per-benchmark "$MAX_PER_BENCH"

echo "=== [3/3] Generating paired 24-benchmark Markdown report + 95% bootstrap CI ==="
"$PYTHON" -u jepa_rsi/eval_matilda24.py \
  --compare "results/matilda24/base_records.jsonl" "results/matilda24/${CAND_LABEL}_records.jsonl" \
  --cand-name "$CAND_NAME" \
  --out-md "results/matilda24/MATILDA24_REPORT.md"
