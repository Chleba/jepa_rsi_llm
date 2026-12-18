#!/usr/bin/env bash
# Chain 2 (post scope change): base batch already running separately.
# Wait for it, then run v4_1 full cells + v4_1_sft ablation. Resume-safe.
set -u
cd /home/chleba/Documents/jepa_rsi_llm
M=/home/chleba/Documents/basalt/model/Inkling-2-Mini
BASE_PID="${1:-}"

if [ -n "$BASE_PID" ]; then
  echo "=== chain2 waiting for base batch pid $BASE_PID ==="
  while kill -0 "$BASE_PID" 2>/dev/null; do sleep 30; done
  echo "=== base batch finished $(date) ==="
fi

echo "=== chain2 start $(date) ==="
bash audit/run_model_batch.sh v4_1   "$M/breadwen4-35b-a3b-v4_1-NVFP4.basalt"    C1 C3 C4 C6
bash audit/run_model_batch.sh v4_1_sft "$M/audit-v41sft-Qwen4-35B-A3B-NVFP4.basalt" C5
echo "=== chain2 done $(date) ==="
