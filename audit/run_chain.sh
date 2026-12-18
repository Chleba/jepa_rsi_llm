#!/usr/bin/env bash
# Master chain: all model batches in priority order (EVAL_PLAN §3). Resume-safe.
set -u
cd /home/chleba/Documents/jepa_rsi_llm
M=/home/chleba/Documents/basalt/model/Inkling-2-Mini

echo "=== chain start $(date) ==="
bash audit/run_model_batch.sh base   "$M/Qwen4-35B-A3B-NVFP4.basalt"          C1 C3 C4 C6
bash audit/run_model_batch.sh v3     "$M/breadwen4-35b-a3b-NVFP4.basalt"      C1 C3 C4 C6
bash audit/run_model_batch.sh v2     "$M/audit-v2-Qwen4-35B-A3B-NVFP4.basalt" C2
bash audit/run_model_batch.sh v4_1   "$M/breadwen4-35b-a3b-v4_1-NVFP4.basalt" C2
bash audit/run_model_batch.sh v3_sft "$M/audit-v3sft-Qwen4-35B-A3B-NVFP4.basalt" C5
echo "=== chain done $(date) ==="
