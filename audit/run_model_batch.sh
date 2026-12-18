#!/usr/bin/env bash
# Run all cells for ONE model pack (EVAL_PLAN §3). Usage:
#   run_model_batch.sh <model_label> <pack_path> <cells...>
# Cells: C1 (low, seeds 0,1,2, fresh+S1) | C3 (low 640, S1+P1+P3) | C4 (high, P1+P2+N1)
#        C6 (auto, S2-S4) | C2 (low, seed 0, fresh+S1) | C5 (low, seed 0, P1-P4+S1)
set -u
MODEL="$1"; PACK="$2"; shift 2
PORT=8091
PY=/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python
cd /home/chleba/Documents/jepa_rsi_llm

FRESH="data/audit/fresh_fresh_lcb_v6.jsonl data/audit/fresh_fresh_aime26.jsonl data/audit/fresh_fresh_bigcodebench.jsonl data/audit/fresh_fresh_math_l123.jsonl data/audit/fresh_fresh_gpqa_diamond.jsonl data/audit/fresh_fresh_mmlu_pro.jsonl data/audit/fresh_fresh_bbh.jsonl"
FNAMES="fresh_lcb_v6 fresh_aime26 fresh_bigcodebench fresh_math_l123 fresh_gpqa_diamond fresh_mmlu_pro fresh_bbh"

start_server() {
  # Kill any stale server on the port FIRST — a reused server would generate with the
  # WRONG pack while the run records would still claim the intended one.
  Q4_PORT=$PORT /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh stop >/dev/null 2>&1 || true
  sleep 3
  Q4_ENGINE_BIN=/home/chleba/Documents/basalt/engine/bin/basalt \
  Q4_PACK_FILE="$PACK" Q4_HOST=127.0.0.1 Q4_PORT=$PORT Q4_VISION=off Q4_PARALLEL=1 \
    /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh start >/dev/null 2>&1
  for i in $(seq 1 120); do
    sleep 2
    if curl -s -m 3 -H "Authorization: Bearer $(cat /home/chleba/Documents/basalt-qwen4/api_key)" \
       "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"value": "loaded"'; then
      break
    fi
    if [ $i -eq 120 ]; then echo "[batch $MODEL] SERVER FAILED TO LOAD"; exit 1; fi
  done
  # HARD GUARD: the loaded pack (from the server process cmdline) must equal $PACK.
  SPID=$(cat /tmp/basalt-qwen4-35b-$PORT.pid 2>/dev/null || echo 0)
  LOADED=$(tr '\0' ' ' < "/proc/$SPID/cmdline" 2>/dev/null | grep -o "[^ ]*\.basalt" | head -1)
  if [ "$LOADED" != "$PACK" ]; then
    echo "[batch $MODEL] PACK MISMATCH: loaded=$LOADED expected=$PACK — ABORTING"; exit 1
  fi
  echo "[batch $MODEL] server ready with pack $LOADED (pid $SPID)"
}

run() { echo "[batch $MODEL] RUN: $*"; "$PY" audit/audit_eval.py --pack "$PACK" --model-label "$MODEL" --port $PORT "$@"; }

for CELL in "$@"; do
  case "$CELL" in
    C1)
      start_server
      run --cell C1 --suite-files $FRESH data/tasks_val.jsonl \
          --suite-names $FNAMES old_104 \
          --effort low --max-tokens 4096 --seeds 0,1,2 --n-samples 4
      ;;
    C2)
      start_server
      run --cell C2 --suite-files $FRESH data/tasks_val.jsonl \
          --suite-names $FNAMES old_104 \
          --effort low --max-tokens 4096 --seeds 0 --n-samples 4
      ;;
    C3)
      start_server
      run --cell C3 --suite-files data/tasks_val.jsonl data/audit/fresh_fresh_lcb_v6.jsonl data/audit/fresh_fresh_bigcodebench.jsonl \
          --suite-names old_104 fresh_lcb_v6 fresh_bigcodebench \
          --effort low --max-tokens 640 --aime-max-tokens 640 --seeds 0 --n-samples 4
      ;;
    C4)
      start_server
      run --cell C4 --suite-files data/audit/fresh_fresh_lcb_v6.jsonl data/audit/fresh_fresh_aime26.jsonl data/audit/fresh_fresh_gpqa_diamond.jsonl \
          --suite-names fresh_lcb_v6 fresh_aime26 fresh_gpqa_diamond \
          --effort high --max-tokens 4096 --seeds 0 --n-samples 4
      ;;
    C5)
      start_server
      run --cell C5 --suite-files $FRESH data/tasks_val.jsonl \
          --suite-names $FNAMES old_104 \
          --effort low --max-tokens 4096 --seeds 0 --n-samples 4
      ;;
    C6)
      start_server
      run --cell C6 --suite-files data/tasks_val_hard_42.jsonl data/tasks_val_general_60.jsonl data/tasks_val_3d.jsonl \
          --suite-names old_hard42 old_general60 old_3d55 \
          --effort auto --max-tokens 4096 --seeds 0 --n-samples 4
      ;;
    *)
      echo "[batch $MODEL] unknown cell $CELL"; exit 1
      ;;
  esac
done

Q4_PORT=$PORT /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh stop >/dev/null 2>&1 || true
echo "[batch $MODEL] ALL CELLS DONE"
