#!/usr/bin/env bash
set -euo pipefail

# Reproducible Terminal-Bench 2.1 (TB21-Eval-24) evaluation script using Harbor + terminus-2.
# Works with any OpenAI-compatible server serving pure weights (vLLM, SGLang, or BreadGin).
#
# Usage:
#   1. Start your OpenAI-compatible model server, e.g. with standard vLLM:
#        vllm serve chleba/breadchonk-nano-95b --served-model-name breadchonk-nano-95b --port 8000
#      (or Base: vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview --served-model-name nemochonk-base-95b --port 8000)
#   2. Install Harbor CLI:
#        uv tool install harbor
#   3. Run evaluation (preserves Mistral v15 [THINK] across tool turns by default):
#        MODEL_NAME=breadchonk-nano-95b JOB_NAME=breadchonk_v4_0 bash scripts/eval_terminal_bench_2_1.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-breadchonk-nano-95b}"
JOB_NAME="${JOB_NAME:-tb21_eval_24_${MODEL_NAME}}"
CONCURRENCY="${CONCURRENCY:-8}"
INTERLEAVED_THINKING="${INTERLEAVED_THINKING:-true}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/terminal_bench_2_1_runs}"
CACHE_DIR="${HOME}/.cache/harbor/tb21_local"
EVAL_DIR="${HOME}/.cache/harbor/tb21_eval_24"
SPLIT_JSON="${REPO_ROOT}/results/terminal_bench_2_1/split_plan.json"

if [ ! -d "${CACHE_DIR}" ]; then
  echo "[tb21] Downloading terminal-bench/terminal-bench-2-1 task definitions..."
  TMP_DL="$(mktemp -d)"
  (cd "${TMP_DL}" && harbor datasets download terminal-bench/terminal-bench-2-1)
  mkdir -p "$(dirname "${CACHE_DIR}")"
  mv "${TMP_DL}/terminal-bench-2-1" "${CACHE_DIR}"
  rm -rf "${TMP_DL}"
fi

rm -rf "${EVAL_DIR}"
mkdir -p "${EVAL_DIR}" "${OUT_DIR}"
python3 - "${SPLIT_JSON}" "${CACHE_DIR}" "${EVAL_DIR}" <<'PY'
import json, os, sys
plan = json.load(open(sys.argv[1]))
src, dst = sys.argv[2], sys.argv[3]
for name in plan["eval_24_names"]:
    os.symlink(os.path.join(src, name), os.path.join(dst, name))
print(f"[tb21] Prepared {len(plan['eval_24_names'])} stratified tasks in {dst}")
PY

OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}" harbor run \
  -p "${EVAL_DIR}" \
  -e docker \
  -a terminus-2 \
  -m "openai/${MODEL_NAME}" \
  --effort max \
  --ak "api_base=${API_BASE}" \
  --ak temperature=1.0 \
  --ak "interleaved_thinking=${INTERLEAVED_THINKING}" \
  --ak 'model_info={"max_input_tokens":131072,"max_output_tokens":32768,"input_cost_per_token":0.0,"output_cost_per_token":0.0}' \
  -n "${CONCURRENCY}" \
  -r 2 \
  --job-name "${JOB_NAME}" \
  -o "${OUT_DIR}" \
  --yes
