#!/usr/bin/env bash
# Stage & upload `breadwen4-35b-a3b` (LoRA + JEPA adapter bundle, and optionally standalone merged Basalt pack)
# to Hugging Face Hub under user `chleba` (or $HF_USER).
#
# Usage:
#   # 1. Stage ~23 MB adapter + JEPA bundle locally (dry run, uploads nothing):
#   bash hf/release_breadwen4.sh
#
#   # 2. Upload ~23 MB adapter + JEPA bundle to chleba/breadwen4-35b-a3b-lora:
#   bash hf/release_breadwen4.sh --upload-adapter
#
#   # 3. Build NEW standalone breadwen4-35b-a3b-NVFP4.basalt (never touches base pack!) and optionally upload:
#   bash hf/release_breadwen4.sh --build-basalt
#   bash hf/release_breadwen4.sh --build-basalt --upload-basalt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HF_USER="${HF_USER:-chleba}"
CYCLE_DIR="${CYCLE_DIR:-checkpoints/v3_stage1/cycle_004}"
EXPORT_DIR="${EXPORT_DIR:-hf_export_breadwen4}"
ADAPTER_REPO="${ADAPTER_REPO:-$HF_USER/breadwen4-35b-a3b-lora}"
BASALT_REPO="${BASALT_REPO:-$HF_USER/breadwen4-35b-a3b-NVFP4-basalt}"
BASE_PACK="${BASE_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt}"
OUT_PACK="${OUT_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-NVFP4.basalt}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
  elif [[ -x "/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python" ]]; then
    PYTHON="/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python"
  else
    PYTHON="$(command -v python3)"
  fi
fi

if [[ -z "${HF_BIN:-}" ]]; then
  if [[ -x "$(dirname "$PYTHON")/hf" ]]; then
    HF_BIN="$(dirname "$PYTHON")/hf"
  else
    HF_BIN="$(command -v hf)"
  fi
fi

UPLOAD_ADAPTER=0
BUILD_BASALT=0
UPLOAD_BASALT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --upload-adapter) UPLOAD_ADAPTER=1; shift ;;
    --build-basalt) BUILD_BASALT=1; shift ;;
    --upload-basalt) UPLOAD_BASALT=1; shift ;;
    --cycle-dir) CYCLE_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

echo "=== [1] Staging breadwen4-35b-a3b adapter bundle from $CYCLE_DIR -> $EXPORT_DIR ==="
rm -rf "$EXPORT_DIR"
mkdir -p "$EXPORT_DIR/code" "$EXPORT_DIR/results"

cp "$CYCLE_DIR/lora/adapter_config.json" "$EXPORT_DIR/"
cp "$CYCLE_DIR/lora/adapter_model.safetensors" "$EXPORT_DIR/"
cp "$CYCLE_DIR/contrastive_jepa_verifier.pt" "$EXPORT_DIR/"
cp jepa_rsi/qwen4_block_jepa.py jepa_rsi/qwen4_loader.py jepa_rsi/eval_rsi.py jepa_rsi/intact_reasoning_jepa.py "$EXPORT_DIR/code/"
cp results/eval_v3_cycle_004.json results/eval_general60_*.json results/eval_hard42_*.json results/jepa_generalization_probe.json results/v4_gate4a_midlayer.json "$EXPORT_DIR/results/" 2>/dev/null || true
cp hf/README_breadwen4.md "$EXPORT_DIR/README.md"

du -sh "$EXPORT_DIR"
ls -lh "$EXPORT_DIR"

if [[ "$UPLOAD_ADAPTER" -eq 1 ]]; then
  echo "=== [2] Uploading adapter bundle to https://huggingface.co/$ADAPTER_REPO ==="
  "$HF_BIN" repos create "$ADAPTER_REPO" --type model --exist-ok
  "$HF_BIN" upload "$ADAPTER_REPO" "$EXPORT_DIR" . --type model --commit-message "Upload breadwen4-35b-a3b v3 LoRA + calibrated JEPA reranker"
  echo "DONE: https://huggingface.co/$ADAPTER_REPO"
fi

if [[ "$BUILD_BASALT" -eq 1 ]]; then
  echo "=== [3] Forging standalone breadwen4-35b-a3b-NVFP4.basalt (read-only on base pack!) ==="
  "$PYTHON" jepa_rsi/merge_to_basalt.py \
    --base-pack "$BASE_PACK" \
    --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
    --lora "$CYCLE_DIR/lora" \
    --out-pack "$OUT_PACK" \
    --verify
  echo "Standalone Basalt pack ready at: $OUT_PACK"
  echo "Serve at 260 tok/s with:"
  echo "  Q4_ENGINE_BIN=/home/chleba/Documents/basalt/engine/bin/basalt Q4_PACK_FILE=$OUT_PACK Q4_VISION=off /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh start"
fi

if [[ "$UPLOAD_BASALT" -eq 1 ]]; then
  if [[ ! -f "$OUT_PACK" ]]; then
    echo "ERROR: $OUT_PACK does not exist. Pass --build-basalt first." >&2
    exit 1
  fi
  echo "=== [4] Uploading standalone Basalt pack to https://huggingface.co/$BASALT_REPO ==="
  "$HF_BIN" repos create "$BASALT_REPO" --type model --exist-ok
  "$HF_BIN" upload "$BASALT_REPO" "$OUT_PACK" "$(basename "$OUT_PACK")" --type model --commit-message "Upload breadwen4-35b-a3b-NVFP4.basalt (v3)"
  "$HF_BIN" upload "$BASALT_REPO" hf/README_breadwen4.md README.md --type model --commit-message "Add breadwen4-35b-a3b model card"
  echo "DONE: https://huggingface.co/$BASALT_REPO"
fi
