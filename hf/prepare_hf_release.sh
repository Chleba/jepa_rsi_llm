#!/usr/bin/env bash
# Stage (and optionally upload) the clean 23.2 MB Hugging Face release bundle for
# Qwen4-35B-A3B Latent JEPA Contrastive Tangent Reranker + Verifiable SFT/GRPO LoRA.
#
# Usage:
#   bash hf/prepare_hf_release.sh                 # stage only -> hf_export/
#   bash hf/prepare_hf_release.sh --upload USER/REPO

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CYCLE_DIR="${CYCLE_DIR:-checkpoints/v2_stage1/cycle_004}"
EXPORT_DIR="${EXPORT_DIR:-hf_export}"
HF_DIR="hf"
if [[ -z "${HF_BIN:-}" ]]; then
    if [[ -x "$REPO_ROOT/.venv/bin/hf" ]]; then
        HF_BIN="$REPO_ROOT/.venv/bin/hf"
    elif command -v hf >/dev/null 2>&1; then
        HF_BIN="$(command -v hf)"
    else
        HF_BIN="/home/chleba/Documents/inkling-ngram/.venv-torch/bin/hf"
    fi
fi

UPLOAD_REPO=""
if [[ "${1:-}" == "--upload" ]]; then
    UPLOAD_REPO="${2:-}"
    if [[ -z "$UPLOAD_REPO" ]]; then
        echo "Usage: $0 --upload <hf-user/repo-name>" >&2
        exit 1
    fi
fi

rm -rf "$EXPORT_DIR"
mkdir -p "$EXPORT_DIR/results" "$EXPORT_DIR/code"

# 1. Copy winning LoRA adapter (14 MB)
cp "$CYCLE_DIR/lora/adapter_config.json" "$EXPORT_DIR/"
cp "$CYCLE_DIR/lora/adapter_model.safetensors" "$EXPORT_DIR/"

# 2. Copy winning Contrastive Tangent JEPA + Detached Verifier (9.2 MB)
cp "$CYCLE_DIR/contrastive_jepa_verifier.pt" "$EXPORT_DIR/"

# 3. Copy minimal inference/reranking reference modules
cp jepa_rsi/qwen4_block_jepa.py jepa_rsi/qwen4_loader.py jepa_rsi/eval_rsi.py "$EXPORT_DIR/code/"

# 4. Copy archived eval & metrics JSONs for full transparency
cp "results"/*.json "results"/*.jsonl "$EXPORT_DIR/results/" 2>/dev/null || true
if [[ -f "results/eval_full104_summary.txt" ]]; then
    cp "results/eval_full104_summary.txt" "$EXPORT_DIR/results/"
fi

# 5. Build README.md (HF Model Card), auto-injecting 104-task summary if completed
cp "$HF_DIR/README.md" "$EXPORT_DIR/README.md"
if [[ -f "results/eval_full104_summary.txt" ]]; then
    python3 - "$EXPORT_DIR/README.md" "results/eval_full104_summary.txt" <<'PY'
import re, sys
card_p, sum_p = sys.argv[1], sys.argv[2]
card = open(card_p, "r", encoding="utf-8").read()
summary = open(sum_p, "r", encoding="utf-8").read().strip()
replacement = f"<!-- FULL_104_RESULTS_START -->\n```text\n{summary}\n```\n<!-- FULL_104_RESULTS_END -->"
updated = re.sub(
    r"<!-- FULL_104_RESULTS_START -->.*?<!-- FULL_104_RESULTS_END -->",
    replacement,
    card,
    flags=re.DOTALL,
)
open(card_p, "w", encoding="utf-8").write(updated)
print("[hf-release] Auto-injected full 104-task results into HF README.md")
PY
fi

echo "=== Staged Hugging Face release bundle in $EXPORT_DIR ==="
du -sh "$EXPORT_DIR"
ls -lh "$EXPORT_DIR" "$EXPORT_DIR/results"

if [[ -n "$UPLOAD_REPO" ]]; then
    echo ""
    echo "[hf-release] Creating/uploading to Hugging Face Hub repo: $UPLOAD_REPO"
    "$HF_BIN" repo create "$UPLOAD_REPO" --repo-type model --exist-ok
    "$HF_BIN" upload "$UPLOAD_REPO" "$EXPORT_DIR" . --repo-type model --commit-message "Upload Qwen4-35B-A3B JEPA-RSI v2 LoRA + Contrastive Tangent Reranker"
    echo "[hf-release] Upload complete: https://huggingface.co/$UPLOAD_REPO"
fi
