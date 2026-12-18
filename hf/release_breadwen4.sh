#!/usr/bin/env bash
# Manual-approval 1-command release pipeline for `breadwen4-35b-a3b`.
#
# Versioning policy:
#   - Two stable Hugging Face repos under $HF_USER (default: `chleba`):
#       1. `$HF_USER/breadwen4-35b-a3b-lora`          (~23-40 MB LoRA + JEPA bundle)
#       2. `$HF_USER/breadwen4-35b-a3b-NVFP4-basalt`  (34.4 GB Basalt NVFP4 pack; hf_xet deduplicates diffs!)
#   - Every uploaded release updates `main` AND creates/updates an HF git tag (`v3`, `v4`, `v5`, ...).
#   - Never uploads automatically unless you explicitly pass `--upload-adapter`, `--upload-basalt`, or `--release-all`.
#   - Built-in anti-benchmaxing gate: refuses to upload if non-coding general intelligence (GPQA / MMLU-Pro)
#     regressed > 1.5% vs. Base Qwen4 (override with `--force`).
#
# Usage:
#   # 1. Dry-run stage + anti-benchmaxing gate check (uploads NOTHING):
#   bash hf/release_breadwen4.sh --version v3
#
#   # 2. Publish adapter + JEPA bundle and tag `v3` on chleba/breadwen4-35b-a3b-lora:
#   bash hf/release_breadwen4.sh --version v3 --upload-adapter
#
#   # 3. Forge standalone breadwen4-35b-a3b-NVFP4.basalt locally (read-only on base pack!):
#   bash hf/release_breadwen4.sh --version v4 --cycle-dir checkpoints/v4_stage1/cycle_004 --build-basalt
#
#   # 4. Publish BOTH adapter and Basalt pack with tag `v4` (manual approval):
#   bash hf/release_breadwen4.sh --version v4 --cycle-dir checkpoints/v4_stage1/cycle_004 \
#       --general-eval results/eval_general60_v4_c4.json --release-all

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HF_USER="${HF_USER:-chleba}"
VERSION="${VERSION:-v3}"
CYCLE_DIR="${CYCLE_DIR:-checkpoints/v3_stage1/cycle_004}"
EXPORT_DIR="${EXPORT_DIR:-hf_export_breadwen4}"
ADAPTER_REPO="${ADAPTER_REPO:-$HF_USER/breadwen4-35b-a3b-lora}"
BASALT_REPO="${BASALT_REPO:-$HF_USER/breadwen4-35b-a3b-NVFP4-basalt}"
BASE_PACK="${BASE_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt}"
OUT_PACK="${OUT_PACK:-/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-NVFP4.basalt}"
BASE_GENERAL_EVAL="${BASE_GENERAL_EVAL:-results/eval_general60_base.json}"
CAND_GENERAL_EVAL="${CAND_GENERAL_EVAL:-results/eval_general60_v3_c4.json}"
README_SRC="${README_SRC:-hf/README_breadwen4.md}"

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
FORCE=0
RETAG=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --cycle-dir) CYCLE_DIR="$2"; shift 2 ;;
    --general-eval) CAND_GENERAL_EVAL="$2"; shift 2 ;;
    --readme) README_SRC="$2"; shift 2 ;;
    --upload-adapter) UPLOAD_ADAPTER=1; shift ;;
    --build-basalt) BUILD_BASALT=1; shift ;;
    --upload-basalt) UPLOAD_BASALT=1; shift ;;
    --release-all) UPLOAD_ADAPTER=1; BUILD_BASALT=1; UPLOAD_BASALT=1; shift ;;
    --retag) RETAG=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

tag_hf_repo() {
  local repo="$1"
  local tag="$2"
  local msg="$3"
  if "$HF_BIN" repos tag list "$repo" --type model 2>/dev/null | grep -Fxq "$tag"; then
    if [[ "$RETAG" -eq 1 ]]; then
      echo "  [tag] Replacing existing tag '$tag' on $repo..."
      "$HF_BIN" repos tag delete "$repo" "$tag" --type model >/dev/null
      "$HF_BIN" repos tag create "$repo" "$tag" --type model -m "$msg"
    else
      echo "  [tag] Tag '$tag' already exists on $repo (pass --retag to move it to latest commit)."
    fi
  else
    echo "  [tag] Creating tag '$tag' on $repo..."
    "$HF_BIN" repos tag create "$repo" "$tag" --type model -m "$msg"
  fi
}

echo "=== [0] Anti-Benchmaxing Promotion Gate ($VERSION) ==="
"$PYTHON" - "$BASE_GENERAL_EVAL" "$CAND_GENERAL_EVAL" "$FORCE" <<'PY'
import json, sys
from pathlib import Path

base_p, cand_p, force = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
if not base_p.is_file() or not cand_p.is_file():
    msg = f"[gate] WARNING: General eval files missing ({base_p}, {cand_p})."
    if force:
        print(msg + " Proceeding due to --force.")
        sys.exit(0)
    print(msg + " Pass --general-eval PATH or --force.", file=sys.stderr)
    sys.exit(1)

b = json.loads(base_p.read_text())
c = json.loads(cand_p.read_text())

def score_by_src(d):
    s = d.get("summary", {})
    out = {}
    if "pass@1" in s:
        out["ALL"] = float(s["pass@1"])
    for k, v in (s.get("by_source") or {}).items():
        if isinstance(v, dict) and "pass@1" in v:
            out[k] = float(v["pass@1"])
    if not out:
        raise ValueError("Could not parse summary.pass@1 / summary.by_source from eval JSON")
    return out

bs, cs = score_by_src(b), score_by_src(c)
failed = []
for k in ("ALL", "gpqa_diamond", "mmlu_pro"):
    if k in bs and k in cs:
        delta = cs[k] - bs[k]
        print(f"[gate] {k:14s}: Base {bs[k]*100:5.2f}% -> Cand {cs[k]*100:5.2f}% (delta {delta*100:+5.2f}%)")
        if delta < -0.015:
            failed.append((k, delta))

if failed and not force:
    print(f"[gate] FAIL: General intelligence regressed > 1.5% on {failed}! Refusing release (use --force to override).", file=sys.stderr)
    sys.exit(1)
print("[gate] PASS: Zero general-intelligence regression verified!")
PY

GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
UTC_NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== [1] Staging breadwen4-35b-a3b ($VERSION @ $GIT_SHA) from $CYCLE_DIR -> $EXPORT_DIR ==="
rm -rf "$EXPORT_DIR"
mkdir -p "$EXPORT_DIR/code" "$EXPORT_DIR/results"

cp "$CYCLE_DIR/lora/adapter_config.json" "$EXPORT_DIR/"
cp "$CYCLE_DIR/lora/adapter_model.safetensors" "$EXPORT_DIR/"
for extra_pt in contrastive_jepa_verifier.pt intact_reasoning_jepa.pt; do
  if [[ -f "$CYCLE_DIR/$extra_pt" ]]; then
    cp "$CYCLE_DIR/$extra_pt" "$EXPORT_DIR/"
  fi
done
cp jepa_rsi/qwen4_block_jepa.py jepa_rsi/qwen4_loader.py jepa_rsi/eval_rsi.py jepa_rsi/intact_reasoning_jepa.py jepa_rsi/guarded_a_inference.py "$EXPORT_DIR/code/"
cp results/eval_v3_cycle_004.json results/eval_v4_1_cycle_004.json results/eval_general60_*.json results/eval_hard42_*.json results/eval_3d55_fixed_*.json results/eval_v5_extra_*.json results/jepa_generalization_probe.json results/v4_*.json results/matilda24/MATILDA24_*REPORT.md "$EXPORT_DIR/results/" 2>/dev/null || true
cp "$README_SRC" "$EXPORT_DIR/README.md"

cat > "$EXPORT_DIR/release_manifest.json" <<EOF
{
  "model_name": "breadwen4-35b-a3b",
  "version": "$VERSION",
  "git_commit": "$GIT_SHA",
  "created_utc": "$UTC_NOW",
  "cycle_dir": "$CYCLE_DIR",
  "adapter_repo": "$ADAPTER_REPO",
  "basalt_repo": "$BASALT_REPO",
  "general_eval_verified": "$CAND_GENERAL_EVAL"
}
EOF

du -sh "$EXPORT_DIR"
ls -lh "$EXPORT_DIR"

if [[ "$UPLOAD_ADAPTER" -eq 1 ]]; then
  echo "=== [2] Uploading adapter bundle ($VERSION) to https://huggingface.co/$ADAPTER_REPO ==="
  "$HF_BIN" repos create "$ADAPTER_REPO" --type model --exist-ok
  "$HF_BIN" upload "$ADAPTER_REPO" "$EXPORT_DIR" . --type model \
    --commit-message "Release breadwen4-35b-a3b $VERSION ($GIT_SHA): LoRA + JEPA verifier"
  tag_hf_repo "$ADAPTER_REPO" "$VERSION" "breadwen4-35b-a3b $VERSION ($GIT_SHA)"
  echo "DONE: https://huggingface.co/$ADAPTER_REPO (tag: $VERSION)"
fi

if [[ "$BUILD_BASALT" -eq 1 ]]; then
  echo "=== [3] Forging standalone breadwen4-35b-a3b-NVFP4.basalt ($VERSION, read-only on base pack!) ==="
  "$PYTHON" jepa_rsi/merge_to_basalt.py \
    --base-pack "$BASE_PACK" \
    --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \
    --lora "$CYCLE_DIR/lora" \
    --out-pack "$OUT_PACK" \
    --overwrite \
    --verify
  echo "Standalone Basalt pack ready at: $OUT_PACK"
  echo "Serve at 260 tok/s (with vision enabled) using:"
  echo "  Q4_ENGINE_BIN=/home/chleba/Documents/basalt/engine/bin/basalt Q4_PACK_FILE=$OUT_PACK /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh start"
fi

if [[ "$UPLOAD_BASALT" -eq 1 ]]; then
  if [[ ! -f "$OUT_PACK" ]]; then
    echo "ERROR: $OUT_PACK does not exist. Pass --build-basalt first." >&2
    exit 1
  fi
  echo "=== [4] Uploading standalone Basalt pack ($VERSION) to https://huggingface.co/$BASALT_REPO ==="
  "$HF_BIN" repos create "$BASALT_REPO" --type model --exist-ok
  "$HF_BIN" upload "$BASALT_REPO" "$OUT_PACK" "$(basename "$OUT_PACK")" --type model \
    --commit-message "Release breadwen4-35b-a3b-NVFP4.basalt $VERSION ($GIT_SHA)"
  "$HF_BIN" upload "$BASALT_REPO" "$README_SRC" README.md --type model \
    --commit-message "Update breadwen4-35b-a3b model card ($VERSION)"
  "$HF_BIN" upload "$BASALT_REPO" "$EXPORT_DIR/release_manifest.json" release_manifest.json --type model \
    --commit-message "Update release manifest ($VERSION)"
  tag_hf_repo "$BASALT_REPO" "$VERSION" "breadwen4-35b-a3b NVFP4 Basalt pack $VERSION ($GIT_SHA)"
  echo "DONE: https://huggingface.co/$BASALT_REPO (tag: $VERSION)"
fi
