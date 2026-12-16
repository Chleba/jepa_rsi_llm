#!/usr/bin/env bash
# Portable environment bootstrap for jepa_rsi on ANY Linux NVIDIA GPU machine (RTX 5090/4090/A100/H100).
#
# Usage:
#   bash scripts/setup_env.sh
#   bash scripts/setup_env.sh --model-dir /path/to/Qwen4-35B-A3B-GPTQ-Int4 --with-causal-conv1d
#
# Environment overrides:
#   VENV_DIR         Target virtualenv path (default: ./.venv)
#   PYTHON_BIN       System python binary to create venv with (default: python3)
#   TORCH_INDEX_URL  PyTorch wheel index (default: https://download.pytorch.org/whl/cu128)
#   CUDA_ARCH        CUDA compute arch for causal-conv1d build (default: auto-detected from GPU)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
MODEL_SRC=""
WITH_CAUSAL_CONV1D=0
SKIP_PREFLIGHT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_SRC="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --with-causal-conv1d) WITH_CAUSAL_CONV1D=1; shift ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

echo "=== [1/4] Creating/using virtualenv: $VENV_DIR ==="
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python "$PYTHON_BIN"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
fi
PY="$VENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip setuptools wheel

echo "=== [2/4] Installing PyTorch + Transformers + PEFT + FLA + SymPy ==="
"$PY" -m pip install --index-url "$TORCH_INDEX_URL" torch torchvision
"$PY" -m pip install \
  "transformers>=5.6.2" \
  peft trl safetensors datasets accelerate \
  sympy tiktoken einops packaging ninja huggingface_hub \
  flash-linear-attention

if [[ "$WITH_CAUSAL_CONV1D" -eq 1 ]]; then
  echo "=== [2b/4] Building causal-conv1d natively for local GPU arch ==="
  GPU_CC="$("$PY" -c 'import torch; c=torch.cuda.get_device_capability(0); print(f"{c[0]}{c[1]}")')"
  ARCH="${CUDA_ARCH:-$GPU_CC}"
  TMP_CC="$(mktemp -d)"
  trap 'rm -rf "$TMP_CC"' EXIT
  git clone --depth 1 --branch v1.7.0 https://github.com/Dao-AILab/causal-conv1d.git "$TMP_CC/causal-conv1d"
  # Patch setup.py to build only local GPU arch and tolerate minor CUDA toolkit mismatch
  "$PY" - "$TMP_CC/causal-conv1d/setup.py" "$ARCH" <<'PY'
import re, sys
p, arch = sys.argv[1], sys.argv[2]
src = open(p).read()
src = src.replace(
    "import torch\nfrom torch.utils.cpp_extension import (",
    "import torch\nimport torch.utils.cpp_extension as _ce\n_ce._check_cuda_version = lambda *a, **kw: None\nfrom torch.utils.cpp_extension import (",
)
src = re.sub(
    r'        cc_flag\.append\("-gencode"\).*?cc_flag\.append\("arch=compute_121,code=sm_121"\)',
    f'        cc_flag.append("-gencode")\n        cc_flag.append("arch=compute_{arch},code=sm_{arch}")',
    src,
    flags=re.DOTALL,
)
open(p, "w").write(src)
PY
  CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS="$(nproc)" \
    "$PY" -m pip install --no-build-isolation --no-deps "$TMP_CC/causal-conv1d"
fi

echo "=== [3/4] Checking base model path ==="
mkdir -p "$REPO_ROOT/models"
if [[ -n "$MODEL_SRC" ]]; then
  MODEL_SRC_ABS="$(realpath "$MODEL_SRC")"
  ln -sfn "$MODEL_SRC_ABS" "$REPO_ROOT/models/Qwen4-35B-A3B-GPTQ-Int4"
  echo "Linked models/Qwen4-35B-A3B-GPTQ-Int4 -> $MODEL_SRC_ABS"
elif [[ ! -e "$REPO_ROOT/models/Qwen4-35B-A3B-GPTQ-Int4" ]]; then
  echo "NOTE: models/Qwen4-35B-A3B-GPTQ-Int4 is not present yet."
  echo "      Link or place your local Qwen4-35B-A3B-GPTQ-Int4 checkpoint there before training:"
  echo "      ln -s /path/to/Qwen4-35B-A3B-GPTQ-Int4 $REPO_ROOT/models/Qwen4-35B-A3B-GPTQ-Int4"
  SKIP_PREFLIGHT=1
fi

if [[ "$SKIP_PREFLIGHT" -eq 0 ]]; then
  echo "=== [4/4] Running hardware & VRAM preflight gate ==="
  "$PY" jepa_rsi/preflight.py
fi

echo ""
echo "Setup complete! Next run:"
echo "  PYTHON=$PY bash scripts/run_v3_pipeline.sh"
