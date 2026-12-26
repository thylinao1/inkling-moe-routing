#!/usr/bin/env bash
# Isolated Colab venv bootstrapper for Inkling 2 Mini (NEVER mutates system Python on shared warm VMs!).
set -euo pipefail

export INKLING_ROOT="/tmp/inkling_colab"
export INKLING_VENV="${INKLING_ROOT}/venv"
export HF_HOME="${INKLING_ROOT}/hf_cache"
export UV_CACHE_DIR="${INKLING_ROOT}/uv_cache"
export HF_HUB_DISABLE_XET=1
export PATH="/usr/local/cuda/bin:${HOME}/.local/bin:${PATH}"
mkdir -p "${HF_HOME}" "${UV_CACHE_DIR}"

if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi

if [ ! -x "${INKLING_VENV}/bin/python" ] || ! "${INKLING_VENV}/bin/python" -c "import interp_engine, vllm, scipy, sklearn, safetensors" >/dev/null 2>&1; then
  t0=$(date +%s)
  uv venv --clear "${INKLING_VENV}" --python 3.12 || uv venv --clear "${INKLING_VENV}"
  uv pip install --python "${INKLING_VENV}/bin/python" \
    "interp-engine[vllm,quant]>=1.20.4" scipy scikit-learn safetensors huggingface_hub
  echo "[ensure_colab_env] Ready in $(( $(date +%s) - t0 ))s"
else
  echo "[ensure_colab_env] Reusing warm /tmp/inkling_colab/venv"
fi

export INKLING_PY="${INKLING_VENV}/bin/python"
