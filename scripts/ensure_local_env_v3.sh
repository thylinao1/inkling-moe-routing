#!/usr/bin/env bash
# Node-local NVMe venv setup v3 (~25s hardlink install, 0 bytes on $HOME or /mnt/scratch).
# CRITICAL FIX vs v2:
#   - HF_HUB_DISABLE_XET=1 (avoids hf-xet==1.8.2 stall on NUS SoC xgpi* compute nodes; uses 150 MB/s HTTPS!)
#   - Adds /usr/local/cuda/bin to PATH so nvcc / FlashInfer JIT works cleanly when needed.
set -euo pipefail

export PATH="/usr/local/cuda/bin:${PATH}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/${SLURM_JOB_ID:-$$}_inkling"
export VENV_DIR="${JOB_TMP}/venv"
export UV_CACHE_DIR="${JOB_TMP}/uv_cache"
export TMPDIR="${JOB_TMP}/tmp"
export HF_HOME="${JOB_TMP}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${JOB_TMP}/hf_cache/hub"
export TRITON_CACHE_DIR="${JOB_TMP}/triton_cache"
export VLLM_CACHE_ROOT="${JOB_TMP}/vllm_cache"
export XDG_CACHE_HOME="${JOB_TMP}/xdg_cache"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"

MARKER="${VENV_DIR}/.deps_ok_v1_20_4"
if [ ! -f "${MARKER}" ]; then
  echo "[inkling-local-env-v3] Building node-local NVMe venv at ${VENV_DIR} on $(hostname)..."
  rm -rf "${VENV_DIR}"
  ~/.local/bin/uv venv --python /usr/bin/python3.12 "${VENV_DIR}"
  ~/.local/bin/uv pip install --python "${VENV_DIR}/bin/python" \
    "interp-engine[vllm,quant]>=1.20.4" scipy scikit-learn safetensors huggingface_hub datasets pyyaml
  rm -rf "${UV_CACHE_DIR}"
  "${VENV_DIR}/bin/python" -c "import torch, transformers, vllm, interp_engine, kernels; print('LOCAL_ENV_V3_READY:', torch.__version__, transformers.__version__, vllm.__version__, interp_engine.__version__)"
  touch "${MARKER}"
fi

export INKLING_PY="${VENV_DIR}/bin/python"
echo "[inkling-local-env-v3] Ready: ${INKLING_PY} (HF_HOME=${HF_HOME}, HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET})"
