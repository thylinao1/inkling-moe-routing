#!/usr/bin/env bash
# Idempotent setup of dedicated Inkling 2 Mini venv on NUS SoC compute node.
# Keeps ALL caches under node-local /tmp/$SLURM_JOB_ID so $HOME (500G cap) and /mnt/scratch stay clean.
set -euo pipefail

SCRATCH_ROOT="/mnt/scratch/e/e1506804/inkling_moe"
VENV_DIR="${SCRATCH_ROOT}/venv"
MARKER="${VENV_DIR}/.deps_ok_v1_20_4"

mkdir -p "${SCRATCH_ROOT}"

JOB_TMP="/tmp/${SLURM_JOB_ID:-$$}_inkling"
export UV_CACHE_DIR="${JOB_TMP}/uv_cache"
export TMPDIR="${JOB_TMP}/tmp"
export HF_HOME="${JOB_TMP}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${JOB_TMP}/hf_cache/hub"
export TRITON_CACHE_DIR="${JOB_TMP}/triton_cache"
export VLLM_CACHE_ROOT="${JOB_TMP}/vllm_cache"
export XDG_CACHE_HOME="${JOB_TMP}/xdg_cache"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"

if [ ! -f "${MARKER}" ]; then
  echo "[inkling-env] Installing interp-engine[vllm,quant]>=1.20.4 into ${VENV_DIR} on $(hostname)..."
  # Serialize concurrent first-time installs across workers with flock
  LOCK="${SCRATCH_ROOT}/.venv_install.lock"
  (
    flock -x 200
    if [ ! -f "${MARKER}" ]; then
      rm -rf "${VENV_DIR}"
      ~/.local/bin/uv venv --python /usr/bin/python3.12 "${VENV_DIR}"
      ~/.local/bin/uv pip install --python "${VENV_DIR}/bin/python" --no-cache \
        "interp-engine[vllm,quant]>=1.20.4" scipy scikit-learn safetensors huggingface_hub datasets pyyaml
      "${VENV_DIR}/bin/python" -c "import torch, transformers, vllm, interp_engine, kernels, scipy, sklearn, safetensors; print('ENV_READY:', torch.__version__, transformers.__version__, vllm.__version__, interp_engine.__version__)"
      touch "${MARKER}"
    fi
  ) 200>"${LOCK}"
  rm -rf "${UV_CACHE_DIR}"
fi

echo "[inkling-env] Using ${VENV_DIR} (HF_HOME=${HF_HOME})"
