#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/scratch/e/e1506804/inkling_moe/repo"
OUT="/mnt/scratch/e/e1506804/inkling_moe/out/part0"
mkdir -p "${OUT}"
cd "${REPO}"

source scripts/ensure_soc_env.sh
PY="/mnt/scratch/e/e1506804/inkling_moe/venv/bin/python"

# Fail-fast CUDA check
"${PY}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

# Step 0a: 3-prompt smoke + mathematical closure + chat template + steering sanity
set +e
PYTHONPATH=src "${PY}" scripts/part0_smoke_and_closure.py --out-dir "${OUT}"
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s "${OUT}/part0_smoke.json" ]; then
    echo "[run_p0_vllm] Ignoring vLLM teardown SIGABRT (rc=134); part0_smoke.json verified."
  else
    exit $rc
  fi
fi

# Step 0b: 20-prompt locked parity suite (vLLM NVFP4 half)
set +e
PYTHONPATH=src "${PY}" scripts/part0_parity_extract.py \
  --backend vllm \
  --prompts data/raw/corpora/parity_prompts_20.json \
  --out-npz "${OUT}/part0_parity_vllm.npz"
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s "${OUT}/part0_parity_vllm.npz" ] && [ -s "${OUT}/part0_parity_vllm.meta.json" ]; then
    echo "[run_p0_vllm] Ignoring vLLM teardown SIGABRT (rc=134); part0_parity_vllm.npz verified."
  else
    exit $rc
  fi
fi

touch "${OUT}/DONE_PART0_VLLM.ok"
echo "[run_p0_vllm] ALL DONE!"
