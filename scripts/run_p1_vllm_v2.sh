#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/scratch/e/e1506804/inkling_moe/repo"
OUT="/mnt/scratch/e/e1506804/inkling_moe/out/part1"
mkdir -p "${OUT}"
cd "${REPO}"

source scripts/ensure_local_env_v2.sh
"${INKLING_PY}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

set +e
PYTHONPATH=src "${INKLING_PY}" scripts/part1_extract_routing.py \
  --corpora-dir data/raw/corpora \
  --out-dir "${OUT}"
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s "${OUT}/part1_aggregates.npz" ] && [ -s "${OUT}/part1_meta.json" ]; then
    echo "[run_p1_vllm_v2] Ignoring vLLM teardown SIGABRT (rc=134); outputs verified."
  else
    exit $rc
  fi
fi

touch "${OUT}/DONE_PART1_VLLM.ok"
echo "[run_p1_vllm_v2] ALL DONE!"
