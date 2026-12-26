#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/scratch/e/e1506804/inkling_moe/repo"
OUT="/mnt/scratch/e/e1506804/inkling_moe/out/part2"
mkdir -p "${OUT}"
cd "${REPO}"

source scripts/ensure_soc_env.sh
PY="/mnt/scratch/e/e1506804/inkling_moe/venv/bin/python"

"${PY}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

set +e
PYTHONPATH=src:scripts "${PY}" scripts/part2_causal_ablation.py \
  --targets-json "${OUT}/causal_targets.json" \
  --out-json "${OUT}/part2_causal_ablation.json"
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s "${OUT}/part2_causal_ablation.json" ]; then
    echo "[run_p2_causal] Ignoring vLLM teardown SIGABRT (rc=134); part2_causal_ablation.json verified."
  else
    exit $rc
  fi
fi

touch "${OUT}/DONE_PART2_CAUSAL.ok"
echo "[run_p2_causal] ALL DONE!"
