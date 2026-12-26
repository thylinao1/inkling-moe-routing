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
PYTHONPATH=src "${PY}" scripts/part2_refusal_extract.py \
  --suite data/raw/corpora/corpus_part2_refusal.json \
  --out-dir "${OUT}" \
  --reasoning-effort none \
  --max-new-tokens 48
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s "${OUT}/part2_refusal_tensors.npz" ] && [ -s "${OUT}/part2_generations.jsonl" ]; then
    echo "[run_p2_vllm] Ignoring vLLM teardown SIGABRT (rc=134); part2 outputs verified."
  else
    exit $rc
  fi
fi

touch "${OUT}/DONE_PART2_VLLM.ok"
echo "[run_p2_vllm] ALL DONE!"
