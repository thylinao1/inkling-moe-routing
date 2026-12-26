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

PYTHONPATH=src "${PY}" scripts/part0_parity_extract.py \
  --backend eager \
  --prompts data/raw/corpora/parity_prompts_20.json \
  --out-npz "${OUT}/part0_parity_eager_bf16.npz"

test -s "${OUT}/part0_parity_eager_bf16.npz"
test -s "${OUT}/part0_parity_eager_bf16.meta.json"
touch "${OUT}/DONE_PART0_EAGER_BF16.ok"
echo "[run_p0_eager] ALL DONE!"
