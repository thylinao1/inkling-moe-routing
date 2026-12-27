#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/inkling_repo /content/inkling_out_p0_eager
tar -xzf /content/inkling_repo.tar.gz -C /content/inkling_repo
cd /content/inkling_repo
source scripts/ensure_colab_env.sh
PYTHONPATH=src "${INKLING_PY}" scripts/part0_parity_extract.py \
  --backend eager \
  --prompts data/raw/corpora/parity_prompts_20.json \
  --out-npz /content/inkling_out_p0_eager/part0_parity_eager_bf16.npz
echo "ok" > /content/inkling_out_p0_eager/DONE_PART0_EAGER_BF16.ok
tar -czf /content/inkling_out_p0_eager.tar.gz -C /content/inkling_out_p0_eager .
ls -lh /content/inkling_out_p0_eager.tar.gz
echo "[run_p0_eager_colab] ALL DONE!"
