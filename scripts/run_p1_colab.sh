#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/inkling_repo /content/inkling_out_p1
tar -xzf /content/inkling_repo.tar.gz -C /content/inkling_repo
cd /content/inkling_repo
source scripts/ensure_colab_env.sh
set +e
PYTHONPATH=src "${INKLING_PY}" scripts/part1_extract_routing.py \
  --corpora-dir data/raw/corpora \
  --out-dir /content/inkling_out_p1 \
  --max-model-len 512
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s /content/inkling_out_p1/part1_aggregates.npz ] && [ -s /content/inkling_out_p1/part1_meta.json ]; then
    echo "[run_p1_colab] Ignoring vLLM teardown SIGABRT (rc=134); outputs verified."
  else
    exit $rc
  fi
fi
touch /content/inkling_out_p1/DONE_PART1_VLLM.ok
echo "[run_p1_colab] ALL DONE!"
