#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/inkling_repo /content/inkling_out_p2
tar -xzf /content/inkling_repo.tar.gz -C /content/inkling_repo
cd /content/inkling_repo
source scripts/ensure_colab_env.sh
set +e
PYTHONPATH=src "${INKLING_PY}" scripts/part2_refusal_extract.py \
  --suite data/raw/corpora/corpus_part2_refusal.json \
  --out-dir /content/inkling_out_p2 \
  --reasoning-effort none \
  --max-new-tokens 256 \
  --max-model-len 512
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s /content/inkling_out_p2/part2_refusal_tensors.npz ] && [ -s /content/inkling_out_p2/part2_generations.jsonl ]; then
    echo "[run_p2_colab] Ignoring vLLM teardown SIGABRT (rc=134); outputs verified."
  else
    exit $rc
  fi
fi
echo "ok" > /content/inkling_out_p2/DONE_PART2_VLLM.ok
tar -czf /content/inkling_out_p2.tar.gz -C /content/inkling_out_p2 .
ls -lh /content/inkling_out_p2.tar.gz
echo "[run_p2_colab] ALL DONE!"
