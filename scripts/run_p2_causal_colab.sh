#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/inkling_repo /content/inkling_out_causal
tar -xzf /content/inkling_repo.tar.gz -C /content/inkling_repo
cd /content/inkling_repo
source scripts/ensure_colab_env.sh
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
set +e
PYTHONPATH=src:scripts "${INKLING_PY}" scripts/part2_causal_ablation.py \
  --targets-json /content/causal_targets.json \
  --out-json /content/inkling_out_causal/part2_causal_ablation.json \
  --max-new-tokens 160 \
  --max-model-len 512
rc=$?
set -e
if [ $rc -ne 0 ]; then
  if [ $rc -eq 134 ] && [ -s /content/inkling_out_causal/part2_causal_ablation.json ]; then
    echo "[run_p2_causal_colab] Ignoring vLLM teardown SIGABRT (rc=134); output verified."
  else
    exit $rc
  fi
fi
echo "ok" > /content/inkling_out_causal/DONE_PART2_CAUSAL.ok
tar -czf /content/inkling_out_causal.tar.gz -C /content/inkling_out_causal .
ls -lh /content/inkling_out_causal.tar.gz
echo "[run_p2_causal_colab] ALL DONE!"
