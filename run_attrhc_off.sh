#!/bin/bash
# Wait for current experiment to finish, then run attrhc_off

PID=667966
echo "Waiting for PID $PID to finish..."
while kill -0 $PID 2>/dev/null; do
    sleep 30
done
echo "PID $PID finished. Starting attrhc_off..."

cd /root/AttrHC
nohup python -m experiments.exp_msmarco_balanced \
    --balanced-dir cache/msmarco_balanced \
    --db-cache cache/msmarco_enriched_local.pkl \
    --encoder-type local \
    --text-model BAAI/bge-base-en-v1.5 \
    --backend openai_compat \
    --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 \
    --api-key-env OPENAI_API_KEY \
    --capacity 200 \
    --top-k 8 \
    --gptcache-threshold 0.85 \
    --configs attrhc_off \
    --out results/exp_msmarco_balanced_v2 \
    >> logs/exp_msmarco_balanced_v2.log 2>&1
echo "attrhc_off done."
