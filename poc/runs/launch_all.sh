#!/usr/bin/env bash
# Launch both SFT forks in parallel, one per Fireworks account (limit = 1 run/account).
# Usage: bash poc/runs/launch_all.sh [extra sft_launch args, forwarded to both]
set -u
cd "$(dirname "$0")/../.." || exit 1

EXTRA=("$@")
PY=.venv/bin/python
LOGS=poc/runs
mkdir -p "$LOGS" poc/sft_logs/fork_a poc/sft_logs/fork_b

launch() { # name token dataset batch seq rank logpath
  local name=$1 token=$2 data=$3 batch=$4 seq=$5 rank=$6 logpath=$7
  setsid nohup env FIREWORKS_API_KEY="$token" HF_TOKEN="${HF_TOKEN:-}" \
    "$PY" -m poc.sft_launch --launch \
    --dataset "$data" --eval-dataset /tmp/eval2.jsonl \
    --epochs 2 --batch-size "$batch" --max-seq-len "$seq" --lora-rank "$rank" \
    --log-path "$logpath" --max-eval-seqs 2 --dcp-save-interval 30 \
    --output-model-id "trace-${name//_/-}" "${EXTRA[@]}" \
    >> "$LOGS/$name.log" 2>&1 < /dev/null &
  echo "$name pid $!"
}

launch fork_a "$FIREWORKS_TOKEN"  poc/data/traces/clean/fork_a_8k.jsonl  16 8192  128 poc/sft_logs/fork_a
launch fork_b "$FIREWORKS_TOKEN2" poc/data/traces/clean/fork_b_16k.jsonl  8 16384 128 poc/sft_logs/fork_b
