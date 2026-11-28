#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shard="${1:-all}"
case "$shard" in
    tsai|cic|all) ;;
    *) printf 'Usage: bash run_server.sh [tsai|cic|all]\n' >&2; exit 64 ;;
esac
export CUDA_DEVICE_INDEX="${CUDA_DEVICE_INDEX:-0}"
export PYTHONUTF8=1
export REPRODUCTION_DATA_DIR="${REPRODUCTION_DATA_DIR:-$PWD/data}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
export MPLBACKEND=Agg
mkdir -p "outputs/$shard"
flock -n "outputs/$shard/run.lock" .venv/bin/python -u revision_runner.py --shard "$shard" \
    2>&1 | tee -a "outputs/$shard/reproduction.log"
