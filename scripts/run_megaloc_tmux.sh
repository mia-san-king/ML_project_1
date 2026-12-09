#!/usr/bin/env bash
# MegaLoc features, then M0/M1 retrieval. Usage: GPU=2 bash scripts/run_megaloc_tmux.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU (never 3)}"
export P2_DATA=/rcp-scratch/students/yijliu/ml-project2/data
export HF_HOME=/rcp-scratch/students/yijliu/hf_cache
export TORCH_HOME=/rcp-scratch/students/yijliu/hf_cache/torch
export TMPDIR=/rcp-scratch/students/yijliu/tmp
PY=/rcp-scratch/students/yijliu/.conda/envs/ml-p2/bin/python
LOG="$P2_DATA/results/megaloc.log"

tmux new-session -d -s megaloc "set -o pipefail; \
  ($PY scripts/cache_megaloc.py && $PY scripts/run_megaloc_knn.py) 2>&1 | grep -v -e Warning -e '.nfs' | tee $LOG"
echo "tmux session 'megaloc' on GPU $CUDA_VISIBLE_DEVICES, log $LOG"
