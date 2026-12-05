#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-1.5-7B -- MMBench-EN (dev) (lmms-eval)
# Usage: RETAIN_TOKN=64 bash scripts/lmms_eval/llava15/mmbench_en.sh
# Optional env: NGPU=8 PORT=12888 SINKPRUNER_DATA=<data_root> MODEL_LLAVA15=<model_path>
# Notes:
#   * run inside the prepared conda/venv environment (see README)
#   * RETAIN_TOKN is the per-layer average visual-token budget:
#     LLaVA-1.5: 576 (baseline) / 192 / 128 / 64 / 32
#   * PRUNE_METHOD defaults to sinkpruner (RETAIN_TOKN>=576 => baseline)
# ============================================================
set -uo pipefail

RETAIN_TOKN=${RETAIN_TOKN:-64}
NGPU=${NGPU:-8}
PORT=${PORT:-12888}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export SINKPRUNER_ROOT=${SINKPRUNER_ROOT:-$ROOT}
DATA=${SINKPRUNER_DATA:-"$ROOT/data"}
# HF_HOME must point at THIS data root's cache (do NOT inherit a foreign global
# HF_HOME, otherwise the CLIP vision tower resolves from the wrong cache).
export HF_HOME="$DATA/datasets"
export HF_DATASETS_CACHE="$DATA/datasets_cache"
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
MODEL=${MODEL_LLAVA15:-"$DATA/models/llava-v1.5-7b"}

if [ "$RETAIN_TOKN" -ge 576 ]; then
  export PRUNE_METHOD=none
else
  export PRUNE_METHOD=${PRUNE_METHOD:-sinkpruner}
fi
export RETAIN_TOKN VERSION=3_2

accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
    --model sinkpruner \
    --model_args "pretrained=$MODEL,conv_template=vicuna_v1" \
    --tasks mmbench_en_dev \
    --batch_size 1 \
    --output_path "$DATA/sinkpruner_logs/llava15/mmbench_en_r${RETAIN_TOKN}/"
