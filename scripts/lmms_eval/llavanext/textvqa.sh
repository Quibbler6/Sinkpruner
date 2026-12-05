#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-NeXT-7B -- TextVQA-val (OCR prompt) (lmms-eval)
# Usage: RETAIN_TOKN=320 bash scripts/lmms_eval/llavanext/textvqa.sh
# Optional env: NGPU=8 PORT=12920 SINKPRUNER_DATA=<data_root> MODEL_LLAVA_NEXT=<model_path>
# Notes:
#   * run inside the prepared conda/venv environment (see README)
#   * RETAIN_TOKN is the per-layer average visual-token budget:
#     LLaVA-NeXT: 2880 (baseline) / 320 / 160
#   * PRUNE_METHOD defaults to sinkpruner (RETAIN_TOKN>=2880 => baseline)
# ============================================================
set -uo pipefail

RETAIN_TOKN=${RETAIN_TOKN:-320}
NGPU=${NGPU:-8}
PORT=${PORT:-12920}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export SINKPRUNER_ROOT=${SINKPRUNER_ROOT:-$ROOT}
DATA=${SINKPRUNER_DATA:-"$ROOT/data"}
# HF_HOME must point at THIS data root's cache (do NOT inherit a foreign global
# HF_HOME, otherwise the CLIP vision tower resolves from the wrong cache).
export HF_HOME="$DATA/datasets"
export HF_DATASETS_CACHE="$DATA/datasets_cache"
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
MODEL=${MODEL_LLAVA_NEXT:-"$DATA/models/llava-v1.6-vicuna-7b"}

if [ "$RETAIN_TOKN" -ge 2880 ]; then
  export PRUNE_METHOD=none
else
  export PRUNE_METHOD=${PRUNE_METHOD:-sinkpruner}
fi
export RETAIN_TOKN VERSION=3_2

accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
    --model sinkpruner \
    --model_args "pretrained=$MODEL,conv_template=vicuna_v1" \
    --tasks textvqa_val \
    --batch_size 1 \
    --output_path "$DATA/sinkpruner_logs/llavanext/textvqa_r${RETAIN_TOKN}/"
