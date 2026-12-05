#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-1.5-7B -- LLM prune-layer POSITION sensitivity ablation (iso-budget)
#   Fixed budget RETAIN_TOKN=32 (vision-side image_shape=2*32=64), VERSION=3_2.
#   Baseline prune layers [2,6,15], retain [54,36,22] (32-layer average strictly =32).
#   Ablation: move ONE prune layer by +/-1 at a time and adjust that layer's adjacent
#             segment budget so the 32-layer per-layer average stays =32.
#   Prune layers / rates are injected via env: PRUNE_LOC / SPARSE_TOKENS
#   (score.py & modelling_pruned_llama.py read them at import time).
# Usage: bash run_ablation_layers.sh [output_root] [num_gpus] [port] [limit]
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env.sh"

export RETAIN_TOKN=32
export VERSION=${VERSION:-3_2}
export PRUNE_METHOD=sinkpruner

OUTROOT=${1:-}
[ -z "$OUTROOT" ] && OUTROOT="$SINKPRUNER_DATA/sinkpruner_logs/abl_layers_$(date +%Y%m%d_%H%M%S)"
NGPU=${2:-8}
PORT=${3:-12750}
LIMIT=${4:-}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
TASKS="pope,mme"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# label : PRUNE_LOC : SPARSE_TOKENS   (per-layer average strictly =32)
declare -a SETTINGS=(
  "baseline:2,6,15:54,36,22"
  "A1_L0m1:1,6,15:56,36,22"
  "A2_L0p1:3,6,15:51,36,22"
  "B1_L1m1:2,5,15:54,38,22"
  "B2_L1p1:2,7,15:54,34,22"
  "C1_L2m1:2,6,14:54,36,23"
  "C2_L2p1:2,6,16:54,36,21"
)

for s in "${SETTINGS[@]}"; do
  IFS=':' read -r label loc sp <<< "$s"
  export PRUNE_LOC="$loc"
  export SPARSE_TOKENS="$sp"
  STAMP=$(date +%Y%m%d_%H%M%S)
  echo ""
  echo "==================== [$label] PRUNE_LOC=$loc SPARSE_TOKENS=$sp  ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks $TASKS \
      --batch_size 1 \
      $LIMIT_ARG \
      --log_samples \
      --log_samples_suffix "abl_${label}" \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/abl_layers_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done
echo "output root: $OUTROOT"
