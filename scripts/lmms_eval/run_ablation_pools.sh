#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-1.5-7B -- salience(dominant):diversity(contextual) POOL-SPLIT ablation
#   Fixed RETAIN_TOKN=32, VERSION=3_2. The two vision-side pool sizes sum to 2*32 = 64;
#   only their ratio changes. All other hyperparameters (prune layers [2,6,15], per-stage
#   retain [54,36,22]) are kept fixed.
#   Pool sizes are injected via env: VZ_DOMINANT / VZ_CONTEXTUAL (read by the wrapper).
# Usage: bash run_ablation_pools.sh [output_root] [num_gpus] [port] [limit]
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env.sh"

export RETAIN_TOKN=32
export VERSION=${VERSION:-3_2}
export PRUNE_METHOD=sinkpruner

OUTROOT=${1:-}
[ -z "$OUTROOT" ] && OUTROOT="$SINKPRUNER_DATA/sinkpruner_logs/abl_pools_$(date +%Y%m%d_%H%M%S)"
NGPU=${2:-8}
PORT=${3:-13120}
LIMIT=${4:-}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
TASKS="pope,mme"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# label : ratio_s : ratio_d : VZ_DOMINANT : VZ_CONTEXTUAL   (dominant+contextual == 64)
declare -a SETTINGS=(
  "r37:3:7:19:45"
  "r46:4:6:26:38"
  "r55:5:5:32:32"
  "r64:6:4:38:26"
  "r73:7:3:45:19"
)

for s in "${SETTINGS[@]}"; do
  IFS=':' read -r label rn rd dom ctx <<< "$s"
  export VZ_DOMINANT="$dom"
  export VZ_CONTEXTUAL="$ctx"
  STAMP=$(date +%Y%m%d_%H%M%S)
  echo ""
  echo "==================== [$label] $rn:$rd  dom=$dom ctx=$ctx ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks $TASKS --batch_size 1 $LIMIT_ARG \
      --log_samples --log_samples_suffix "abl_pool_${label}" \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/abl_pools_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done
echo "output root: $OUTROOT"
