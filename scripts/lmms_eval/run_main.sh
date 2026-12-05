#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-1.5-7B main sweep
#   Configs: baseline(576) / retain192 / retain128 / retain64 / retain32
#   Tasks  : the 8 paper main-table benchmarks
# Usage: bash run_main.sh [output_root] [num_gpus] [port] [limit]
#   smoke: bash run_main.sh "" 1 12999 4
#   full : bash run_main.sh "" 8 12700
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env.sh"

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/main_$(date +%Y%m%d_%H%M%S)"}
NGPU=${2:-8}
PORT=${3:-12700}
LIMIT=${4:-}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
TASKS="gqa,mmbench_en_dev,mmbench_cn_dev,mme,pope,scienceqa_img,textvqa_val,vizwiz_vqa_val"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# From memory-light/fast -> slow
declare -a SETTINGS=("retain32:32" "retain64:64" "retain128:128" "retain192:192" "baseline:576")

echo "###################################################################"
echo "# SinkPruner @ LLaVA-1.5-7B  MAIN SWEEP"
echo "#   VERSION=$VERSION  model=$MODEL_LLAVA15"
echo "#   tasks(8): $TASKS"
echo "#   GPU=$NGPU  ${LIMIT_ARG}  out=$OUTROOT"
echo "###################################################################"

for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  # MUST export before python starts (score.py reads env at import time)
  if [ "$retain" -ge 576 ]; then
    export PRUNE_METHOD=none
  else
    export PRUNE_METHOD=sinkpruner
  fi
  export RETAIN_TOKN=$retain
  export VERSION=3_2
  STAMP=$(date +%Y%m%d_%H%M%S)
  echo ""
  echo "==================== [$label] RETAIN_TOKN=$retain  ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks $TASKS \
      --batch_size 1 \
      $LIMIT_ARG \
      --log_samples \
      --log_samples_suffix "sinkpruner_${label}_retain${retain}" \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/sinkpruner_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done

echo ""; echo "==================== SWEEP ALL DONE: $OUTROOT ===================="
