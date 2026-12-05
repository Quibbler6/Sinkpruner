#!/bin/bash
# Fast Table-1 sweep @ LLaVA-1.5-7B (SinkPruner rows, no MMBench)
#   3 configs: retain32 / retain64 / baseline(576)
#   5 benchmarks: GQA, MME, POPE, SQA, TextVQA
set -uo pipefail
source "$(dirname "$0")/env.sh"

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/table1"}
NGPU=${2:-8}
PORT=${3:-12888}
TASKS="gqa,mme,pope,scienceqa_img,textvqa_val"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

declare -a SETTINGS=("retain32:32" "retain64:64" "baseline:576")

echo "### TABLE1-FAST: tasks=$TASKS gpus=$NGPU out=$OUTROOT"
for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  unset PRUNE_METHOD VZ_DOMINANT VZ_CONTEXTUAL FASTV_KEEP FASTV_LAYER PRUNE_LOC SPARSE_TOKENS
  if [ "$retain" -ge 576 ]; then export PRUNE_METHOD=none; else export PRUNE_METHOD=sinkpruner; fi
  export RETAIN_TOKN=$retain VERSION=3_2
  STAMP=$(date +%H%M%S)
  echo ""
  echo "==================== [$label] RETAIN_TOKN=$retain ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks $TASKS --batch_size 1 \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/table1_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done
echo "==================== ALL DONE: $OUTROOT ===================="
