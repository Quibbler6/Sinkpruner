#!/bin/bash
# ============================================================
# Paper Table 1 reproduction sweep @ LLaVA-1.5-7B (SinkPruner rows only)
#   3 configs: baseline(576) / retain64(88.9%) / retain32(94.4%)
#   7 benchmarks (Table 1 set): GQA, MMB-EN, MMB-CN, MME, POPE, SQA, TextVQA
# Usage: bash run_table1.sh [output_root] [num_gpus] [port]
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env.sh"

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/table1"}
NGPU=${2:-8}
PORT=${3:-12888}
TASKS="gqa,mmbench_en_dev,mmbench_cn_dev,mme,pope,scienceqa_img,textvqa_val"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# fast -> slow
declare -a SETTINGS=("retain32:32" "retain64:64" "baseline:576")

echo "###################################################################"
echo "# SinkPruner @ LLaVA-1.5-7B  TABLE 1 SWEEP"
echo "#   tasks(7): $TASKS"
echo "#   GPU=$NGPU  out=$OUTROOT"
echo "###################################################################"

for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  # MUST export before python starts (score.py reads env at import time)
  unset PRUNE_METHOD VZ_DOMINANT VZ_CONTEXTUAL FASTV_KEEP FASTV_LAYER PRUNE_LOC SPARSE_TOKENS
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
      --log_samples \
      --log_samples_suffix "table1_${label}_retain${retain}" \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/table1_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done

echo ""; echo "==================== TABLE 1 SWEEP ALL DONE: $OUTROOT ===================="
