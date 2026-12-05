#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-NeXT-7B automated sweep (baseline / retain320 / retain160) x 5 benchmarks
#   Tasks  : ScienceQA-IMG, GQA, TextVQA(val), POPE, MME
#   Configs: baseline(no pruning ~2880) | retain320 | retain160
#   VERSION=3_2 (SinkPruner). Each config loads the model once and runs all 5 tasks.
# Usage: bash run_next_sweep.sh [output_root] [num_gpus] [port] [limit]
#   smoke: bash run_next_sweep.sh "" 1 12730 4
#   full : bash run_next_sweep.sh "" 8 12730
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env_next.sh"

OUTROOT=${1:-}
[ -z "$OUTROOT" ] && OUTROOT="$SINKPRUNER_DATA/sinkpruner_logs/next_sweep_$(date +%Y%m%d_%H%M%S)"
NGPU=${2:-8}
PORT=${3:-12730}
LIMIT=${4:-}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
TASKS="scienceqa_img,gqa,textvqa_val,pope,mme"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# Fewer retained tokens = less memory / faster -> retain160 -> retain320 -> baseline (last)
declare -a SETTINGS=("retain160:160" "retain320:320" "baseline:2880")

echo "###################################################################"
echo "# SinkPruner @ LLaVA-NeXT-7B  SWEEP"
echo "#   VERSION=$VERSION   model=$MODEL_LLAVA_NEXT"
echo "#   tasks(5): $TASKS"
echo "#   configs(3): baseline(~2880) / retain320 / retain160"
echo "#   GPU=$NGPU   ${LIMIT_ARG}   out=$OUTROOT"
echo "###################################################################"

for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  export RETAIN_TOKN=$retain          # MUST export before python starts (score.py reads at import)
  STAMP=$(date +%Y%m%d_%H%M%S)
  echo ""
  echo "==================== [$label] RETAIN_TOKN=$retain  ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA_NEXT,conv_template=vicuna_v1" \
      --tasks $TASKS \
      --batch_size 1 \
      $LIMIT_ARG \
      --log_samples \
      --log_samples_suffix "sinkpruner_next_${label}_retain${retain}" \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/sinkpruner_next_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done

echo ""
echo "==================== collecting results ===================="
python "$(dirname "$0")/collect_results.py" --sweep_dir "$OUTROOT" --preset next
echo "==================== SWEEP ALL DONE ===================="
echo "output root: $OUTROOT"
