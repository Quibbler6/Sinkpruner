#!/bin/bash
# ============================================================
# Paper Table 15 reproduction @ LLaVA-NeXT-7B (SinkPruner rows)
#   3 configs: baseline(2880) / retain320(88.9%) / retain160(94.4%)
#   3 benchmarks: GQA, TextVQA-val, POPE
# Usage: bash run_table15.sh [out_root] [gpus] [port] [limit]
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env_next.sh"

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/table15_$(date +%Y%m%d_%H%M%S)"}
NGPU=${2:-8}
PORT=${3:-12920}
LIMIT=${4:-}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
TASKS="gqa,textvqa_val,pope"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

# fewer retained tokens = less memory / faster -> retain160 -> retain320 -> baseline
declare -a SETTINGS=("retain160:160" "retain320:320" "baseline:2880")

echo "###################################################################"
echo "# SinkPruner @ LLaVA-NeXT-7B  TABLE 15 SWEEP"
echo "#   tasks(3): $TASKS"
echo "#   configs(3): baseline(~2880) / retain320 / retain160"
echo "#   GPU=$NGPU  out=$OUTROOT"
echo "###################################################################"

for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  export RETAIN_TOKN=$retain          # MUST export before python starts (score.py reads at import)
  STAMP=$(date +%Y%m%d_%H%M%S)
  echo ""
  echo "==================== [$label] RETAIN_TOKN=$retain ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA_NEXT,conv_template=vicuna_v1" \
      --tasks $TASKS \
      --batch_size 1 \
      $LIMIT_ARG \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/table15_${label}_${STAMP}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done

echo ""
echo "==================== collecting Table 15 results ===================="
python "$(dirname "$0")/report_table15.py" --sweep_dir "$OUTROOT"
echo "==================== SWEEP ALL DONE ===================="
echo "output root: $OUTROOT"
