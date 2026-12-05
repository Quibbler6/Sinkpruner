#!/bin/bash
# ============================================================
# Controlled method comparison @ LLaVA-1.5-7B: same weights, same lmms-eval env.
#   7 configs: baseline / SinkPruner(128,32) / vision-only(128,32) / FastV(128,32)
#
#   NOTE on the vision-only baseline: it runs with
#   VERSION=2_0, whose vision-side selection code path (CLS-attention dominant +
#   uniform-sample&merge contextual) reproduces the vision-only baseline.
#   Do NOT use VERSION=3_2 here (that would enable SinkPruner's sink purification).
#
# Usage: bash run_method_cmp.sh [output_root] [num_gpus] [port] [limit] [tasks]
# ============================================================
set -uo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/method_cmp_$(date +%Y%m%d_%H%M%S)"}
NGPU=${2:-8}
PORT=${3:-13500}
LIMIT=${4:-}
TASKS=${5:-"mme,pope,mmbench_en_dev"}
LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
mkdir -p "$OUTROOT" "$SINKPRUNER_DATA/eval_logs"

declare -a CONFIGS=(
  "baseline|PRUNE_METHOD=none RETAIN_TOKN=576 VERSION=3_2"
  "sink_r128|PRUNE_METHOD=sinkpruner RETAIN_TOKN=128 VERSION=3_2"
  "sink_r32|PRUNE_METHOD=sinkpruner RETAIN_TOKN=32 VERSION=3_2"
  "visionzip_r128|PRUNE_METHOD=visionzip RETAIN_TOKN=128 VERSION=2_0 VZ_DOMINANT=51 VZ_CONTEXTUAL=77"
  "visionzip_r32|PRUNE_METHOD=visionzip RETAIN_TOKN=32 VERSION=2_0 VZ_DOMINANT=13 VZ_CONTEXTUAL=19"
  "fastv_r128|PRUNE_METHOD=fastv RETAIN_TOKN=128 FASTV_KEEP=128 FASTV_LAYER=2"
  "fastv_r32|PRUNE_METHOD=fastv RETAIN_TOKN=32 FASTV_KEEP=32 FASTV_LAYER=2"
)

echo "### Method cmp @ LLaVA-1.5-7B | tasks=$TASKS GPU=$NGPU out=$OUTROOT ${LIMIT_ARG}"
for cfg in "${CONFIGS[@]}"; do
  label="${cfg%%|*}"; assigns="${cfg#*|}"
  unset PRUNE_METHOD PRUNE_LOC SPARSE_TOKENS VZ_DOMINANT VZ_CONTEXTUAL FASTV_KEEP FASTV_LAYER RETAIN_TOKN VERSION
  export $assigns
  outdir="$OUTROOT/$label"; mkdir -p "$outdir"
  echo ""; echo "==================== [$label] $assigns ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks $TASKS --batch_size 1 $LIMIT_ARG \
      --log_samples --log_samples_suffix "$label" \
      --output_path "$outdir/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/method_cmp_${label}.log"
  echo "==================== [$label] done ($(date '+%H:%M:%S')) ===================="
done
echo "==================== ALL DONE: $OUTROOT ===================="
