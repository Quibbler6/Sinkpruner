#!/bin/bash
# Re-run TextVQA-val with OCR tokens in the prompt (paper/LLaVA-native convention:
# llava_textvqa_val_v051_ocr.jsonl appends "Reference OCR token: ...").
# Requires tasks/textvqa/_default_template_textvqa_yaml to have `ocr: true`.
set -uo pipefail
source "$(dirname "$0")/env.sh"

OUTROOT=${1:-"$SINKPRUNER_DATA/sinkpruner_logs/table1"}
NGPU=${2:-8}
PORT=${3:-12891}

declare -a SETTINGS=("retain32:32" "retain64:64" "baseline:576")
echo "### TEXTVQA-OCR re-run (3 configs)"
for s in "${SETTINGS[@]}"; do
  label=${s%%:*}; retain=${s##*:}
  unset PRUNE_METHOD VZ_DOMINANT VZ_CONTEXTUAL PRUNE_LOC SPARSE_TOKENS
  if [ "$retain" -ge 576 ]; then export PRUNE_METHOD=none; else export PRUNE_METHOD=sinkpruner; fi
  export RETAIN_TOKN=$retain VERSION=3_2
  echo "==================== [$label] textvqa-ocr RETAIN_TOKN=$retain ($(date '+%H:%M:%S')) ===================="
  accelerate launch --num_processes=$NGPU --main_process_port=$PORT -m lmms_eval \
      --model sinkpruner \
      --model_args "pretrained=$MODEL_LLAVA15,conv_template=vicuna_v1" \
      --tasks textvqa_val --batch_size 1 \
      --output_path "$OUTROOT/$label/" \
      2>&1 | tee "$SINKPRUNER_DATA/eval_logs/textvqa_ocr_${label}.log"
done
echo "==================== TEXTVQA-OCR ALL DONE ===================="
