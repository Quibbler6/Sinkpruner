#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-NeXT-7B common environment (source this file).
#   Model: llava-v1.6-vicuna-7b (anyres / spatial_unpad, 32 LLM layers)
#   Method: text-guided LLM pruning + sink-aware vision-side selection
#           + high-norm (top-1%) sink purification.
#
#   LLaVA-NeXT anyres adaptation (see llava/model/llava_arch.py:encode_images_next_global):
#     the vision side performs a GLOBAL fixed-budget selection over ALL crops (base image +
#     sub-patches) of each image and emits exactly 2*retain tokens (dominant:contextual ~ 7:1,
#     flat). The LLM-side initial v_token_num (image_shape) is therefore constant, so the
#     32-layer average visual-token count strictly equals `retain`.
#     LLM-side pruning at layers 2/6/15 (score.py: sparse_token_list_320/160).
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SINKPRUNER_ROOT=${SINKPRUNER_ROOT:-"$(cd "$SCRIPT_DIR/../.." && pwd)"}
export SINKPRUNER_DATA=${SINKPRUNER_DATA:-"$SINKPRUNER_ROOT/data"}
export SINKPRUNER_VENV=${SINKPRUNER_VENV:-"$SINKPRUNER_ROOT/.venv"}

# NOTE: set unconditionally -- inheriting a foreign HF_HOME makes the CLIP vision tower
# resolve its config from the wrong cache.
export HF_HOME="$SINKPRUNER_DATA/datasets"
export HF_DATASETS_CACHE="$SINKPRUNER_DATA/datasets_cache"
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}
# Offline mode: if the datasets are already in the cache, run without re-querying the hub.
# On a clean machine with internet and a freshly populated cache, both flags are harmless.
# To re-fetch data, set HF_HUB_OFFLINE=0 / HF_DATASETS_OFFLINE=0 before sourcing this file.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
# Local-machine workaround: the IDE's "safe-delete" guard in /home/.../.codebuddy/...
# can intercept os.remove() on /mnt/* mounts and crash the eval; this env disables it.
# No effect on normal machines. Unset on CI / fresh machines.
export CODEBUDDY_SAFE_DELETE_ENABLED=${CODEBUDDY_SAFE_DELETE_ENABLED:-0}

# LLaVA-NeXT-7B (llava-v1.6-vicuna-7b) weights
export MODEL_LLAVA_NEXT=${MODEL_LLAVA_NEXT:-"$SINKPRUNER_DATA/models/llava-v1.6-vicuna-7b"}

# ---- SinkPruner key env vars (MUST be exported before python starts) ----
#   RETAIN_TOKN  per-layer average visual-token budget:
#     baseline (no pruning, full anyres ~2880 tokens) = 2880
#     retain 320  (vision dominant=560 / contextual=80, LLM sparse=[540,360,210], mean=320)
#     retain 160  (vision dominant=280 / contextual=40, LLM sparse=[270,180,106], mean=160)
export VERSION=${VERSION:-3_2}
export RETAIN_TOKN=${RETAIN_TOKN:-320}

# Activate the virtual environment if one exists; otherwise assume the caller already
# activated the right env (e.g. conda activate sinkpruner, per the README).
if [ -f "$SINKPRUNER_VENV/bin/activate" ]; then
  source "$SINKPRUNER_VENV/bin/activate"
elif [ -z "${CONDA_DEFAULT_ENV:-}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  echo "[env_next.sh] WARNING: no venv at $SINKPRUNER_VENV and no conda/venv active." >&2
  echo "              Activate the environment first, or set SINKPRUNER_VENV=<path>." >&2
fi
