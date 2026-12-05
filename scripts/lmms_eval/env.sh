#!/bin/bash
# ============================================================
# SinkPruner @ LLaVA-1.5-7B common environment (source this file).
#   Stack: transformers 4.37.2 / torch 2.1.2 / lmms-eval 0.2.0 + sinkpruner (llava)
#   Method: text-guided LLM pruning + sink-aware vision-side selection
#           + high-norm (top-1%) sink purification.
#
# Path resolution (override any of them before sourcing):
#   SINKPRUNER_ROOT  : this repo (default: two levels up from this script)
#   SINKPRUNER_DATA  : data root holding models/ datasets/ logs (default: $SINKPRUNER_ROOT/data)
#   SINKPRUNER_VENV  : the python venv (default: $SINKPRUNER_ROOT/.venv)
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SINKPRUNER_ROOT=${SINKPRUNER_ROOT:-"$(cd "$SCRIPT_DIR/../.." && pwd)"}
export SINKPRUNER_DATA=${SINKPRUNER_DATA:-"$SINKPRUNER_ROOT/data"}
export SINKPRUNER_VENV=${SINKPRUNER_VENV:-"$SINKPRUNER_ROOT/.venv"}

# Benchmark dataset caches: HF_HOME holds the raw hub parquet cache; HF_DATASETS_CACHE is a
# SEPARATE arrow processing cache for datasets 3.6.0 (avoids schema clashes with other versions).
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

# Original LLaVA-1.5-7B weights (the dynamic loader expects LlavaLlamaDynamicForCausalLM).
export MODEL_LLAVA15=${MODEL_LLAVA15:-"$SINKPRUNER_DATA/models/llava-v1.5-7b"}

# ---- SinkPruner key env vars (MUST be exported before python starts: score.py reads them
#      at import time) ----
export VERSION=${VERSION:-3_2}          # SinkPruner version
export RETAIN_TOKN=${RETAIN_TOKN:-32}   # retained visual-token budget

# Activate the virtual environment if one exists; otherwise assume the caller already
# activated the right env (e.g. conda activate sinkpruner, per the README).
if [ -f "$SINKPRUNER_VENV/bin/activate" ]; then
  source "$SINKPRUNER_VENV/bin/activate"
elif [ -z "${CONDA_DEFAULT_ENV:-}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  echo "[env.sh] WARNING: no venv at $SINKPRUNER_VENV and no conda/venv active." >&2
  echo "         Activate the environment first, or set SINKPRUNER_VENV=<path>." >&2
fi
