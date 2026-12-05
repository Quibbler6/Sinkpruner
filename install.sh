#!/usr/bin/env bash
# ============================================================
# SinkPruner setup -- mirrors the README "Installation" section.
#
# Create and activate the environment first:
#   conda create -n sinkpruner python=3.10 -y
#   conda activate sinkpruner
#   bash install.sh
#
# Override the interpreter with PYTHON=<path> if not using `python` from PATH.
# ============================================================
set -euo pipefail

PYTHON=${PYTHON:-python}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo "### [1/4] installing llava (editable)"
"$PYTHON" -m pip install -e .

echo "### [2/4] installing the eval stack (torch / transformers / lmms-eval)"
"$PYTHON" -m pip install -r requirements.txt

echo "### [3/4] upgrading datasets over lmms-eval's 2.16.1 pin"
"$PYTHON" -m pip install "datasets==3.6.0"

echo "### [4/4] registering the sinkpruner wrapper into lmms-eval"
"$PYTHON" lmms_eval_integration/install.py

echo ""
echo "### Done. Verify with:"
echo "    python -c \"from lmms_eval.models import sinkpruner; print('ok')\""
