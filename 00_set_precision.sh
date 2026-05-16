#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

if [[ $# -ne 1 ]]; then
  workflow_log "Usage: bash 00_set_precision.sh <fp16|nvfp4|fp8>"
  exit 1
fi

"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" set-precision --precision "$1"
