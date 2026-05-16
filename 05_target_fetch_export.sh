#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

workflow_log "Fetching the packaged Edge-LLM export bundle onto the Thor target for active precision: $ACTIVE_PRECISION."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" target-fetch-export "$@"
