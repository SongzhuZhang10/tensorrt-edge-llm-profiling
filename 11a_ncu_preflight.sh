#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" ncu-preflight

workflow_log "Saved NCU capability snapshot to $REPORTS_DIR/ncu_capabilities.json"
