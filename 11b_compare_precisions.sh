#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

decode_probe_metadata_json="$REPORTS_DIR/decode_ncu_probe_metadata.json"

if [[ ! -f "$decode_probe_metadata_json" ]]; then
  workflow_log "Decode probe metadata is required to resolve the representative iteration: $decode_probe_metadata_json"
  workflow_log "Run bash 10_target_profile_decode.sh first for the active precision."
  exit 1
fi

representative_iteration="$("$PYTHON_BIN" - "$decode_probe_metadata_json" <<'PY'
import json
import pathlib
import sys

metadata_path = pathlib.Path(sys.argv[1])
payload = json.loads(metadata_path.read_text())
selection = payload.get("decode_steady_state_iteration_selection", {})
representative_iteration = selection.get("representative_iteration")
if representative_iteration is None:
    raise SystemExit(1)
print(int(representative_iteration))
PY
)"

workflow_log "Building the cross-precision comparison for prefill."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" compare-precisions \
  --phase prefill

workflow_log \
  "Building the cross-precision comparison for decode using representative iteration " \
  "${representative_iteration}."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" compare-precisions \
  --phase decode \
  --decode-iter "$representative_iteration"

workflow_log "Saved cross-precision comparison outputs under $ARTIFACTS_DIR/reports"
