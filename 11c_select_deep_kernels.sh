#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

decode_probe_metadata_json="$REPORTS_DIR/decode_ncu_probe_metadata.json"

if [[ ! -f "$decode_probe_metadata_json" ]]; then
  workflow_log "Decode probe metadata is required to resolve the early and steady decode iterations: $decode_probe_metadata_json"
  workflow_log "Run bash 10_target_profile_decode.sh first for the active precision."
  exit 1
fi

read -r early_iteration steady_iteration < <("$PYTHON_BIN" - "$decode_probe_metadata_json" <<'PY'
import json
import pathlib
import sys

metadata_path = pathlib.Path(sys.argv[1])
payload = json.loads(metadata_path.read_text())
selection = payload.get("decode_steady_state_iteration_selection", {})
representative_iteration = selection.get("representative_iteration")
actual_output_token_count = (
    selection.get("actual_output_token_count")
    or payload.get("actual_output_token_count")
)
if representative_iteration is None or actual_output_token_count is None:
    raise SystemExit(1)
early_iteration = 4 if int(actual_output_token_count) >= 8 else 1
print(int(early_iteration), int(representative_iteration))
PY
)

prefill_config_json="$REPORTS_DIR/deep_kernel_config_prefill.json"
early_config_json="$REPORTS_DIR/deep_kernel_config_decode_iter$(printf "%03d" "$early_iteration").json"
steady_config_json="$REPORTS_DIR/deep_kernel_config_decode_iter$(printf "%03d" "$steady_iteration").json"

function config_summary() {
  local config_json="${1:?config path is required}"
  "$PYTHON_BIN" - "$config_json" <<'PY'
import json
import pathlib
import sys

config_path = pathlib.Path(sys.argv[1])
payload = json.loads(config_path.read_text())
print(
    f"{int(payload.get('selected_canonical_kernel_count') or payload.get('predicted_kernel_match_count') or 0)}\t"
    f"{int(payload.get('known_raw_kernel_name_count') or 0)}\t"
    f"{int(payload.get('predicted_launch_match_count') or 0)}"
)
PY
}

workflow_log "Selecting deep-profile kernels for prefill."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" select-deep-kernels \
  --phase prefill \
  --top-n-per-family "$DL_NCU_DEEP_TOP_N_PER_FAMILY" \
  --top-n-shift "$DL_NCU_DEEP_TOP_N_SHIFT" \
  --cache-validation-max-kernels "$DL_NCU_CACHE_VALIDATION_MAX_KERNELS" \
  --source-counter-n "$DL_NCU_DEEP_SOURCE_N" \
  --max-kernels-per-run "$DL_NCU_DEEP_MAX_KERNELS_PER_RUN"
IFS=$'\t' read -r prefill_selected_count prefill_raw_count prefill_launch_count < <(config_summary "$prefill_config_json")
workflow_log \
  "Prefill deep-kernel coverage: canonical=${prefill_selected_count}, raw_variants=${prefill_raw_count}, predicted_launches=${prefill_launch_count}"

# Keep generating both decode configs even though 11e defaults to steady-state
# deep capture only. The early decode config is retained for full/manual runs
# enabled with DL_NCU_DECODE_DEEP_INCLUDE_EARLY=1.
workflow_log "Selecting deep-profile kernels for early decode iteration ${early_iteration}."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" select-deep-kernels \
  --phase decode \
  --iteration "$early_iteration" \
  --top-n-per-family "$DL_NCU_DEEP_TOP_N_PER_FAMILY" \
  --top-n-shift "$DL_NCU_DEEP_TOP_N_SHIFT" \
  --cache-validation-max-kernels "$DL_NCU_CACHE_VALIDATION_MAX_KERNELS" \
  --source-counter-n "$DL_NCU_DEEP_SOURCE_N" \
  --max-kernels-per-run "$DL_NCU_DEEP_MAX_KERNELS_PER_RUN"
IFS=$'\t' read -r early_selected_count early_raw_count early_launch_count < <(config_summary "$early_config_json")
workflow_log \
  "Decode iter ${early_iteration} deep-kernel coverage: canonical=${early_selected_count}, raw_variants=${early_raw_count}, predicted_launches=${early_launch_count}"

workflow_log "Selecting deep-profile kernels for steady decode iteration ${steady_iteration}."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" select-deep-kernels \
  --phase decode \
  --iteration "$steady_iteration" \
  --top-n-per-family "$DL_NCU_DEEP_TOP_N_PER_FAMILY" \
  --top-n-shift "$DL_NCU_DEEP_TOP_N_SHIFT" \
  --cache-validation-max-kernels "$DL_NCU_CACHE_VALIDATION_MAX_KERNELS" \
  --source-counter-n "$DL_NCU_DEEP_SOURCE_N" \
  --max-kernels-per-run "$DL_NCU_DEEP_MAX_KERNELS_PER_RUN"
IFS=$'\t' read -r steady_selected_count steady_raw_count steady_launch_count < <(config_summary "$steady_config_json")
workflow_log \
  "Decode iter ${steady_iteration} deep-kernel coverage: canonical=${steady_selected_count}, raw_variants=${steady_raw_count}, predicted_launches=${steady_launch_count}"
workflow_log \
  "Default deep decode capture now uses only steady iter ${steady_iteration}; set DL_NCU_DECODE_DEEP_INCLUDE_EARLY=1 to also capture early iter ${early_iteration}."
