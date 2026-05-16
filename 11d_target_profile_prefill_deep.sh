#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

deep_kernel_config="$REPORTS_DIR/deep_kernel_config_prefill.json"
ncu_capabilities_json="$REPORTS_DIR/ncu_capabilities.json"

if [[ ! -f "$deep_kernel_config" ]]; then
  workflow_log "Deep-kernel selection config is missing: $deep_kernel_config"
  workflow_log "Run bash 11c_select_deep_kernels.sh first."
  exit 1
fi

if [[ ! -f "$ncu_capabilities_json" ]]; then
  workflow_log "NCU capability snapshot is missing: $ncu_capabilities_json"
  workflow_log "Run bash 11a_ncu_preflight.sh first."
  exit 1
fi

# Prefill has a single canonical deep capture rather than decode-style per-step
# representative iterations. `prefill_deep` is therefore the prefill-side
# equivalent of the steady-state-only default deep-capture policy.
prefill_deep_stem="$REPORTS_DIR/prefill_deep"
prefill_deep_report="${prefill_deep_stem}.ncu-rep"
prefill_deep_slice_cache="${prefill_deep_stem}.ncu-slice.json"
prefill_deep_metadata_json="$REPORTS_DIR/prefill_deep_ncu_run_metadata.json"
prefill_deep_runtime_profile_json="$REPORTS_DIR/prefill_deep_ncu_runtime_profile.json"
prefill_deep_response_file="$REPORTS_DIR/prefill_deep_ncu_args.txt"
prefill_deep_smoke_report="$REPORTS_DIR/prefill_deep_smoke.ncu-rep"
prefill_deep_response_payload="$REPORTS_DIR/prefill_deep_response_summary.json"
prefill_deep_smoke_summary="$REPORTS_DIR/prefill_deep_smoke_summary.json"
prefill_deep_registration_summary="$REPORTS_DIR/prefill_deep_registration_summary.json"

prefill_deep_recovery_stem="$REPORTS_DIR/prefill_deep_recovery"
prefill_deep_recovery_report="${prefill_deep_recovery_stem}.ncu-rep"
prefill_deep_recovery_response_file="$REPORTS_DIR/prefill_deep_recovery_ncu_args.txt"
prefill_deep_recovery_response_payload="$REPORTS_DIR/prefill_deep_recovery_response_summary.json"
prefill_deep_recovery_smoke_report="$REPORTS_DIR/prefill_deep_recovery_smoke.ncu-rep"
prefill_deep_recovery_smoke_summary="$REPORTS_DIR/prefill_deep_recovery_smoke_summary.json"
prefill_deep_recovery_slice_cache="${prefill_deep_recovery_stem}.ncu-slice.json"

rm -f \
  "$prefill_deep_report" \
  "$prefill_deep_slice_cache" \
  "$prefill_deep_metadata_json" \
  "$prefill_deep_runtime_profile_json" \
  "$prefill_deep_response_file" \
  "$prefill_deep_smoke_report" \
  "$prefill_deep_response_payload" \
  "$prefill_deep_smoke_summary" \
  "$prefill_deep_registration_summary" \
  "$prefill_deep_recovery_report" \
  "$prefill_deep_recovery_response_file" \
  "$prefill_deep_recovery_response_payload" \
  "$prefill_deep_recovery_smoke_report" \
  "$prefill_deep_recovery_smoke_summary" \
  "$prefill_deep_recovery_slice_cache"

extract_missing_kernels() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
for kernel_name in payload.get("missing_selected_canonical_kernels") or []:
    print(kernel_name)
PY
}

register_prefill_deep_capture() {
  local summary_path="$1"
  shift
  local cmd=(
    "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" register-deep-ncu
    --phase prefill
    --variant deep
    --report "$prefill_deep_report"
    --sections-resolved "$sections_resolved_json"
    --sections-unavailable "$sections_unavailable_json"
    --kernel-filter-regex "$kernel_name_regex"
    --kernel-config "$deep_kernel_config"
    --replay-mode kernel
    --cache-control none
    --graph-profiling "$graph_profiling"
    --predicted-match-count "$predicted_match_count"
    --platform-json "$ncu_capabilities_json"
    --response-file "$prefill_deep_response_file"
    --replay-mode-used "$replay_mode_used"
  )
  if [[ -n "$strict_failed_reason" ]]; then
    cmd+=(--strict-failed-reason "$strict_failed_reason")
  fi
  cmd+=("$@")
  "${cmd[@]}" > "$summary_path"
}

workflow_log \
  "Prefill deep capture uses the single canonical prefill_deep report; there is no decode-style representative iteration for prefill."
workflow_log "Capturing a standalone prefill runtime profile to pair with the deep Nsight Compute run."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" run-inference \
  --phase prefill \
  --max-generate-length 1 \
  --metadata-output "$prefill_deep_metadata_json" \
  --runtime-profile-output "$prefill_deep_runtime_profile_json"

workflow_log "Building deep response file from $deep_kernel_config"
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-deep-response-file \
  --variant deep \
  --kernel-config "$deep_kernel_config" \
  --capabilities "$ncu_capabilities_json" \
  --output "$prefill_deep_response_file" \
  > "$prefill_deep_response_payload"

predicted_match_count="$("$PYTHON_BIN" - "$prefill_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("predicted_kernel_match_count") or 0))
PY
)"
kernel_name_regex="$("$PYTHON_BIN" - "$prefill_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(payload.get("kernel_name_regex") or "")
PY
)"
sections_resolved_json="$("$PYTHON_BIN" - "$prefill_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(json.dumps(payload.get("sections_resolved") or []))
PY
)"
sections_unavailable_json="$("$PYTHON_BIN" - "$prefill_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(json.dumps(payload.get("sections_unavailable") or []))
PY
)"
IFS=$'\t' read -r selected_canonical_count known_raw_count predicted_launch_count < <("$PYTHON_BIN" - "$prefill_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(
    f"{int(payload.get('selected_canonical_kernel_count') or payload.get('predicted_kernel_match_count') or 0)}\t"
    f"{int(payload.get('known_raw_kernel_name_count') or 0)}\t"
    f"{int(payload.get('predicted_launch_match_count') or 0)}"
)
PY
)

if [[ -z "$kernel_name_regex" ]]; then
  workflow_log "Deep response file is missing kernel_name_regex; aborting."
  exit 1
fi

workflow_log "Resolved deep sections: $sections_resolved_json"
workflow_log "Unavailable deep sections: $sections_unavailable_json"
workflow_log "Prefill deep-kernel coverage: canonical=${selected_canonical_count}, raw_variants=${known_raw_count}, predicted_launches=${predicted_launch_count}"

prefill_inference_launcher="$REPORTS_DIR/prefill_deep_launcher.sh"
prefill_launcher_metadata_json="$REPORTS_DIR/prefill_deep_launcher_metadata.json"

"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" emit-inference-launch \
  --phase prefill \
  --max-generate-length 1 \
  --output "$prefill_launcher_metadata_json"

"$PYTHON_BIN" - "$prefill_launcher_metadata_json" "$prefill_inference_launcher" <<'PY'
import json
import pathlib
import shlex
import sys

metadata_path = pathlib.Path(sys.argv[1])
launcher_path = pathlib.Path(sys.argv[2])
payload = json.loads(metadata_path.read_text())
env_overrides = payload.get("env_overrides", {})
run_command = payload["run_command"]
cwd = payload.get("cwd")

lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
for key, value in sorted(env_overrides.items()):
    lines.append(f"export {key}={shlex.quote(str(value))}")
if cwd:
    lines.append(f"cd {shlex.quote(str(cwd))}")
lines.append("exec " + " ".join(shlex.quote(str(part)) for part in run_command))
launcher_path.write_text("\n".join(lines) + "\n")
launcher_path.chmod(0o755)
PY

workflow_log "Running one-kernel NVTX smoke test for prefill deep capture. This checks NVTX/range reachability only, not full kernel-filter coverage."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" nvtx-smoke-test \
  --nvtx-include "LLM_PREFILL/" \
  --kernel-name-regex "$kernel_name_regex" \
  --smoke-report "$prefill_deep_smoke_report" \
  --env-passthrough \
  -- "$prefill_inference_launcher" \
  > "$prefill_deep_smoke_summary"

smoke_match_count="$("$PYTHON_BIN" - "$prefill_deep_smoke_summary" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("matched_kernel_count") or 0))
PY
)"

if [[ "$smoke_match_count" -lt 1 ]]; then
  workflow_log "NVTX smoke test matched 0 kernels for LLM_PREFILL/. Aborting deep capture."
  workflow_log "Verify --nvtx-include and --kernel-name regex against the basic-set capture."
  exit 1
fi

workflow_log "NVTX smoke test matched ${smoke_match_count} kernel(s); reachability is confirmed, but full kernel-filter coverage is not."

graph_profiling="${DL_NCU_GRAPH_PROFILING:-node}"
replay_mode_used="kernel"
strict_failed_reason=""

workflow_log "Capturing deep Nsight Compute profile for prefill."
ncu \
  @"$prefill_deep_response_file" \
  --kernel-name-base demangled \
  --rename-kernels off \
  --kernel-name "regex:${kernel_name_regex}" \
  --target-processes all \
  --nvtx \
  --nvtx-include "LLM_PREFILL/" \
  --replay-mode kernel \
  --clock-control none \
  --graph-profiling "$graph_profiling" \
  --disable-extra-suffixes \
  --force-overwrite \
  -o "$prefill_deep_stem" \
  "$prefill_inference_launcher"

if [[ ! -f "$prefill_deep_report" ]]; then
  workflow_log "Expected deep Nsight Compute report was not produced: $prefill_deep_report"
  exit 1
fi

max_report_bytes="${DL_NCU_DEEP_MAX_REPORT_BYTES:-2147483648}"
report_size_bytes="$(stat -c '%s' "$prefill_deep_report")"
if [[ "$report_size_bytes" -gt "$max_report_bytes" ]]; then
  workflow_log "WARNING: prefill deep report exceeds DL_NCU_DEEP_MAX_REPORT_BYTES (${report_size_bytes} > ${max_report_bytes})."
fi

workflow_log "Registering prefill deep NCU capture into run_config.json."
register_prefill_deep_capture "$prefill_deep_registration_summary"

workflow_log "Building deep slice cache for $prefill_deep_report."
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-ncu-slice-cache \
  --report "$prefill_deep_report" \
  --variant deep \
  --capabilities "$ncu_capabilities_json" \
  --refresh \
  > /dev/null

mapfile -t missing_kernels < <(extract_missing_kernels "$prefill_deep_registration_summary")
if [[ "${#missing_kernels[@]}" -gt 0 ]]; then
  workflow_log \
    "Prefill main deep report missed ${#missing_kernels[@]} canonical kernel(s): ${missing_kernels[*]}"
  workflow_log "Building a targeted source-only recovery response file for the missing kernels."
  recovery_response_cmd=(
    "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-deep-response-file
    --variant deep
    --source-only
    --kernel-config "$deep_kernel_config"
    --capabilities "$ncu_capabilities_json"
    --output "$prefill_deep_recovery_response_file"
  )
  for kernel_name in "${missing_kernels[@]}"; do
    recovery_response_cmd+=(--canonical-kernel "$kernel_name")
  done
  "${recovery_response_cmd[@]}" > "$prefill_deep_recovery_response_payload"

  source_kernel_regex="$("$PYTHON_BIN" - "$prefill_deep_recovery_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(payload.get("kernel_name_regex") or "")
PY
)"
  IFS=$'\t' read -r source_selected_count source_raw_count source_launch_count < <("$PYTHON_BIN" - "$prefill_deep_recovery_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(
    f"{int(payload.get('selected_canonical_kernel_count') or payload.get('predicted_kernel_match_count') or 0)}\t"
    f"{int(payload.get('known_raw_kernel_name_count') or 0)}\t"
    f"{int(payload.get('predicted_launch_match_count') or 0)}"
)
PY
)
  workflow_log "Prefill recovery coverage: canonical=${source_selected_count}, raw_variants=${source_raw_count}, predicted_launches=${source_launch_count}"

  workflow_log "Running one-kernel NVTX smoke test for the prefill recovery pass."
  "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" nvtx-smoke-test \
    --nvtx-include "LLM_PREFILL/" \
    --kernel-name-regex "$source_kernel_regex" \
    --smoke-report "$prefill_deep_recovery_smoke_report" \
    --env-passthrough \
    -- "$prefill_inference_launcher" \
    > "$prefill_deep_recovery_smoke_summary"

  source_smoke_match="$("$PYTHON_BIN" - "$prefill_deep_recovery_smoke_summary" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("matched_kernel_count") or 0))
PY
)"

  if [[ "$source_smoke_match" -lt 1 ]]; then
    workflow_log "Prefill recovery smoke test matched 0 kernels; unresolved kernels remain: ${missing_kernels[*]}"
    exit 1
  fi

  workflow_log "Prefill recovery smoke matched ${source_smoke_match} kernel(s); capturing the recovery deep report."
  ncu \
    @"$prefill_deep_recovery_response_file" \
    --kernel-name-base demangled \
    --rename-kernels off \
    --kernel-name "regex:${source_kernel_regex}" \
    --target-processes all \
    --nvtx \
    --nvtx-include "LLM_PREFILL/" \
    --replay-mode kernel \
    --clock-control none \
    --graph-profiling "$graph_profiling" \
    --disable-extra-suffixes \
    --force-overwrite \
    -o "$prefill_deep_recovery_stem" \
    "$prefill_inference_launcher"

  if [[ ! -f "$prefill_deep_recovery_report" ]]; then
    workflow_log "Prefill recovery report was not produced; unresolved kernels remain: ${missing_kernels[*]}"
    exit 1
  fi

  workflow_log "Building deep slice cache for $prefill_deep_recovery_report."
  "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-ncu-slice-cache \
    --report "$prefill_deep_recovery_report" \
    --variant deep \
    --capabilities "$ncu_capabilities_json" \
    --refresh \
    > /dev/null

  workflow_log "Re-registering prefill deep capture with recovery coverage unioned in."
  register_prefill_deep_capture \
    "$prefill_deep_registration_summary" \
    --coverage-supplemental-report "$prefill_deep_recovery_report"

  mapfile -t remaining_missing_kernels < <(extract_missing_kernels "$prefill_deep_registration_summary")
  if [[ "${#remaining_missing_kernels[@]}" -gt 0 ]]; then
    workflow_log "Prefill deep capture still misses canonical kernels after recovery: ${remaining_missing_kernels[*]}"
    exit 1
  fi

  workflow_log "Prefill deep coverage is now complete after targeted recovery."
else
  workflow_log "Prefill main deep report already captured every selected canonical kernel."
fi

rm -f "$prefill_inference_launcher" "$prefill_launcher_metadata_json"

workflow_log "Saved prefill deep Nsight Compute report to $prefill_deep_report"
