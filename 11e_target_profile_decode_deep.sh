#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

require_python_env
ensure_workflow_dirs

decode_probe_metadata_json="$REPORTS_DIR/decode_ncu_probe_metadata.json"
ncu_capabilities_json="$REPORTS_DIR/ncu_capabilities.json"

if [[ ! -f "$decode_probe_metadata_json" ]]; then
  workflow_log "Decode probe metadata is missing: $decode_probe_metadata_json"
  workflow_log "Run bash 10_target_profile_decode.sh first."
  exit 1
fi

if [[ ! -f "$ncu_capabilities_json" ]]; then
  workflow_log "NCU capability snapshot is missing: $ncu_capabilities_json"
  workflow_log "Run bash 11a_ncu_preflight.sh first."
  exit 1
fi

decode_deep_iteration_plan_json="$REPORTS_DIR/decode_deep_iteration_plan.json"
decode_deep_include_early="${DL_NCU_DECODE_DEEP_INCLUDE_EARLY:-0}"

# Default to steady-state-only deep decode capture because NVFP4 application
# replay is very expensive. The representative iteration comes from the decode
# probe metadata (64 for the standard 128-token workload), and early decode is
# retained as an explicit opt-in for full/manual investigations.
"$PYTHON_BIN" - "$decode_probe_metadata_json" "$REPORTS_DIR" "$decode_deep_iteration_plan_json" <<'PY'
import json
import os
import pathlib
import re
import sys

from edge_llm_workflow import decode_iteration_phase_filter_from_selection

probe_metadata_path = pathlib.Path(sys.argv[1])
reports_dir = pathlib.Path(sys.argv[2])
plan_path = pathlib.Path(sys.argv[3])

payload = json.loads(probe_metadata_path.read_text())
selection = payload.get("decode_steady_state_iteration_selection") or {}
representative_iteration = selection.get("representative_iteration")
actual_output_token_count = (
    selection.get("actual_output_token_count")
    if selection.get("actual_output_token_count") is not None
    else payload.get("actual_output_token_count")
)

if representative_iteration is None:
    raise SystemExit("decode_ncu_probe_metadata.json is missing representative_iteration")

actual_output_token_count = int(actual_output_token_count) if actual_output_token_count is not None else 0
include_early = os.environ.get("DL_NCU_DECODE_DEEP_INCLUDE_EARLY", "0") == "1"

selected = []
seen = set()
representative_int = int(representative_iteration)

config_pattern = re.compile(r"^deep_kernel_config_decode_iter(\d+)\.json$")
configs_by_iter = {}
for entry in reports_dir.glob("deep_kernel_config_decode_iter*.json"):
    match = config_pattern.match(entry.name)
    if not match:
        continue
    configs_by_iter[int(match.group(1))] = entry

# Steady = representative iteration
steady_config = configs_by_iter.get(representative_int)
if steady_config is None:
    raise SystemExit(
        f"deep_kernel_config_decode_iter{representative_int:03d}.json is missing; "
        "rerun bash 11c_select_deep_kernels.sh"
    )
selected.append(
    {
        "iteration": representative_int,
        "role": "steady",
        "deep_kernel_config": str(steady_config),
        "nvtx_include": decode_iteration_phase_filter_from_selection(
            selection,
            representative_int,
            actual_output_token_count=actual_output_token_count,
        ),
    }
)
seen.add(representative_int)

if include_early and actual_output_token_count >= 8:
    early_iter = 4
    early_config = configs_by_iter.get(early_iter)
    if early_config is not None and early_iter not in seen:
        selected.insert(
            0,
            {
                "iteration": early_iter,
                "role": "early",
                "deep_kernel_config": str(early_config),
                "nvtx_include": decode_iteration_phase_filter_from_selection(
                    selection,
                    early_iter,
                    actual_output_token_count=actual_output_token_count,
                ),
            },
        )
        seen.add(early_iter)

for entry in selected:
    nvtx_include = entry.get("nvtx_include") or ""
    if not nvtx_include:
        raise SystemExit(
            f"NVTX include filter is empty for iteration {entry['iteration']}; "
            "decode probe metadata is incomplete."
        )

plan_path.write_text(
    json.dumps(
        {
            "actual_output_token_count": actual_output_token_count,
            "include_early": include_early,
            "representative_iteration": representative_int,
            "iterations": selected,
        },
        indent=2,
    )
    + "\n"
)
PY

mapfile -t plan_lines < <("$PYTHON_BIN" - "$decode_deep_iteration_plan_json" <<'PY'
import json, pathlib, sys
plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
for entry in plan.get("iterations", []):
    print(f"{entry['iteration']}\t{entry['role']}\t{entry['deep_kernel_config']}\t{entry['nvtx_include']}")
PY
)

if [[ "${#plan_lines[@]}" -eq 0 ]]; then
  workflow_log "No deep capture iterations resolved from $decode_probe_metadata_json"
  exit 1
fi

if [[ "$decode_deep_include_early" == "1" ]]; then
  workflow_log \
    "Deep decode capture policy: steady+early opt-in enabled via DL_NCU_DECODE_DEEP_INCLUDE_EARLY=1."
else
  workflow_log \
    "Deep decode capture policy: steady-only default; set DL_NCU_DECODE_DEEP_INCLUDE_EARLY=1 to include early decode."
fi

decode_launcher_metadata_json="$REPORTS_DIR/decode_deep_launcher_metadata.json"
decode_launcher_script="$REPORTS_DIR/decode_deep_launcher.sh"

"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" emit-inference-launch \
  --phase decode \
  --max-generate-length 128 \
  --output "$decode_launcher_metadata_json"

"$PYTHON_BIN" - "$decode_launcher_metadata_json" "$decode_launcher_script" <<'PY'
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

graph_profiling="${DL_NCU_GRAPH_PROFILING:-node}"
max_report_bytes="${DL_NCU_DEEP_MAX_REPORT_BYTES:-2147483648}"
decode_replay_mode="${DL_NCU_DECODE_REPLAY_MODE:-kernel}"
case "$decode_replay_mode" in
  kernel|application) ;;
  *)
    workflow_log "DL_NCU_DECODE_REPLAY_MODE must be 'kernel' or 'application' (got: $decode_replay_mode)."
    exit 1
    ;;
esac

# App-replay-only knobs; consumed inside the application branch below.
app_replay_primary="${DL_NCU_APP_REPLAY_MODE_PRIMARY:-strict}"
app_replay_progress_poll_seconds="${DL_NCU_APP_REPLAY_PROGRESS_POLL_SECONDS:-15}"
app_replay_stall_seconds="${DL_NCU_APP_REPLAY_STALL_SECONDS:-180}"
app_replay_kill_grace_seconds="${DL_NCU_APP_REPLAY_KILL_GRACE_SECONDS:-10}"

kill_ncu_process_group() {
  local leader_pid="${1:-}"
  if [[ -z "$leader_pid" ]]; then
    return 0
  fi
  kill -TERM -- "-$leader_pid" 2>/dev/null || true
  sleep "$app_replay_kill_grace_seconds"
  kill -KILL -- "-$leader_pid" 2>/dev/null || true
  wait "$leader_pid" 2>/dev/null || true
}

run_ncu_capture_with_watchdog() {
  local log_path="$1"
  local replay_mode_label="$2"
  shift 2

  : > "$log_path"
  set +e
  setsid "$@" >"$log_path" 2>&1 &
  local runner_pid=$!
  set -e

  local last_size=-1
  local last_progress_epoch
  last_progress_epoch="$(date +%s)"

  while kill -0 "$runner_pid" 2>/dev/null; do
    sleep "$app_replay_progress_poll_seconds"
    local current_size=0
    if [[ -f "$log_path" ]]; then
      current_size="$(stat -c '%s' "$log_path" 2>/dev/null || echo 0)"
    fi
    if (( current_size > last_size )); then
      last_size="$current_size"
      last_progress_epoch="$(date +%s)"
      continue
    fi
    if (( $(date +%s) - last_progress_epoch >= app_replay_stall_seconds )); then
      workflow_log "NCU ${replay_mode_label} replay made no log progress for ${app_replay_stall_seconds}s; treating it as stuck."
      if [[ -f "$log_path" ]]; then
        while IFS= read -r line; do
          workflow_log "[${replay_mode_label}] ${line}"
        done < <(tail -n 5 "$log_path")
      fi
      kill_ncu_process_group "$runner_pid"
      return 124
    fi
  done

  set +e
  wait "$runner_pid"
  local run_status=$?
  set -e
  return "$run_status"
}

extract_missing_kernels() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
for kernel_name in payload.get("missing_selected_canonical_kernels") or []:
    print(kernel_name)
PY
}

register_decode_deep_capture() {
  local summary_path="$1"
  shift
  local cmd=(
    "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" register-deep-ncu
    --phase decode
    --iteration "$iteration"
    --variant deep
    --report "$decode_deep_report"
    --sections-resolved "$sections_resolved_json"
    --sections-unavailable "$sections_unavailable_json"
    --kernel-filter-regex "$kernel_name_regex"
    --kernel-config "$deep_kernel_config"
    --replay-mode "$decode_replay_mode"
    --cache-control none
    --graph-profiling "$graph_profiling"
    --predicted-match-count "$predicted_match_count"
    --platform-json "$ncu_capabilities_json"
    --response-file "$decode_deep_response_file"
    --replay-mode-used "$replay_mode_used"
  )
  if [[ -n "$strict_failed_reason" ]]; then
    cmd+=(--strict-failed-reason "$strict_failed_reason")
  fi
  cmd+=("$@")
  "${cmd[@]}" > "$summary_path"
}

for line in "${plan_lines[@]}"; do
  IFS=$'\t' read -r iteration role deep_kernel_config nvtx_include <<<"$line"
  # NCU NVTX include needs trailing '/' to match kernels within the push/pop range.
  [[ "$nvtx_include" != */ ]] && nvtx_include="${nvtx_include}/"
  iteration_padded="$(printf "%03d" "$iteration")"
  decode_deep_stem="$REPORTS_DIR/decode_iter${iteration_padded}_deep"
  decode_deep_report="${decode_deep_stem}.ncu-rep"
  decode_deep_response_file="$REPORTS_DIR/decode_iter${iteration_padded}_deep_ncu_args.txt"
  decode_deep_response_payload="$REPORTS_DIR/decode_iter${iteration_padded}_deep_response_summary.json"
  decode_deep_smoke_report="$REPORTS_DIR/decode_iter${iteration_padded}_deep_smoke.ncu-rep"
  decode_deep_smoke_summary="$REPORTS_DIR/decode_iter${iteration_padded}_deep_smoke_summary.json"
  decode_deep_metadata_json="$REPORTS_DIR/decode_iter${iteration_padded}_deep_ncu_run_metadata.json"
  decode_deep_slice_cache="${decode_deep_stem}.ncu-slice.json"
  decode_deep_registration_summary="$REPORTS_DIR/decode_iter${iteration_padded}_deep_registration_summary.json"
  decode_deep_recovery_stem="$REPORTS_DIR/decode_iter${iteration_padded}_deep_recovery"
  decode_deep_recovery_report="${decode_deep_recovery_stem}.ncu-rep"
  decode_deep_recovery_response_file="$REPORTS_DIR/decode_iter${iteration_padded}_deep_recovery_ncu_args.txt"
  decode_deep_recovery_response_payload="$REPORTS_DIR/decode_iter${iteration_padded}_deep_recovery_response_summary.json"
  decode_deep_recovery_smoke_report="$REPORTS_DIR/decode_iter${iteration_padded}_deep_recovery_smoke.ncu-rep"
  decode_deep_recovery_smoke_summary="$REPORTS_DIR/decode_iter${iteration_padded}_deep_recovery_smoke_summary.json"
  decode_deep_recovery_slice_cache="${decode_deep_recovery_stem}.ncu-slice.json"

  rm -f \
    "$decode_deep_report" \
    "$decode_deep_response_file" \
    "$decode_deep_response_payload" \
    "$decode_deep_smoke_report" \
    "$decode_deep_smoke_summary" \
    "$decode_deep_metadata_json" \
    "$decode_deep_slice_cache" \
    "$decode_deep_registration_summary" \
    "$decode_deep_recovery_report" \
    "$decode_deep_recovery_response_file" \
    "$decode_deep_recovery_response_payload" \
    "$decode_deep_recovery_smoke_report" \
    "$decode_deep_recovery_smoke_summary" \
    "$decode_deep_recovery_slice_cache"

  workflow_log "Building deep response file for decode iteration ${iteration} (${role}) from $deep_kernel_config"
  "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-deep-response-file \
    --variant deep \
    --kernel-config "$deep_kernel_config" \
    --capabilities "$ncu_capabilities_json" \
    --output "$decode_deep_response_file" \
    > "$decode_deep_response_payload"

  predicted_match_count="$("$PYTHON_BIN" - "$decode_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("predicted_kernel_match_count") or 0))
PY
)"
  kernel_name_regex="$("$PYTHON_BIN" - "$decode_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(payload.get("kernel_name_regex") or "")
PY
)"
  sections_resolved_json="$("$PYTHON_BIN" - "$decode_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(json.dumps(payload.get("sections_resolved") or []))
PY
)"
  sections_unavailable_json="$("$PYTHON_BIN" - "$decode_deep_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(json.dumps(payload.get("sections_unavailable") or []))
PY
)"
  IFS=$'\t' read -r selected_canonical_count known_raw_count predicted_launch_count < <("$PYTHON_BIN" - "$decode_deep_response_payload" <<'PY'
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
    workflow_log "Decode iteration ${iteration} response file is missing kernel_name_regex; aborting."
    exit 1
  fi

  workflow_log "Iter ${iteration} resolved sections: $sections_resolved_json"
  workflow_log "Iter ${iteration} unavailable sections: $sections_unavailable_json"
  workflow_log "Iter ${iteration} deep-kernel coverage: canonical=${selected_canonical_count}, raw_variants=${known_raw_count}, predicted_launches=${predicted_launch_count}"
  workflow_log "Iter ${iteration} NVTX include: $nvtx_include"

  workflow_log "Running one-kernel NVTX smoke test for decode iteration ${iteration}. This checks NVTX/range reachability only, not full kernel-filter coverage."
  "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" nvtx-smoke-test \
    --nvtx-include "$nvtx_include" \
    --kernel-name-regex "$kernel_name_regex" \
    --smoke-report "$decode_deep_smoke_report" \
    --env-passthrough \
    -- "$decode_launcher_script" \
    > "$decode_deep_smoke_summary"

  smoke_match_count="$("$PYTHON_BIN" - "$decode_deep_smoke_summary" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("matched_kernel_count") or 0))
PY
)"

  if [[ "$smoke_match_count" -lt 1 ]]; then
    workflow_log "NVTX smoke test for decode iteration ${iteration} matched 0 kernels. Aborting."
    workflow_log "Verify NVTX include '$nvtx_include' and the kernel-name regex."
    exit 1
  fi

  workflow_log "Iter ${iteration} NVTX smoke test matched ${smoke_match_count} kernel(s); reachability is confirmed, but full kernel-filter coverage is not."

  replay_mode_used=""
  strict_failed_reason=""

  if [[ "$decode_replay_mode" == "kernel" ]]; then
    replay_mode_used="kernel"
    workflow_log "Capturing deep decode profile for iteration ${iteration} with --replay-mode kernel."
    ncu \
      @"$decode_deep_response_file" \
      --kernel-name-base demangled \
      --rename-kernels off \
      --kernel-name "regex:${kernel_name_regex}" \
      --target-processes all \
      --nvtx \
      --nvtx-include "$nvtx_include" \
      --replay-mode kernel \
      --clock-control none \
      --graph-profiling "$graph_profiling" \
      --check-exit-code 0 \
      --disable-extra-suffixes \
      --force-overwrite \
      -o "$decode_deep_stem" \
      "$decode_launcher_script"

    if [[ ! -f "$decode_deep_report" ]]; then
      workflow_log "Kernel-replay deep capture failed for iteration ${iteration}: $decode_deep_report not produced."
      exit 1
    fi
  else
    replay_mode_used="$app_replay_primary"
    decode_deep_strict_log="$REPORTS_DIR/decode_iter${iteration_padded}_deep_strict.log"
    decode_deep_balanced_log="$REPORTS_DIR/decode_iter${iteration_padded}_deep_balanced.log"
    rm -f "$decode_deep_strict_log"
    rm -f "$decode_deep_balanced_log"

    workflow_log "Capturing deep decode profile for iteration ${iteration} with --replay-mode application --app-replay-mode ${app_replay_primary}."
    set +e
    run_ncu_capture_with_watchdog "$decode_deep_strict_log" "$app_replay_primary" \
      ncu \
      @"$decode_deep_response_file" \
      --kernel-name-base demangled \
      --rename-kernels off \
      --kernel-name "regex:${kernel_name_regex}" \
      --target-processes all \
      --nvtx \
      --nvtx-include "$nvtx_include" \
      --replay-mode application \
      --app-replay-match grid \
      --app-replay-mode "$app_replay_primary" \
      --clock-control none \
      --graph-profiling "$graph_profiling" \
      --check-exit-code 0 \
      --disable-extra-suffixes \
      --force-overwrite \
      -o "$decode_deep_stem" \
      "$decode_launcher_script"
    ncu_status="$?"
    set -e

    if [[ "$ncu_status" -ne 0 && -f "$decode_deep_report" ]]; then
      workflow_log "Strict app-replay returned status=${ncu_status} but produced $decode_deep_report; proceeding with the captured report."
      ncu_status=0
    fi

    if [[ ! -f "$decode_deep_report" ]]; then
      if [[ "$app_replay_primary" == "strict" ]]; then
        workflow_log "Strict app-replay failed (status=${ncu_status}); retrying iteration ${iteration} with --app-replay-mode balanced."
        strict_failed_reason="$(tail -n 20 "$decode_deep_strict_log" | tr -d '\r' | tr '\n' ' ' | sed 's/  */ /g')"
        if [[ "$ncu_status" -eq 124 ]]; then
          strict_failed_reason="strict replay watchdog timeout after ${app_replay_stall_seconds}s without log growth. ${strict_failed_reason}"
        fi
        replay_mode_used="balanced"
        rm -f "$decode_deep_report"
        set +e
        run_ncu_capture_with_watchdog "$decode_deep_balanced_log" "balanced" \
          ncu \
          @"$decode_deep_response_file" \
          --kernel-name-base demangled \
          --rename-kernels off \
          --kernel-name "regex:${kernel_name_regex}" \
          --target-processes all \
          --nvtx \
          --nvtx-include "$nvtx_include" \
          --replay-mode application \
          --app-replay-match grid \
          --app-replay-mode balanced \
          --clock-control none \
          --graph-profiling "$graph_profiling" \
          --check-exit-code 0 \
          --disable-extra-suffixes \
          --force-overwrite \
          -o "$decode_deep_stem" \
          "$decode_launcher_script"
        balanced_status="$?"
        set -e
        if [[ "$balanced_status" -ne 0 && -f "$decode_deep_report" ]]; then
          workflow_log "Balanced app-replay returned status=${balanced_status} but produced $decode_deep_report; proceeding with the captured report."
          balanced_status=0
        fi
        if [[ ! -f "$decode_deep_report" ]]; then
          workflow_log "Balanced deep capture failed for iteration ${iteration}."
          exit 1
        fi
      else
        workflow_log "Deep capture failed (status=${ncu_status}) for iteration ${iteration} and primary replay mode is not 'strict'."
        exit 1
      fi
    fi
  fi

  if [[ ! -f "$decode_deep_report" ]]; then
    workflow_log "Expected deep decode report was not produced: $decode_deep_report"
    exit 1
  fi

  report_size_bytes="$(stat -c '%s' "$decode_deep_report")"
  if [[ "$report_size_bytes" -gt "$max_report_bytes" ]]; then
    workflow_log "WARNING: decode iter ${iteration} deep report exceeds DL_NCU_DEEP_MAX_REPORT_BYTES (${report_size_bytes} > ${max_report_bytes})."
  fi

  workflow_log "Registering deep decode NCU capture for iteration ${iteration}."
  register_decode_deep_capture "$decode_deep_registration_summary"

  workflow_log "Building deep slice cache for $decode_deep_report."
  "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-ncu-slice-cache \
    --report "$decode_deep_report" \
    --variant deep \
    --capabilities "$ncu_capabilities_json" \
    --refresh \
    > /dev/null

  mapfile -t missing_kernels < <(extract_missing_kernels "$decode_deep_registration_summary")
  if [[ "${#missing_kernels[@]}" -gt 0 ]]; then
    workflow_log \
      "Decode iter ${iteration} main deep report missed ${#missing_kernels[@]} canonical kernel(s): ${missing_kernels[*]}"
    workflow_log "Building a targeted source-only recovery response file for decode iteration ${iteration}."
    recovery_response_cmd=(
      "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-deep-response-file
      --variant deep
      --source-only
      --kernel-config "$deep_kernel_config"
      --capabilities "$ncu_capabilities_json"
      --output "$decode_deep_recovery_response_file"
    )
    for kernel_name in "${missing_kernels[@]}"; do
      recovery_response_cmd+=(--canonical-kernel "$kernel_name")
    done
    "${recovery_response_cmd[@]}" > "$decode_deep_recovery_response_payload"

    source_kernel_regex="$("$PYTHON_BIN" - "$decode_deep_recovery_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(payload.get("kernel_name_regex") or "")
PY
)"
    IFS=$'\t' read -r source_selected_count source_raw_count source_launch_count < <("$PYTHON_BIN" - "$decode_deep_recovery_response_payload" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(
    f"{int(payload.get('selected_canonical_kernel_count') or payload.get('predicted_kernel_match_count') or 0)}\t"
    f"{int(payload.get('known_raw_kernel_name_count') or 0)}\t"
    f"{int(payload.get('predicted_launch_match_count') or 0)}"
)
PY
)
    workflow_log "Decode iter ${iteration} recovery coverage: canonical=${source_selected_count}, raw_variants=${source_raw_count}, predicted_launches=${source_launch_count}"

    workflow_log "Running one-kernel NVTX smoke test for decode iteration ${iteration} recovery."
    "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" nvtx-smoke-test \
      --nvtx-include "$nvtx_include" \
      --kernel-name-regex "$source_kernel_regex" \
      --smoke-report "$decode_deep_recovery_smoke_report" \
      --env-passthrough \
      -- "$decode_launcher_script" \
      > "$decode_deep_recovery_smoke_summary"

    source_smoke_match="$("$PYTHON_BIN" - "$decode_deep_recovery_smoke_summary" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(int(payload.get("matched_kernel_count") or 0))
PY
)"

    if [[ "$source_smoke_match" -lt 1 ]]; then
      workflow_log "Decode iter ${iteration} recovery smoke matched 0 kernels; unresolved kernels remain: ${missing_kernels[*]}"
      exit 1
    fi

    workflow_log "Decode iter ${iteration} recovery smoke matched ${source_smoke_match} kernel(s); capturing the recovery deep report."
    ncu \
      @"$decode_deep_recovery_response_file" \
      --kernel-name-base demangled \
      --rename-kernels off \
      --kernel-name "regex:${source_kernel_regex}" \
      --target-processes all \
      --nvtx \
      --nvtx-include "$nvtx_include" \
      --replay-mode kernel \
      --clock-control none \
      --graph-profiling "$graph_profiling" \
      --check-exit-code 0 \
      --disable-extra-suffixes \
      --force-overwrite \
      -o "$decode_deep_recovery_stem" \
      "$decode_launcher_script"

    if [[ ! -f "$decode_deep_recovery_report" ]]; then
      workflow_log "Decode iter ${iteration} recovery report was not produced; unresolved kernels remain: ${missing_kernels[*]}"
      exit 1
    fi

    workflow_log "Building deep slice cache for $decode_deep_recovery_report."
    "$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" build-ncu-slice-cache \
      --report "$decode_deep_recovery_report" \
      --variant deep \
      --capabilities "$ncu_capabilities_json" \
      --refresh \
      > /dev/null

    workflow_log "Re-registering deep decode capture for iteration ${iteration} with recovery coverage unioned in."
    register_decode_deep_capture \
      "$decode_deep_registration_summary" \
      --coverage-supplemental-report "$decode_deep_recovery_report"

    mapfile -t remaining_missing_kernels < <(extract_missing_kernels "$decode_deep_registration_summary")
    if [[ "${#remaining_missing_kernels[@]}" -gt 0 ]]; then
      workflow_log "Decode iter ${iteration} still misses canonical kernels after recovery: ${remaining_missing_kernels[*]}"
      exit 1
    fi

    workflow_log "Decode iter ${iteration} deep coverage is now complete after targeted recovery."
  else
    workflow_log "Decode iter ${iteration} main deep report already captured every selected canonical kernel."
  fi
done

rm -f "$decode_launcher_script" "$decode_launcher_metadata_json"

workflow_log "Saved deep decode Nsight Compute reports under $REPORTS_DIR (plan: $decode_deep_iteration_plan_json)."
