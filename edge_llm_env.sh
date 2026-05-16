#!/usr/bin/env bash

# Shared environment for the TensorRT Edge-LLM profiling workflow.
# This file is sourced by both the explicit host/target wrappers and the
# deprecated numbered compatibility entrypoints.

set -euo pipefail

readonly WORKFLOW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DEFAULT_DL_ENV_ROOT="/home/shared/venvs/trtllm-openvla"
readonly FALLBACK_DL_ENV_ROOT="/home/shared/backup/venvs/trtllm-openvla"

function resolve_dl_env_root() {
  local explicit_root="${DL_ENV_ROOT:-}"
  if [[ -n "$explicit_root" ]]; then
    printf '%s\n' "$explicit_root"
    return 0
  fi

  if [[ -x "$DEFAULT_DL_ENV_ROOT/bin/python" ]]; then
    printf '%s\n' "$DEFAULT_DL_ENV_ROOT"
    return 0
  fi

  if [[ -x "$FALLBACK_DL_ENV_ROOT/bin/python" ]]; then
    printf '%s\n' "$FALLBACK_DL_ENV_ROOT"
    return 0
  fi

  printf '%s\n' "$DEFAULT_DL_ENV_ROOT"
}

readonly DL_ENV_ROOT="$(resolve_dl_env_root)"

readonly PYTHON_BIN="$DL_ENV_ROOT/bin/python"
readonly PIP_BIN="$DL_ENV_ROOT/bin/pip"

readonly ARTIFACTS_DIR="$WORKFLOW_ROOT/artifacts"
readonly CACHE_DIR="$ARTIFACTS_DIR/cache"
readonly ACTIVE_PRECISION_STATE_JSON="$ARTIFACTS_DIR/active_precision.json"

function resolve_active_precision() {
  local precision="fp16"

  if [[ -f "$ACTIVE_PRECISION_STATE_JSON" ]]; then
    local extracted
    extracted="$(
      sed -n 's/.*"active_precision"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
        "$ACTIVE_PRECISION_STATE_JSON" \
        | head -n 1
    )"
    if [[ "$extracted" == "fp16" || "$extracted" == "nvfp4" || "$extracted" == "fp8" ]]; then
      precision="$extracted"
    fi
  fi

  printf '%s\n' "$precision"
}

readonly ACTIVE_PRECISION="$(resolve_active_precision)"
readonly PRECISION_ARTIFACTS_DIR="$WORKFLOW_ROOT/${ACTIVE_PRECISION}-artifacts"
readonly EXPORT_DIR="$PRECISION_ARTIFACTS_DIR/export"
readonly EXPORT_BUNDLE_DIR="$PRECISION_ARTIFACTS_DIR/export_bundle"
readonly RUNTIME_DIR="$PRECISION_ARTIFACTS_DIR/runtime"
readonly INPUTS_DIR="$RUNTIME_DIR/inputs"
readonly REPORTS_DIR="$PRECISION_ARTIFACTS_DIR/reports"
readonly RUN_CONFIG_JSON="$PRECISION_ARTIFACTS_DIR/run_config.json"

readonly EDGE_LLM_REPO_DIR="${TENSORRT_EDGE_LLM_ROOT:-${EDGE_LLM_REPO_DIR:-$HOME/TensorRT-Edge-LLM}}"

export HF_HOME="${HF_HOME:-$CACHE_DIR/hf}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$CACHE_DIR/hf/hub}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_DIR/xdg}"
export ACTIVE_PRECISION
export PYTHONPATH="$WORKFLOW_ROOT${PYTHONPATH:+:$PYTHONPATH}"

DL_NCU_DEEP_TOP_N_PER_FAMILY="${DL_NCU_DEEP_TOP_N_PER_FAMILY:-2}"
DL_NCU_DEEP_TOP_N_SHIFT="${DL_NCU_DEEP_TOP_N_SHIFT:-5}"
DL_NCU_DEEP_SOURCE_N="${DL_NCU_DEEP_SOURCE_N:-2}"
DL_NCU_CACHE_VALIDATION_MAX_KERNELS="${DL_NCU_CACHE_VALIDATION_MAX_KERNELS:-4}"
DL_NCU_DEEP_MAX_KERNELS_PER_RUN="${DL_NCU_DEEP_MAX_KERNELS_PER_RUN:-64}"
DL_NCU_GRAPH_PROFILING="${DL_NCU_GRAPH_PROFILING:-node}"
DL_NCU_APP_REPLAY_MODE_PRIMARY="${DL_NCU_APP_REPLAY_MODE_PRIMARY:-strict}"
DL_NCU_DECODE_REPLAY_MODE="${DL_NCU_DECODE_REPLAY_MODE:-kernel}"
DL_NCU_DEEP_MAX_REPORT_BYTES="${DL_NCU_DEEP_MAX_REPORT_BYTES:-2147483648}"
DL_NCU_DEEP_MAX_KERNEL_RUNTIME_S="${DL_NCU_DEEP_MAX_KERNEL_RUNTIME_S:-60}"

function first_existing_dir() {
  local candidate
  for candidate in "$@"; do
    if [[ -d "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  return 1
}

function first_existing_file() {
  local candidate
  for candidate in "$@"; do
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  return 1
}

if [[ -d "$DL_ENV_ROOT/bin" && ":$PATH:" != *":$DL_ENV_ROOT/bin:"* ]]; then
  export PATH="$DL_ENV_ROOT/bin:$PATH"
fi

readonly CUDA_ROOT="$(
  first_existing_dir \
    /usr/local/cuda \
    /usr/local/cuda-13.0 \
    /usr/local/cuda-13 \
    /usr/local/cuda-12.8 \
  || true
)"

for cuda_bin_dir in /usr/local/cuda/bin /usr/local/cuda-13/bin /usr/local/cuda-13.0/bin /usr/local/cuda-12.8/bin; do
  if [[ -d "$cuda_bin_dir" && ":$PATH:" != *":$cuda_bin_dir:"* ]]; then
    export PATH="$cuda_bin_dir:$PATH"
  fi
done

for cuda_lib_dir in /usr/local/cuda/lib64 /usr/local/cuda-13/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda-12.8/lib64; do
  if [[ -d "$cuda_lib_dir" && ":${LD_LIBRARY_PATH:-}:" != *":$cuda_lib_dir:"* ]]; then
    export LD_LIBRARY_PATH="$cuda_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done

if [[ -n "${CUDA_ROOT:-}" ]]; then
  export CUDA_HOME="${CUDA_HOME:-$CUDA_ROOT}"
fi

readonly SYSTEM_PTXAS="$(
  first_existing_file \
    /usr/local/cuda-13.0/bin/ptxas \
    /usr/local/cuda/bin/ptxas \
    /usr/local/cuda-13/bin/ptxas \
    /usr/local/cuda-12.8/bin/ptxas \
  || true
)"

if [[ -n "${SYSTEM_PTXAS:-}" ]]; then
  # Triton's bundled Blackwell ptxas can lag new Jetson architectures; prefer the
  # system CUDA assembler when it is available so Thor codegen can target sm_110a.
  export TRITON_PTXAS_BLACKWELL_PATH="${TRITON_PTXAS_BLACKWELL_PATH:-$SYSTEM_PTXAS}"
  export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-$SYSTEM_PTXAS}"
fi

function workflow_log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

function run_pip() {
  "$PYTHON_BIN" -m pip "$@"
}

function python_env_is_python312() {
  local python_bin="${1:-$PYTHON_BIN}"

  "$python_bin" - <<'PY' >/dev/null 2>&1
import sys

raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)
PY
}

function pip_module_is_usable() {
  local python_bin="${1:-$PYTHON_BIN}"
  "$python_bin" -m pip --version >/dev/null 2>&1
}

function env_has_required_binaries() {
  local env_root="${1:-$DL_ENV_ROOT}"
  [[ -x "$env_root/bin/python" ]] && pip_module_is_usable "$env_root/bin/python"
}

function env_is_usable() {
  local env_root="${1:-$DL_ENV_ROOT}"

  if ! env_has_required_binaries "$env_root"; then
    return 1
  fi

  python_env_is_python312 "$env_root/bin/python"
}

function fail_selected_python_env() {
  workflow_log "$1"
  workflow_log "Default workflow Python environment: $DEFAULT_DL_ENV_ROOT"
  workflow_log "Override with DL_ENV_ROOT if you need a different prepared Python 3.12 environment."
  return 1
}

function ensure_selected_python_env() {
  local env_root="$DL_ENV_ROOT"

  if [[ ! -d "$env_root" ]]; then
    fail_selected_python_env "Workflow Python environment directory does not exist: $env_root"
    return 1
  fi

  if ! env_has_required_binaries "$env_root"; then
    fail_selected_python_env \
      "Workflow Python environment at $env_root is missing a usable python executable or pip module."
    return 1
  fi

  if ! env_is_usable "$env_root"; then
    fail_selected_python_env "Workflow Python environment at $env_root is not a usable Python 3.12 environment."
    return 1
  fi

  workflow_log "Using workflow Python environment at $env_root."
}

function python_requirement_satisfied() {
  local requirement_spec="${1:?requirement spec is required}"
  "$PYTHON_BIN" - "$requirement_spec" <<'PY' >/dev/null 2>&1
import sys
from importlib import metadata
from pip._vendor.packaging.requirements import Requirement

requirement = Requirement(sys.argv[1])
try:
    installed = metadata.version(requirement.name)
except metadata.PackageNotFoundError:
    raise SystemExit(1)

if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
    raise SystemExit(1)
PY
}

function python_module_importable() {
  local module_name="${1:?module name is required}"
  "$PYTHON_BIN" - "$module_name" <<'PY' >/dev/null 2>&1
import sys

__import__(sys.argv[1])
PY
}

function ensure_vscode_settings() {
  mkdir -p "$WORKFLOW_ROOT/.vscode"

  VSCODE_SETTINGS_PATH="$WORKFLOW_ROOT/.vscode/settings.json" \
  VSCODE_INTERPRETER_PATH="$PYTHON_BIN" \
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json
import os
import sys

settings_path = Path(os.environ["VSCODE_SETTINGS_PATH"])
interpreter_path = os.environ["VSCODE_INTERPRETER_PATH"]

if settings_path.exists():
    try:
        settings = json.loads(settings_path.read_text())
    except json.JSONDecodeError as exc:
        print(f"{settings_path} is not valid JSON: {exc}", file=sys.stderr)
        raise SystemExit(1)
else:
    settings = {}

if not isinstance(settings, dict):
    print(f"{settings_path} must contain a JSON object.", file=sys.stderr)
    raise SystemExit(1)

settings["python.defaultInterpreterPath"] = interpreter_path
settings_path.write_text(json.dumps(settings, indent=4) + "\n")
PY

  workflow_log "Updated VS Code interpreter setting at $WORKFLOW_ROOT/.vscode/settings.json."
}

function require_python_env() {
  if [[ ! -x "$PYTHON_BIN" ]]; then
    workflow_log "Expected Python interpreter not found at $PYTHON_BIN"
    exit 1
  fi

  if ! pip_module_is_usable "$PYTHON_BIN"; then
    workflow_log "Expected a usable pip module for $PYTHON_BIN"
    exit 1
  fi

  if ! python_env_is_python312 "$PYTHON_BIN"; then
    workflow_log "Expected Python 3.12 interpreter at $PYTHON_BIN"
    exit 1
  fi
}

function ensure_workflow_dirs() {
  mkdir -p \
    "$ARTIFACTS_DIR" \
    "$CACHE_DIR" \
    "$PRECISION_ARTIFACTS_DIR" \
    "$EXPORT_DIR" \
    "$EXPORT_BUNDLE_DIR" \
    "$RUNTIME_DIR" \
    "$INPUTS_DIR" \
    "$REPORTS_DIR"
  mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$XDG_CACHE_HOME"
}
