#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/edge_llm_env.sh"

ensure_selected_python_env
require_python_env
ensure_workflow_dirs
ensure_vscode_settings

workflow_log "Verifying host-side Python environment for the TensorRT Edge-LLM export workflow."

host_requirements=(
  'numpy<2'
  'pandas>=2.1,<2.2'
  'huggingface_hub==0.36.2'
  'transformers==4.56.0'
  'datasets==3.1.0'
  'nvidia-modelopt==0.37.0'
  'peft==0.19.1'
  'onnx==1.19.1'
  'onnx-graphsurgeon>=0.5.2'
  'sentencepiece==0.2.1'
  'PyYAML==6.0.3'
)

preflight_status=0
preflight_output=""
if preflight_output="$("$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" host-preflight "$@" 2>&1)"; then
  printf '%s\n' "$preflight_output"
  exit 0
else
  preflight_status=$?
fi

printf '%s\n' "$preflight_output"

missing_requirements=()
for requirement_spec in "${host_requirements[@]}"; do
  if ! python_requirement_satisfied "$requirement_spec"; then
    missing_requirements+=("$requirement_spec")
  fi
done

need_export_tools_install=0
if ! command -v tensorrt-edgellm-export-llm >/dev/null 2>&1; then
  need_export_tools_install=1
fi

need_quantize_tools_install=0
if [[ "$ACTIVE_PRECISION" == "nvfp4" || "$ACTIVE_PRECISION" == "fp8" ]] \
   && ! command -v tensorrt-edgellm-quantize-llm >/dev/null 2>&1; then
  need_quantize_tools_install=1
fi

if [[ "${#missing_requirements[@]}" -eq 0 && "$need_export_tools_install" -eq 0 && "$need_quantize_tools_install" -eq 0 ]]; then
  workflow_log "Host preflight failed, but no auto-installable Python dependencies or export tools are missing in $DL_ENV_ROOT."
  exit "$preflight_status"
fi

workflow_log "Installing only the missing host-side Python dependencies and export tools into $DL_ENV_ROOT."
run_pip install --upgrade pip 'setuptools<80' 'wheel<=0.45.1'

if [[ "${#missing_requirements[@]}" -gt 0 ]]; then
  workflow_log "Installing missing host Python packages: ${missing_requirements[*]}"
  run_pip install --upgrade "${missing_requirements[@]}"
fi

if [[ "$need_export_tools_install" -eq 1 || "$need_quantize_tools_install" -eq 1 ]]; then
  if [[ -d "$EDGE_LLM_REPO_DIR" ]]; then
    workflow_log "Installing TensorRT Edge-LLM export tools from $EDGE_LLM_REPO_DIR."
    run_pip install --upgrade --no-deps -e "$EDGE_LLM_REPO_DIR"
  else
    workflow_log "TensorRT Edge-LLM repo not found at $EDGE_LLM_REPO_DIR, so missing export tools cannot be installed automatically."
    exit "$preflight_status"
  fi
fi

hash -r
"$PYTHON_BIN" "$WORKFLOW_ROOT/edge_llm_workflow.py" host-preflight "$@"
