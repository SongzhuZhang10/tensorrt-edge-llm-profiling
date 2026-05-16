# TensorRT Edge-LLM Profiling Workflow

This repo captures a Thor-class LLM profiling workflow.
The end-to-end flow is:

`HF model -> ONNX export -> bundle -> target fetch -> TensorRT Edge-LLM engine -> NSYS/NCU profiling -> optional deep NCU`

`edge_llm_workflow.py` is the source of truth. The shell scripts mainly handle environment setup, stage orchestration, and profiler glue.

## File Map

- `edge_llm_workflow.py`: Main workflow implementation for precision selection, export, packaging, engine build, inference, profiling, report registration, comparison, and benchmarking.
- `edge_llm_env.sh`: Shared environment loader that resolves `DL_ENV_ROOT`, active precision, artifact paths, cache paths, CUDA helpers, and common shell utilities.
- `00_set_precision.sh`: Selects `fp16`, `fp8`, or `nvfp4` and writes `artifacts/active_precision.json`.
- `01_host_install.sh`: Verifies or installs host-side Python packages and TensorRT Edge-LLM export tooling.
- `02_host_export.sh`: Exports the selected Hugging Face model to the precision-specific ONNX bundle inputs.
- `03_host_package_export.sh`: Packages the host export into a transfer bundle for the target stage.
- `04_target_install.sh`: Verifies or installs target-side Python packages, `cmake`, and TensorRT Edge-LLM runtime sources.
- `05_target_fetch_export.sh`: Fetches or unpacks the packaged export into the target-stage artifact tree.
- `06_target_build_engine.sh`: Builds the TensorRT Edge-LLM engine for the active precision.
- `07_target_trace_prefill.sh`: Captures Nsight Systems (`.nsys-rep`) for the prefill phase.
- `08_target_profile_prefill.sh`: Captures the basic Nsight Compute prefill report and registers it in `run_config.json`.
- `09_target_trace_decode.sh`: Captures Nsight Systems (`.nsys-rep`) for the decode phase.
- `10_target_profile_decode.sh`: Probes steady-state decode, profiles sampled decode iterations, and records the representative decode iteration.
- `11_target_report_config.sh`: Renders a human-readable summary from `<precision>-artifacts/run_config.json`.
- `11a_ncu_preflight.sh`: Captures Nsight Compute capability and platform metadata for deep profiling.
- `11b_compare_precisions.sh`: Builds the shared cross-precision comparison JSON after Phase 1 exists for all precisions.
- `11c_select_deep_kernels.sh`: Selects the kernels to deep-profile and writes editable deep-kernel config JSON.
- `11d_target_profile_prefill_deep.sh`: Runs the deep Nsight Compute prefill capture, plus smoke-test and recovery steps when needed.
- `11e_target_profile_decode_deep.sh`: Runs the deep Nsight Compute decode capture for the representative steady-state decode iteration.
- `12_target_open_report.sh`: Opens `.ncu-rep` or `.nsys-rep` files in the appropriate GUI viewer.
- `13_target_inspect_ncu.sh`: Inspects cached NCU data from the terminal without reopening the GUI.
- `14_target_benchmark_phase.sh`: Runs repeat benchmarks for either prefill or decode and writes summary JSON.

## Experimental Setup

The setup is:

- Model: `RedHatAI/Llama-3.1-8B-Instruct` via `EDGE_LLM_MODEL_ID`
- Precisions: `fp16`, `fp8`, `nvfp4`
- Batch size: `1`
- Prompt length: `1083` recorded input tokens after tokenization and chat-template expansion
- Prefill workload: same long prompt, `1` generated token
- Decode workload: same long prompt, `127` generated tokens across `128` decode iterations
- KV-cache capacity: `4096`
- Target platform: NVIDIA Jetson AGX Thor / Thor-class Blackwell iGPU
- Runtime and profilers: TensorRT Edge-LLM, Nsight Systems, Nsight Compute
- Python: `3.12`
- Python env resolution: `DL_ENV_ROOT -> /home/shared/venvs/trtllm-openvla -> /home/shared/backup/venvs/trtllm-openvla`
- Edge-LLM repo root: `TENSORRT_EDGE_LLM_ROOT` or `EDGE_LLM_REPO_DIR`, default `$HOME/TensorRT-Edge-LLM`
- Shared cache/state: `artifacts/cache/`
- Precision-specific outputs: `<precision>-artifacts/`

Notes:

- Host and target are logical stages; they can be the same machine.
- `01_host_install.sh` and `04_target_install.sh` may install missing env-local tools and update `.vscode/settings.json`.
- Decode Phase 1 NCU is iteration-based. Expect `decode_iterNNN.ncu-rep`, not one authoritative `decode.ncu-rep`.
- The report method is reproducible, but exact timings can vary because the original captures were collected on shared hardware.

## Reproduce GPU Profiling Data

Run Phase 1 once for each precision, then run the shared cross-precision comparison, then run Phase 2 once for each precision.

### Pass 1: Collect Phase 1 Artifacts For All Precisions

```bash
for precision in fp16 fp8 nvfp4; do
  bash 00_set_precision.sh "$precision"
  bash 01_host_install.sh
  bash 02_host_export.sh --force
  bash 03_host_package_export.sh
  bash 04_target_install.sh
  bash 05_target_fetch_export.sh --force
  bash 06_target_build_engine.sh --force
  bash 07_target_trace_prefill.sh
  bash 08_target_profile_prefill.sh
  bash 09_target_trace_decode.sh
  bash 10_target_profile_decode.sh
  bash 11_target_report_config.sh
done
```

This produces the Phase 1 artifacts used by the report, including:

- prefill NSYS traces
- decode NSYS traces
- prefill basic NCU reports
- steady-state decode NCU reports for sampled iterations
- per-precision `run_config.json` summaries

For the standard decode workload, the representative steady-state decode iteration is `64`, with sampled iterations `32`, `64`, and `96`.

### Shared Step: Build Cross-Precision Comparison

Run this once after all three precisions have completed Phase 1:

```bash
bash 11b_compare_precisions.sh
```

This writes shared comparison JSON under `artifacts/reports/`.

### Pass 2: Collect Per-Precision Deep NCU Artifacts

```bash
for precision in fp16 fp8 nvfp4; do
  bash 00_set_precision.sh "$precision"
  bash 11a_ncu_preflight.sh
  bash 11c_select_deep_kernels.sh
  bash 11d_target_profile_prefill_deep.sh
  bash 11e_target_profile_decode_deep.sh
done
```

This reproduces the deep microarchitectural profiling used by the report. By default, decode deep profiling captures only the representative steady-state iteration. To also capture early decode, set:

```bash
export DL_NCU_DECODE_DEEP_INCLUDE_EARLY=1
```

That early-decode capture is optional and was not required by the default report recipe.

### Optional Utilities

These are useful for inspection and benchmarking, but they are not required to regenerate the core report data:

```bash
bash 12_target_open_report.sh <path-to-report>
bash 13_target_inspect_ncu.sh --phase decode --view summary
bash 14_target_benchmark_phase.sh --phase decode
```

## Where Results Land

- Active precision selector: `artifacts/active_precision.json`
- Shared cache: `artifacts/cache/`
- Shared cross-precision outputs: `artifacts/reports/precision_comparison_*.json`
- Per-precision workflow state: `<precision>-artifacts/run_config.json`
- Per-precision reports root: `<precision>-artifacts/reports/`
- Phase traces: `<precision>-artifacts/reports/prefill.nsys-rep` and `<precision>-artifacts/reports/decode.nsys-rep`
- Basic NCU prefill: `<precision>-artifacts/reports/prefill.ncu-rep`
- Basic NCU decode representative slice: `<precision>-artifacts/reports/decode_iter064.ncu-rep`
- Deep NCU prefill: `<precision>-artifacts/reports/prefill_deep.ncu-rep`
- Deep NCU decode representative slice: `<precision>-artifacts/reports/decode_iter064_deep.ncu-rep`

