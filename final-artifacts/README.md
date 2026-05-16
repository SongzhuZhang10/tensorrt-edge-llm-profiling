# Minimal Derived Profiling Bundle

This directory contains the smallest sufficient generated profiling-data
derived bundle needed to reproduce the profiling-based evidence in
`final-report.md`.

The folder hierarchy mirrors the original repo-relative paths so each file can
be found at the same relative location under `artifacts-for-submission/`.

## What To Open

- Whole-phase latency and kernel counts:
  `fp16-artifacts/reports/*_phase_summary.json`,
  `fp8-artifacts/reports/*_phase_summary.json`,
  `nvfp4-artifacts/reports/*_phase_summary.json`
- Peak unified memory during full decode:
  `fp16-artifacts/reports/decode_nsys_runtime_profile.json`,
  `fp8-artifacts/reports/decode_nsys_runtime_profile.json`,
  `nvfp4-artifacts/reports/decode_nsys_runtime_profile.json`
- Representative decode iteration and steadiness:
  `fp16-artifacts/reports/decode_ncu_steady_state_summary.json`,
  `fp8-artifacts/reports/decode_ncu_steady_state_summary.json`,
  `nvfp4-artifacts/reports/decode_ncu_steady_state_summary.json`
- Cross-precision family/kernel comparisons:
  `artifacts/reports/precision_comparison_prefill.json`,
  `artifacts/reports/precision_comparison_decode_iter064.json`
- Deep kernel metrics:
  `fp16-artifacts/reports/prefill_deep.ncu-slice.json`,
  `fp16-artifacts/reports/decode_iter064_deep.ncu-slice.json`,
  `fp8-artifacts/reports/prefill_deep.ncu-slice.json`,
  `fp8-artifacts/reports/decode_iter064_deep.ncu-slice.json`,
  `nvfp4-artifacts/reports/prefill_deep.ncu-slice.json`,
  `nvfp4-artifacts/reports/decode_iter064_deep.ncu-slice.json`
- Attention-kernel recovery data:
  `fp16-artifacts/reports/prefill_deep_recovery_deep.ncu-slice.json`,
  `fp16-artifacts/reports/decode_iter064_deep_recovery_deep.ncu-slice.json`,
  `fp8-artifacts/reports/prefill_deep_recovery_deep.ncu-slice.json`,
  `fp8-artifacts/reports/decode_iter064_deep_recovery_deep.ncu-slice.json`,
  `nvfp4-artifacts/reports/prefill_deep_recovery_deep.ncu-slice.json`,
  `nvfp4-artifacts/reports/decode_iter064_deep_recovery_deep.ncu-slice.json`

## Bundle Scope

- Included: derived JSON summaries and parsed NCU slice caches only
- Excluded: raw `.nsys-rep`, `.ncu-rep`, `.sqlite`, engine binaries,
  export bundles, benchmarks, debug captures, and run configs

The raw profiler captures .nsys-rep + .ncu-rep set is 9.17 GB total. This is too big to include in the submission.