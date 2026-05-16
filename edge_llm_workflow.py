#!/usr/bin/env python3
"""TensorRT Edge-LLM workflow entrypoints for Llama 3.1 8B on DGX Spark / Thor."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import io
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"
ACTIVE_PRECISION_STATE_PATH = ARTIFACTS_DIR / "active_precision.json"
LEGACY_RUN_CONFIG_PATH = ARTIFACTS_DIR / "run_config.json"
LEGACY_SHARED_REPORTS_DIR = ARTIFACTS_DIR / "reports"
LEGACY_FP16_REPORTS_DIR = ARTIFACTS_DIR / "fp16-reports"
LEGACY_EXPORT_DIR = ARTIFACTS_DIR / "export"
LEGACY_EXPORT_BUNDLE_DIR = ARTIFACTS_DIR / "export_bundle"
LEGACY_RUNTIME_DIR = ARTIFACTS_DIR / "runtime"

WORKFLOW_BACKEND = "tensorrt_edge_llm"
REQUESTED_MODEL_ID = os.environ.get(
    "EDGE_LLM_MODEL_ID",
    "RedHatAI/Llama-3.1-8B-Instruct",
)
DEFAULT_PROMPT = "How does a large language model work?"
MODEL_SLUG = REQUESTED_MODEL_ID.replace("/", "__")
EDGE_LLM_GIT_URL = "https://github.com/NVIDIA/TensorRT-Edge-LLM.git"
SUPPORTED_PRECISIONS = ("fp16", "nvfp4", "fp8")
DEFAULT_PRECISION_KEY = "fp16"
PRECISION_DISPLAY_NAMES = {
    "fp16": "FP16",
    "nvfp4": "NVFP4",
    "fp8": "FP8",
}
QUANTIZED_PRECISIONS = frozenset({"nvfp4", "fp8"})
CPU_CALIBRATION_SAMPLES_DEFAULT = 8
CPU_CALIBRATION_MAX_LENGTH_DEFAULT = 128
DEFAULT_WORKFLOW_PYTHON_ENV = "/home/shared/venvs/trtllm-openvla"

REQUIRED_HOST_PYTHON_MODULES: Sequence[Tuple[str, str]] = (
    ("torch", "PyTorch"),
    ("numpy", "NumPy"),
    ("pandas", "pandas"),
    ("huggingface_hub", "huggingface_hub"),
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("modelopt", "nvidia-modelopt"),
    ("peft", "peft"),
    ("onnx", "onnx"),
    ("onnx_graphsurgeon", "onnx-graphsurgeon"),
    ("sentencepiece", "sentencepiece"),
    ("yaml", "PyYAML"),
)

REQUIRED_TARGET_PYTHON_MODULES: Sequence[Tuple[str, str]] = (
    ("numpy", "NumPy"),
    ("pandas", "pandas"),
    ("huggingface_hub", "huggingface_hub"),
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("modelopt", "nvidia-modelopt"),
    ("peft", "peft"),
    ("onnx", "onnx"),
    ("sentencepiece", "sentencepiece"),
    ("yaml", "PyYAML"),
)

ENGINE_BUILD_DEFAULTS = {
    "maxBatchSize": 1,
    "maxInputLen": 1280,
    "maxKVCacheCapacity": 4096,
}

PHASE_WORKLOAD_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "prefill": {
        "batch_size": 1,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 50,
        "max_generate_length": 1,
        # This is a target floor for prompt construction before tokenizer/chat
        # template expansion. The final serialized request can be larger.
        "target_input_tokens": 1024,
        "prompt_kind": "long_prefill",
    },
    "decode": {
        "batch_size": 1,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 50,
        "max_generate_length": 128,
        # This is a target floor for prompt construction before tokenizer/chat
        # template expansion. The final serialized request can be larger.
        "target_input_tokens": 1024,
        "prompt_kind": "long_decode_context",
    },
}

BENCHMARK_REPEATS_DEFAULT = 5
BENCHMARK_WARMUP_RUNS_DEFAULT = 1
RUNTIME_PROFILE_STAGE_IDS = ("llm_prefill", "llm_generation")

REQUIRED_TOKENIZER_FILES = ("config.json", "tokenizer_config.json")
OPTIONAL_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
)

GEMM_KERNEL_TOKENS = ("gemm", "gemv", "xmma", "mma", "cublas", "cutlass")
ATTENTION_KERNEL_TOKENS = ("attention", "flash", "mha")
GATHER_KERNEL_TOKENS = ("gather", "scatter")
QUANTIZE_KERNEL_TOKENS = (
    "quantize",
    "quant_kernel",
    "fp4_quant",
    "fp8_quant",
    "scale_quant",
    "fake_quant",
)
DEQUANTIZE_KERNEL_TOKENS = (
    "dequant",
    "dequantize",
    "fp4_dequant",
    "fp8_dequant",
)
NORM_KERNEL_TOKENS = (
    "rmsnorm",
    "rms_norm",
    "layernorm",
    "layer_norm",
    "groupnorm",
)
KVCACHE_KERNEL_TOKENS = (
    "kvcache",
    "kv_cache",
    "kvcache_append",
    "paged_kv",
    "kv_copy",
    "kv_reorder",
    "writekv",
)
LAYOUT_CONVERT_KERNEL_TOKENS = (
    "transpose",
    "permute",
    "layout_convert",
    "reshape_kernel",
    "reorder_layout",
)
SAMPLING_KERNEL_TOKENS = (
    "distribution_elementwise_grid_stride_kernel",
    "distribution_nullary_kernel",
    "philox",
    "curand",
    "normal_kernel",
)
COPY_KERNEL_TOKENS = (
    "vectorized_elementwise_kernel",
    "copy_kernel",
    "copy_kernel_cuda",
    "bfloat16_copy_kernel_cuda",
)

NCU_MEMORY_THROUGHPUT_METRIC = (
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
)
NCU_LEGACY_MEMORY_THROUGHPUT_METRIC = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
)
NCU_MCC_DRAM_READ_THROUGHPUT_METRIC = (
    "mcc__dram_throughput_op_read.avg.pct_of_peak_sustained_elapsed"
)
NCU_MCC_DRAM_WRITE_THROUGHPUT_METRIC = (
    "mcc__dram_throughput_op_write.avg.pct_of_peak_sustained_elapsed"
)
NCU_OCCUPANCY_METRIC = "sm__warps_active.avg.pct_of_peak_sustained_active"
NCU_KERNEL_NAME_BASE = "demangled"
NCU_SLICE_CACHE_VERSION = 8

DEEP_CORE_SECTIONS = (
    "SpeedOfLight",
    "SpeedOfLight_HierarchicalTensorRooflineChart",
    "ComputeWorkloadAnalysis",
    "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Tables",
    "SchedulerStats",
    "WarpStateStats",
    "InstructionStats",
    "Occupancy",
    "LaunchStats",
)
DEEP_SOURCE_SECTIONS = ("SourceCounters",)
CACHE_VALIDATION_SECTIONS = (
    "SpeedOfLight",
    "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Tables",
    "Occupancy",
)

METRIC_ALIASES = {
    "l1_hit_rate": [
        "l1tex__t_sector_hit_rate.pct",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_hit_rate.pct",
    ],
    "l2_hit_rate": [
        "lts__t_sector_hit_rate.pct",
        "lts__t_sectors_op_read_hit_rate.pct",
    ],
    "dram_throughput": {
        "mode": "composite_sum",
        "contributors": [
            {
                "label": "read",
                "candidates": [NCU_MCC_DRAM_READ_THROUGHPUT_METRIC],
            },
            {
                "label": "write",
                "candidates": [NCU_MCC_DRAM_WRITE_THROUGHPUT_METRIC],
            },
        ],
        "fallback_candidates": [
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "dram__bytes.sum.per_second",
        ],
    },
    "warp_stall_long_scoreboard": [
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    ],
    "warp_stall_short_scoreboard": [
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    ],
    "warp_stall_membar": [
        "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    ],
    "eligible_warps_per_scheduler": [
        "smsp__warps_eligible.avg.per_cycle_active",
    ],
    "tensor_core_pipe_active": [
        "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
    ],
}

NCU_SLICE_METRICS = ",".join(
    (
        "gpu__time_duration.sum",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        NCU_MEMORY_THROUGHPUT_METRIC,
        NCU_OCCUPANCY_METRIC,
    )
)

NCU_METRIC_ALIASES = {
    "gpu__time_duration.sum": "duration_ns",
    "Duration": "duration_ns",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct",
    "Compute (SM) Throughput": "sm_pct",
    NCU_MEMORY_THROUGHPUT_METRIC: "mem_pct",
    NCU_LEGACY_MEMORY_THROUGHPUT_METRIC: "mem_pct",
    "Compute Memory Pipeline Throughput": "mem_pct",
    "Compute Memory Throughput": "mem_pct",
    "DRAM Throughput": "mem_pct",
    NCU_OCCUPANCY_METRIC: "warps_pct",
    "Achieved Occupancy": "warps_pct",
}

NCU_FAMILIES = (
    "quantize_like",
    "dequantize_like",
    "kvcache_like",
    "norm_like",
    "layout_convert_like",
    "attention_like",
    "gemm_like",
    "gather_like",
    "sampling_like",
    "copy_like",
    "other",
)

DECODE_STEADY_STATE_MODE = "steady_state_iterations"
SINGLE_REPORT_NCU_MODE = "single_report"
DECODE_STEADY_STATE_FRACTIONS = (0.25, 0.5, 0.75)
DECODE_STEADY_STATE_REPRESENTATIVE_INDEX = 1


class WorkflowError(RuntimeError):
    """Raised when a workflow step fails in an expected way."""


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", file=sys.stderr)


def fail(message: str) -> None:
    raise WorkflowError(message)


def normalize_precision(
    value: Optional[Any],
    *,
    default: str = DEFAULT_PRECISION_KEY,
) -> str:
    if value is None:
        normalized = default
    else:
        normalized = str(value).strip().lower()
        if normalized in {"fp16", "half"}:
            normalized = "fp16"
        elif normalized in {"nvfp4", "fp4"}:
            normalized = "nvfp4"
        elif normalized in {"fp8", "f8", "float8", "e4m3"}:
            normalized = "fp8"

    if normalized not in SUPPORTED_PRECISIONS:
        fail(
            f"Unsupported precision {value!r}. "
            f"Expected one of: {', '.join(SUPPORTED_PRECISIONS)}."
        )
    return normalized


def precision_display_name(precision: Optional[Any] = None) -> str:
    return PRECISION_DISPLAY_NAMES[normalize_precision(precision)]


def precision_requires_quantization(precision: Optional[Any] = None) -> bool:
    return normalize_precision(precision) in QUANTIZED_PRECISIONS


def workflow_id_for_precision(precision: Optional[Any] = None) -> str:
    normalized = normalize_precision(precision)
    return (
        f"{REQUESTED_MODEL_ID.replace('/', '__').replace('.', '').lower()}"
        f"_edgellm_dgxspark_{normalized}_v1"
    )


def precision_artifacts_dir(precision: Optional[Any] = None) -> Path:
    normalized = normalize_precision(precision)
    return ROOT_DIR / f"{normalized}-artifacts"


def precision_export_dir(precision: Optional[Any] = None) -> Path:
    return precision_artifacts_dir(precision) / "export"


def precision_export_bundle_dir(precision: Optional[Any] = None) -> Path:
    return precision_artifacts_dir(precision) / "export_bundle"


def precision_runtime_dir(precision: Optional[Any] = None) -> Path:
    return precision_artifacts_dir(precision) / "runtime"


def precision_inputs_dir(precision: Optional[Any] = None) -> Path:
    return precision_runtime_dir(precision) / "inputs"


def precision_reports_dir(precision: Optional[Any] = None) -> Path:
    return precision_artifacts_dir(precision) / "reports"


def precision_run_config_path(precision: Optional[Any] = None) -> Path:
    return precision_artifacts_dir(precision) / "run_config.json"


def read_active_precision() -> str:
    if ACTIVE_PRECISION_STATE_PATH.exists():
        try:
            payload = read_json(ACTIVE_PRECISION_STATE_PATH)
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            raw_value = payload.get("active_precision") or payload.get("precision")
            if raw_value:
                try:
                    return normalize_precision(raw_value)
                except WorkflowError:
                    pass
    return DEFAULT_PRECISION_KEY


def write_active_precision(precision: Optional[Any]) -> Dict[str, Any]:
    normalized = normalize_precision(precision)
    ensure_dirs(shared_only=True)
    payload = {
        "active_precision": normalized,
        "export_precision": precision_display_name(normalized),
        "artifact_root": str(precision_artifacts_dir(normalized)),
        "run_config_json": str(precision_run_config_path(normalized)),
        "cache_dir": str(CACHE_DIR),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(ACTIVE_PRECISION_STATE_PATH, payload)
    return payload


def engine_build_defaults(precision: Optional[Any] = None) -> Dict[str, Any]:
    return {
        **copy.deepcopy(ENGINE_BUILD_DEFAULTS),
        "precision": precision_display_name(precision),
    }


def current_artifacts_config(precision: Optional[Any] = None) -> Dict[str, str]:
    normalized = normalize_precision(precision or read_active_precision())
    return {
        "precision_key": normalized,
        "artifacts_dir": str(precision_artifacts_dir(normalized)),
        "cache_dir": str(CACHE_DIR),
        "export_dir": str(precision_export_dir(normalized)),
        "export_bundle_dir": str(precision_export_bundle_dir(normalized)),
        "runtime_dir": str(precision_runtime_dir(normalized)),
        "inputs_dir": str(precision_inputs_dir(normalized)),
        "reports_dir": str(precision_reports_dir(normalized)),
        "run_config_json": str(precision_run_config_path(normalized)),
        "active_precision_json": str(ACTIVE_PRECISION_STATE_PATH),
    }


def ensure_dirs(
    precision: Optional[Any] = None,
    *,
    shared_only: bool = False,
) -> None:
    shared_paths = [
        ARTIFACTS_DIR,
        CACHE_DIR,
    ]

    for path in shared_paths:
        path.mkdir(parents=True, exist_ok=True)

    if not shared_only:
        normalized = normalize_precision(precision or read_active_precision())
        for path in (
            precision_artifacts_dir(normalized),
            precision_export_dir(normalized),
            precision_export_bundle_dir(normalized),
            precision_runtime_dir(normalized),
            precision_inputs_dir(normalized),
            precision_reports_dir(normalized),
        ):
            path.mkdir(parents=True, exist_ok=True)

    cache_env_dirs = [
        Path(os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))),
        Path(
            os.environ.setdefault(
                "HUGGINGFACE_HUB_CACHE",
                str(CACHE_DIR / "hf" / "hub"),
            )
        ),
        Path(os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR / "xdg"))),
    ]

    for path in cache_env_dirs:
        path.mkdir(parents=True, exist_ok=True)


def run(
    cmd: Sequence[str],
    *,
    capture_output: bool = False,
    check: bool = True,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    log(
        "Running: "
        + " ".join(cmd)
        + (f" (cwd={cwd})" if cwd is not None else "")
    )
    return subprocess.run(
        list(cmd),
        check=check,
        text=True,
        capture_output=capture_output,
        cwd=str(cwd) if cwd is not None else None,
        env=env or os.environ.copy(),
    )


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(
    path: Path,
    payload: Dict[str, Any],
    *,
    sort_keys: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=sort_keys) + "\n")


def command_path(name: str) -> Optional[str]:
    return shutil.which(name)


def cmake_cache_value(cache_path: Path, key: str) -> Optional[str]:
    if not cache_path.exists():
        return None

    prefix = f"{key}:"
    for line in cache_path.read_text().splitlines():
        if not line.startswith(prefix):
            continue
        _, _, value = line.partition("=")
        return value.strip() or None
    return None


def cmake_cache_bool(cache_path: Path, key: str) -> Optional[bool]:
    value = cmake_cache_value(cache_path, key)
    if value is None:
        return None
    return value.upper() in {"1", "ON", "TRUE", "YES", "Y"}


def default_edge_llm_repo_root() -> Path:
    env_value = os.environ.get("TENSORRT_EDGE_LLM_ROOT") or os.environ.get(
        "EDGE_LLM_REPO_DIR"
    )
    if env_value:
        return Path(env_value).expanduser().resolve()
    return (Path.home() / "TensorRT-Edge-LLM").resolve()


def deep_merge_in_place(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overlay.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            deep_merge_in_place(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def infer_repo_root_from_config(config: Dict[str, Any]) -> Optional[Path]:
    artifacts = config.get("artifacts")
    if not isinstance(artifacts, dict):
        return None

    for key in ("artifacts_dir", "run_config_json"):
        value = artifacts.get(key)
        if not value:
            continue
        path = Path(str(value)).expanduser()
        if key == "artifacts_dir" and (
            path.name == "artifacts" or path.name.endswith("-artifacts")
        ):
            return path.parent
        if key == "run_config_json" and path.name == "run_config.json":
            return path.parent.parent
    return None


def find_repo_root_candidates(payload: Any) -> List[str]:
    candidates: set[str] = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for value in node.values():
                visit(value)
            return
        if isinstance(node, list):
            for value in node:
                visit(value)
            return
        if not isinstance(node, str):
            return

        for marker in (
            f"{os.sep}artifacts{os.sep}",
            f"{os.sep}fp16-artifacts{os.sep}",
            f"{os.sep}nvfp4-artifacts{os.sep}",
            f"{os.sep}fp8-artifacts{os.sep}",
            f"{os.sep}.venv{os.sep}",
        ):
            marker_index = node.find(marker)
            if marker_index > 0:
                candidates.add(node[:marker_index])

    visit(payload)
    return sorted(candidates, key=len, reverse=True)


def rewrite_repo_root_refs(payload: Any, old_root: str, new_root: str) -> Any:
    if isinstance(payload, dict):
        return {
            key: rewrite_repo_root_refs(value, old_root, new_root)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [rewrite_repo_root_refs(value, old_root, new_root) for value in payload]
    if isinstance(payload, str):
        if payload == old_root:
            return new_root
        if payload.startswith(old_root + os.sep):
            return new_root + payload[len(old_root) :]
    return payload


def rewrite_path_prefix_refs(payload: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(payload, dict):
        return {
            key: rewrite_path_prefix_refs(value, old_prefix, new_prefix)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [
            rewrite_path_prefix_refs(value, old_prefix, new_prefix)
            for value in payload
        ]
    if isinstance(payload, str):
        if payload == old_prefix:
            return new_prefix
        if payload.startswith(old_prefix + os.sep):
            return new_prefix + payload[len(old_prefix) :]
    return payload


def rewrite_precision_artifact_refs(payload: Any, precision: Optional[Any]) -> Any:
    normalized = normalize_precision(precision)
    rewritten = payload
    replacements = [
        (str(LEGACY_FP16_REPORTS_DIR), str(precision_reports_dir(normalized))),
        (str(LEGACY_SHARED_REPORTS_DIR), str(precision_reports_dir(normalized))),
        (str(LEGACY_EXPORT_DIR), str(precision_export_dir(normalized))),
        (str(LEGACY_EXPORT_BUNDLE_DIR), str(precision_export_bundle_dir(normalized))),
        (str(LEGACY_RUNTIME_DIR), str(precision_runtime_dir(normalized))),
        (str(LEGACY_RUN_CONFIG_PATH), str(precision_run_config_path(normalized))),
    ]
    for old_prefix, new_prefix in replacements:
        rewritten = rewrite_path_prefix_refs(rewritten, old_prefix, new_prefix)
    return rewritten


def default_run_config(precision: Optional[Any] = None) -> Dict[str, Any]:
    normalized = normalize_precision(precision or read_active_precision())
    return {
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": workflow_id_for_precision(normalized),
        "requested_model_id": REQUESTED_MODEL_ID,
        "precision_key": normalized,
        "export_precision": precision_display_name(normalized),
        "workload": {
            "prompt": DEFAULT_PROMPT,
        },
        "phase_workloads": copy.deepcopy(PHASE_WORKLOAD_DEFAULTS),
        "engine_build_config": engine_build_defaults(normalized),
        "artifacts": current_artifacts_config(normalized),
        "edge_llm": {
            "repo_root": str(default_edge_llm_repo_root()),
        },
    }


def stale_workflow_state(existing: Dict[str, Any]) -> bool:
    if not existing:
        return False

    precision = normalize_precision(
        existing.get("precision_key") or existing.get("export_precision"),
        default=read_active_precision(),
    )
    stored_backend = existing.get("workflow_backend")
    stored_workflow_id = existing.get("workflow_id")
    stored_model_id = existing.get("requested_model_id")

    return bool(
        stored_backend != WORKFLOW_BACKEND
        or stored_workflow_id != workflow_id_for_precision(precision)
        or stored_model_id != REQUESTED_MODEL_ID
    )


def normalize_phase_workloads(config: Dict[str, Any]) -> None:
    phase_workloads = config.get("phase_workloads")
    if not isinstance(phase_workloads, dict):
        phase_workloads = {}

    normalized = copy.deepcopy(PHASE_WORKLOAD_DEFAULTS)
    for phase, payload in phase_workloads.items():
        if phase not in normalized or not isinstance(payload, dict):
            continue
        deep_merge_in_place(normalized[phase], payload)

    decode_payload = normalized.get("decode", {})
    if (
        isinstance(decode_payload, dict)
        and int(decode_payload.get("target_input_tokens", 0) or 0) > 0
        and decode_payload.get("prompt_kind") == "prepared_prompt"
    ):
        decode_payload["prompt_kind"] = "long_decode_context"
    config["phase_workloads"] = normalized


def load_run_config(precision: Optional[Any] = None) -> Dict[str, Any]:
    normalized = normalize_precision(precision or read_active_precision())
    ensure_dirs(normalized)
    run_config_path = precision_run_config_path(normalized)
    existing = read_json(run_config_path)
    base = default_run_config(normalized)
    repo_root_candidates = set(find_repo_root_candidates(existing))
    inferred_repo_root = infer_repo_root_from_config(existing)
    if inferred_repo_root is not None:
        repo_root_candidates.add(str(inferred_repo_root))

    if stale_workflow_state(existing):
        preserved_workload = existing.get("workload") if isinstance(existing.get("workload"), dict) else {}
        preserved_phase_workloads = (
            existing.get("phase_workloads")
            if isinstance(existing.get("phase_workloads"), dict)
            else {}
        )
        preserved_artifacts = (
            existing.get("artifacts") if isinstance(existing.get("artifacts"), dict) else {}
        )
        preserved_edge_llm = (
            existing.get("edge_llm") if isinstance(existing.get("edge_llm"), dict) else {}
        )

        deep_merge_in_place(base["workload"], preserved_workload)
        deep_merge_in_place(base["phase_workloads"], preserved_phase_workloads)
        deep_merge_in_place(base["artifacts"], preserved_artifacts)
        deep_merge_in_place(base["edge_llm"], preserved_edge_llm)
        base["migration"] = {
            "migrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "previous_workflow_backend": existing.get("workflow_backend"),
            "previous_workflow_id": existing.get("workflow_id"),
            "previous_requested_model_id": existing.get("requested_model_id"),
        }
        config = base
    else:
        config = copy.deepcopy(base)
        deep_merge_in_place(config, existing)

    for repo_root in sorted(repo_root_candidates, key=len, reverse=True):
        if repo_root != str(ROOT_DIR):
            config = rewrite_repo_root_refs(config, repo_root, str(ROOT_DIR))

    # Artifact paths are derived from the current repo root and should not
    # persist historical absolute paths from an older checkout location.
    config = rewrite_precision_artifact_refs(config, normalized)
    config["artifacts"] = current_artifacts_config(normalized)
    config["workflow_backend"] = WORKFLOW_BACKEND
    config["workflow_id"] = workflow_id_for_precision(normalized)
    config["requested_model_id"] = REQUESTED_MODEL_ID
    config["precision_key"] = normalized
    config["export_precision"] = precision_display_name(normalized)

    config.setdefault("engine_build_config", {})
    deep_merge_in_place(config["engine_build_config"], engine_build_defaults(normalized))
    config["engine_build_config"]["precision"] = precision_display_name(normalized)

    normalize_phase_workloads(config)
    return config


def save_run_config(config: Dict[str, Any]) -> None:
    normalized = normalize_precision(
        config.get("precision_key") or config.get("export_precision"),
        default=read_active_precision(),
    )
    ensure_dirs(normalized)
    config = rewrite_precision_artifact_refs(config, normalized)
    config["artifacts"] = current_artifacts_config(normalized)
    config["workflow_backend"] = WORKFLOW_BACKEND
    config["workflow_id"] = workflow_id_for_precision(normalized)
    config["requested_model_id"] = REQUESTED_MODEL_ID
    config["precision_key"] = normalized
    config["export_precision"] = precision_display_name(normalized)
    normalize_phase_workloads(config)
    write_json(precision_run_config_path(normalized), config)


def config_precision_key(config: Dict[str, Any]) -> str:
    return normalize_precision(
        config.get("precision_key") or config.get("export_precision"),
        default=read_active_precision(),
    )


def config_export_precision(config: Dict[str, Any]) -> str:
    return precision_display_name(config_precision_key(config))


def export_root(config: Dict[str, Any]) -> Path:
    base = Path(config["artifacts"]["export_dir"])
    return base / MODEL_SLUG


def bundle_path(config: Dict[str, Any]) -> Path:
    base = Path(config["artifacts"]["export_bundle_dir"])
    precision = normalize_precision(
        config.get("precision_key") or config.get("export_precision"),
        default=read_active_precision(),
    )
    return base / f"{MODEL_SLUG}__{precision}.tar"


def onnx_dir(config: Dict[str, Any]) -> Path:
    return export_root(config) / "onnx"


def hf_assets_dir(config: Dict[str, Any]) -> Path:
    return export_root(config) / "hf_assets"


def bundle_manifest_path(config: Dict[str, Any]) -> Path:
    return export_root(config) / "bundle_manifest.json"


def quantized_model_dir(config: Dict[str, Any]) -> Path:
    return export_root(config) / "quantized_model"


def engine_dir(config: Dict[str, Any]) -> Path:
    return Path(config["artifacts"]["runtime_dir"]) / MODEL_SLUG / "engines"


def runtime_output_path(config: Dict[str, Any], phase: str) -> Path:
    return Path(config["artifacts"]["runtime_dir"]) / MODEL_SLUG / f"{phase}_output.json"


def runtime_metadata_path(config: Dict[str, Any], phase: str, suffix: str) -> Path:
    return Path(config["artifacts"]["reports_dir"]) / f"{phase}_{suffix}.json"


def input_json_path(config: Dict[str, Any], phase: str) -> Path:
    return Path(config["artifacts"]["inputs_dir"]) / f"{phase}_input.json"


def metric_value_to_ns(value: str, unit: str) -> Optional[int]:
    try:
        numeric_value = float((value or "").replace(",", ""))
    except ValueError:
        return None

    scale = {
        "": 1.0,
        "ns": 1.0,
        "us": 1_000.0,
        "ms": 1_000_000.0,
        "s": 1_000_000_000.0,
    }.get((unit or "").strip().lower())
    if scale is None:
        return None
    return int(numeric_value * scale)


def metric_value_to_float(value: str) -> Optional[float]:
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        numeric_value = float(text)
    except ValueError:
        return None
    if not math.isfinite(numeric_value):
        return None
    return numeric_value


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def path_for_json_output(path_text: Optional[str], default_path: Path) -> Path:
    return Path(path_text).expanduser().resolve() if path_text else default_path.resolve()


def path_text_relative_to_root(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT_DIR))
    except ValueError:
        return str(resolved)


def parse_identifier_table(text: str) -> List[str]:
    identifiers: List[str] = []
    seen = set()

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line or line.startswith("-"):
            continue
        if line.startswith("Device "):
            continue
        if line.lstrip() != line:
            continue

        match = re.match(r"^([A-Za-z0-9_.$:-]+)\s{2,}", line)
        if match is None:
            continue

        identifier = match.group(1).strip()
        if not identifier or identifier in {"Identifier", "Metric", "Name"}:
            continue
        if identifier in seen:
            continue
        identifiers.append(identifier)
        seen.add(identifier)

    return identifiers


def parse_device_header(text: str) -> Dict[str, Any]:
    match = re.search(r"^Device\s+(.+?)(?:\s+\(([^()]+)\))?\s*$", text, flags=re.MULTILINE)
    if match is None:
        return {}

    device_name = match.group(1).strip()
    arch_text = (match.group(2) or "").strip() or None
    return {
        "gpu_name": device_name,
        "gpu_arch": arch_text,
    }


def normalize_cv_qualifiers(text: str) -> str:
    normalized = text
    qualifier_pattern = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_:]*(?:<[^<>]*>)?)\s+(const|volatile)\b"
    )

    for _ in range(8):
        updated = qualifier_pattern.sub(r"\2 \1", normalized)
        updated = re.sub(r"\bvolatile const\b", "const volatile", updated)
        updated = re.sub(r"\bconst const\b", "const", updated)
        updated = re.sub(r"\bvolatile volatile\b", "volatile", updated)
        if updated == normalized:
            break
        normalized = updated

    return re.sub(r"\bvolatile const\b", "const volatile", normalized)


def strip_template_whitespace(text: str) -> str:
    normalized: List[str] = []
    depth = 0
    for char in text:
        if char == "<":
            depth += 1
            normalized.append(char)
            continue
        if char == ">":
            depth = max(0, depth - 1)
            normalized.append(char)
            continue
        if depth > 0 and char.isspace():
            continue
        normalized.append(char)
    return "".join(normalized)


def canonicalize_demangled_kernel_name(name: str) -> str:
    normalized = " ".join(str(name).split())
    normalized = strip_template_whitespace(normalized)
    normalized = normalize_cv_qualifiers(normalized)
    normalized = re.sub(r"(?:_0x[0-9a-fA-F]+)+", "", normalized)
    normalized = re.sub(r"\s+\+\s*0x[0-9a-fA-F]+$", "", normalized)
    normalized = re.sub(r"(?:\s+\[clone [^\]]+\])+$", "", normalized)
    normalized = re.sub(r"(?:\s+\[[^\]]*clone[^\]]*\])+$", "", normalized)
    normalized = re.sub(r"__restrict__?", "restrict", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def regex_literal_to_text(value: str) -> str:
    return re.sub(r"\\(.)", r"\1", str(value))


def _dedupe_preserve_order(values: Sequence[str]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        ordered.append(text)
        seen.add(text)
    return ordered


def _optional_float(value: Optional[Any]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_first_available_metric(
    candidates: Sequence[str],
    available_metrics: Set[str],
) -> Optional[str]:
    return next(
        (str(candidate) for candidate in candidates if str(candidate) in available_metrics),
        None,
    )


def _metric_alias_candidates(spec: Any) -> List[str]:
    if isinstance(spec, dict):
        flattened: List[str] = []
        for candidate in spec.get("candidates", []):
            flattened.append(str(candidate))
        for contributor in spec.get("contributors", []):
            if not isinstance(contributor, dict):
                continue
            for candidate in contributor.get("candidates", []):
                flattened.append(str(candidate))
        for candidate in spec.get("fallback_candidates", []):
            flattened.append(str(candidate))
        return _dedupe_preserve_order(flattened)
    return _dedupe_preserve_order([str(candidate) for candidate in spec])


def filter_sections_for_capability(
    requested: Sequence[str],
    capabilities: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    available_sections = {
        str(identifier)
        for identifier in capabilities.get("available_sections", [])
        if identifier
    }
    available: List[str] = []
    unavailable: List[str] = []
    for section in requested:
        if section in available_sections:
            available.append(str(section))
        else:
            unavailable.append(str(section))
    return available, unavailable


def resolve_metric_aliases(
    aliases: Dict[str, Any],
    capabilities: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    available_metrics = {
        str(identifier)
        for identifier in capabilities.get("available_metrics", [])
        if identifier
    }
    resolved: Dict[str, Dict[str, Any]] = {}
    for alias, spec in aliases.items():
        alias_name = str(alias)
        candidates = _metric_alias_candidates(spec)
        resolution_mode = "single"
        resolved_raw_metrics: List[str] = []
        contributor_resolutions: List[Dict[str, Any]] = []

        if isinstance(spec, dict) and str(spec.get("mode", "")).lower() == "composite_sum":
            contributors = spec.get("contributors", [])
            for contributor in contributors:
                if not isinstance(contributor, dict):
                    continue
                contributor_candidates = [
                    str(candidate)
                    for candidate in contributor.get("candidates", [])
                ]
                contributor_metric = _resolve_first_available_metric(
                    contributor_candidates,
                    available_metrics,
                )
                contributor_resolutions.append(
                    {
                        "label": str(contributor.get("label") or ""),
                        "resolved_raw_metric": contributor_metric,
                        "available": contributor_metric is not None,
                        "candidates": contributor_candidates,
                    }
                )
                if contributor_metric is not None:
                    resolved_raw_metrics.append(contributor_metric)

            if resolved_raw_metrics:
                resolution_mode = (
                    "sum"
                    if len(resolved_raw_metrics) == len(contributor_resolutions)
                    else "sum_partial"
                )
            else:
                fallback_raw_metric = _resolve_first_available_metric(
                    [str(candidate) for candidate in spec.get("fallback_candidates", [])],
                    available_metrics,
                )
                if fallback_raw_metric is not None:
                    resolved_raw_metrics = [fallback_raw_metric]
                    resolution_mode = "single"
        else:
            raw_name = _resolve_first_available_metric(candidates, available_metrics)
            if raw_name is not None:
                resolved_raw_metrics = [raw_name]

        resolved[str(alias)] = {
            "alias": alias_name,
            "metric_name": (
                resolved_raw_metrics[0] if len(resolved_raw_metrics) == 1 else None
            ),
            "available": bool(resolved_raw_metrics),
            "candidates": candidates,
            "resolved_raw_metrics": list(resolved_raw_metrics),
            "resolved_raw_metric": (
                resolved_raw_metrics[0] if len(resolved_raw_metrics) == 1 else None
            ),
            "resolution_mode": (
                resolution_mode if resolved_raw_metrics else "unresolved"
            ),
            "contributor_resolutions": contributor_resolutions,
        }
    return resolved


def optional_command_output(cmd: Sequence[str]) -> Optional[str]:
    try:
        result = run(cmd, capture_output=True, check=False)
    except FileNotFoundError:
        return None

    if result.returncode != 0:
        return None

    text = (result.stdout or "").strip()
    if text:
        return text

    stderr_text = (result.stderr or "").strip()
    return stderr_text or None


def collect_platform_metadata() -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "platform_metadata_source": "unavailable",
    }

    nvidia_smi_path = command_path("nvidia-smi")
    if nvidia_smi_path:
        query_output = optional_command_output(
            [
                nvidia_smi_path,
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        summary_output = optional_command_output([nvidia_smi_path])
        if query_output:
            first_row = [part.strip() for part in query_output.splitlines()[0].split(",")]
            if len(first_row) >= 3:
                metadata.update(
                    {
                        "gpu_name": first_row[0] or None,
                        "compute_capability": first_row[1] or None,
                        "driver_version": first_row[2] or None,
                        "platform_metadata_source": "nvidia-smi",
                    }
                )
                if summary_output:
                    cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", summary_output)
                    if cuda_match is not None:
                        metadata["cuda_version"] = cuda_match.group(1)
                    device_header = parse_device_header(summary_output)
                    if device_header:
                        metadata.update({key: value for key, value in device_header.items() if value})
                if not metadata.get("gpu_arch"):
                    ncu_path = command_path("ncu")
                    if ncu_path:
                        launchstats_output = optional_command_output(
                            [
                                ncu_path,
                                "--section",
                                "LaunchStats",
                                "--query-metrics",
                                "--query-metrics-mode",
                                "all",
                            ]
                        )
                        if launchstats_output:
                            device_header = parse_device_header(launchstats_output)
                            if device_header:
                                metadata.update({key: value for key, value in device_header.items() if value})
                return metadata

    cuda_props_script = """
import json
import sys

def emit(payload):
    print(json.dumps(payload))
    raise SystemExit(0)

try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        emit(
            {
                "gpu_name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "cuda_version": getattr(torch.version, "cuda", None),
            }
        )
except Exception:
    pass

try:
    from numba import cuda
    device = cuda.get_current_device()
    emit(
        {
            "gpu_name": str(device.name.decode() if hasattr(device.name, "decode") else device.name),
            "compute_capability": f"{device.compute_capability[0]}.{device.compute_capability[1]}",
        }
    )
except Exception:
    pass

raise SystemExit(1)
""".strip()
    try:
        result = run(
            [sys.executable, "-c", cuda_props_script],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        result = None
    if result is not None and result.returncode == 0 and (result.stdout or "").strip():
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            payload["platform_metadata_source"] = "cuda_props"
            return payload

    ncu_path = command_path("ncu")
    if ncu_path:
        launchstats_output = optional_command_output(
            [
                ncu_path,
                "--section",
                "LaunchStats",
                "--query-metrics",
                "--query-metrics-mode",
                "all",
            ]
        )
        if launchstats_output:
            device_header = parse_device_header(launchstats_output)
            if device_header:
                metadata.update(device_header)
            metadata["platform_metadata_source"] = "ncu_launchstats_header"
            if metadata.get("gpu_name") or metadata.get("gpu_arch"):
                return metadata

    tegra_sources: Dict[str, Any] = {}
    tegrastats_output = optional_command_output(["tegrastats", "--interval", "1000", "--count", "1"])
    if tegrastats_output:
        tegra_sources["tegrastats_sample"] = tegrastats_output.splitlines()[0]

    nvpmodel_output = optional_command_output(["nvpmodel", "-q"])
    if nvpmodel_output:
        tegra_sources["nvpmodel"] = nvpmodel_output

    jetson_clocks_output = optional_command_output(["jetson_clocks", "--show"])
    if jetson_clocks_output:
        tegra_sources["jetson_clocks"] = jetson_clocks_output

    tegra_release_path = Path("/etc/nv_tegra_release")
    if tegra_release_path.exists():
        tegra_sources["nv_tegra_release"] = tegra_release_path.read_text().strip()

    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        try:
            tegra_sources["device_model"] = model_path.read_text().replace("\x00", "").strip()
        except OSError:
            pass

    if tegra_sources:
        metadata.update(tegra_sources)
        metadata["platform_metadata_source"] = "tegrastats/nvpmodel/jetson_clocks"

    return metadata


def decode_iteration_range_name(iteration: int) -> str:
    return f"DECODE_ITER_{int(iteration):03d}"


def escape_ncu_nvtx_name(value: str) -> str:
    escaped: List[str] = []
    for char in str(value):
        if char == "\\" or char in "@,[]/*+":
            escaped.append("\\")
        escaped.append(char)
    return "".join(escaped)


def decode_iteration_display_name(
    iteration: int,
    total_output_token_count: int,
    *,
    active_batch_size: int = 1,
) -> str:
    return (
        f"Decode_Iter[{int(iteration)}/{int(total_output_token_count)},"
        f"Active={int(active_batch_size)}]"
    )


def decode_iteration_phase_filter(
    iteration: int,
    total_output_token_count: Optional[Any],
) -> str:
    try:
        normalized_total = int(total_output_token_count)
    except (TypeError, ValueError):
        normalized_total = 0

    if normalized_total <= 0:
        return escape_ncu_nvtx_name(decode_iteration_range_name(iteration))

    return escape_ncu_nvtx_name(
        decode_iteration_display_name(iteration, normalized_total)
    )


def decode_iteration_phase_filter_from_selection(
    iteration_selection: Dict[str, Any],
    iteration: int,
    *,
    actual_output_token_count: Optional[Any] = None,
) -> str:
    selection_filters = iteration_selection.get("iteration_phase_filters", {})
    if isinstance(selection_filters, dict):
        selected_filter = selection_filters.get(str(iteration))
        if selected_filter:
            return str(selected_filter)

    return decode_iteration_phase_filter(iteration, actual_output_token_count)


def decode_loop_count_from_output_tokens(actual_output_token_count: Optional[Any]) -> Optional[int]:
    try:
        output_token_count = int(actual_output_token_count)
    except (TypeError, ValueError):
        return None

    if output_token_count <= 0:
        return 0
    return max(0, output_token_count - 1)


def select_decode_steady_state_iterations(
    actual_output_token_count: Optional[Any],
) -> Dict[str, Any]:
    decode_loop_count = decode_loop_count_from_output_tokens(actual_output_token_count)
    if decode_loop_count is None:
        return {}

    iterations: List[int] = []
    seen_iterations = set()
    if decode_loop_count > 0:
        for fraction in DECODE_STEADY_STATE_FRACTIONS:
            iteration = int(math.ceil(float(decode_loop_count) * fraction))
            iteration = max(1, min(decode_loop_count, iteration))
            if iteration in seen_iterations:
                continue
            seen_iterations.add(iteration)
            iterations.append(iteration)

    representative_iteration = (
        iterations[min(DECODE_STEADY_STATE_REPRESENTATIVE_INDEX, len(iterations) - 1)]
        if iterations
        else None
    )
    normalized_output_token_count = int(actual_output_token_count)

    iteration_phase_filters = {
        str(iteration): decode_iteration_phase_filter(iteration, normalized_output_token_count)
        for iteration in iterations
    }
    iteration_range_names = {
        str(iteration): decode_iteration_range_name(iteration)
        for iteration in iterations
    }

    return {
        "actual_output_token_count": (
            int(actual_output_token_count)
            if actual_output_token_count is not None
            else None
        ),
        "decode_loop_count": int(decode_loop_count),
        "fractions": list(DECODE_STEADY_STATE_FRACTIONS),
        "iterations": iterations,
        "representative_iteration": representative_iteration,
        "iteration_phase_filters": iteration_phase_filters,
        "iteration_range_names": iteration_range_names,
    }


def decode_iteration_selection_from_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    selection = metadata.get("decode_steady_state_iteration_selection")
    if isinstance(selection, dict):
        return selection
    return select_decode_steady_state_iterations(metadata.get("actual_output_token_count"))


def parse_iteration_path_specs(specs: Sequence[str], option_name: str) -> Dict[int, Path]:
    resolved: Dict[int, Path] = {}
    for spec in specs:
        if "=" in spec:
            iteration_text, path_text = spec.split("=", 1)
        elif ":" in spec:
            iteration_text, path_text = spec.split(":", 1)
        else:
            fail(f"{option_name} entries must be ITERATION=PATH. Got: {spec!r}")

        try:
            iteration = int(iteration_text)
        except ValueError:
            fail(f"{option_name} iteration must be an integer. Got: {spec!r}")

        if iteration <= 0:
            fail(f"{option_name} iteration must be positive. Got: {spec!r}")
        if not path_text:
            fail(f"{option_name} path must not be empty. Got: {spec!r}")
        if iteration in resolved:
            fail(f"{option_name} contains a duplicate iteration: {iteration}")

        resolved[iteration] = Path(path_text).resolve()
    return resolved


def decode_iteration_reports_from_phase_profile(phase_profile: Dict[str, Any]) -> Dict[int, Path]:
    raw_reports = phase_profile.get("ncu_iteration_reports")
    if not isinstance(raw_reports, dict):
        return {}

    resolved: Dict[int, Path] = {}
    for iteration_key, report_path in raw_reports.items():
        try:
            iteration = int(iteration_key)
        except (TypeError, ValueError):
            continue
        if not report_path:
            continue
        resolved[iteration] = Path(str(report_path)).resolve()
    return resolved


def top_ncu_kernel_rows(
    kernel_rows: Sequence[Dict[str, Any]],
    *,
    family: Optional[str] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    filtered_rows = [
        row
        for row in kernel_rows
        if family is None or str(row.get("family")) == family
    ]
    return [
        copy.deepcopy(row)
        for row in filtered_rows[:limit]
    ]


def average_or_none(total: float, count: int) -> Optional[float]:
    if count <= 0:
        return None
    return total / count


def ncu_cache_metric_value(
    row: Dict[str, Any],
    primary_key: str,
    legacy_key: Optional[str] = None,
) -> Optional[float]:
    value = row.get(primary_key)
    if value is None and legacy_key is not None:
        value = row.get(legacy_key)
    if value is None:
        return None
    return float(value)


def classify_kernel_family(kernel_name: str) -> str:
    lowered = canonicalize_demangled_kernel_name(kernel_name).lower()
    if any(token in lowered for token in QUANTIZE_KERNEL_TOKENS):
        return "quantize_like"
    if any(token in lowered for token in DEQUANTIZE_KERNEL_TOKENS):
        return "dequantize_like"
    if any(token in lowered for token in KVCACHE_KERNEL_TOKENS):
        return "kvcache_like"
    if any(token in lowered for token in NORM_KERNEL_TOKENS):
        return "norm_like"
    if any(token in lowered for token in LAYOUT_CONVERT_KERNEL_TOKENS):
        return "layout_convert_like"
    if any(token in lowered for token in ATTENTION_KERNEL_TOKENS):
        return "attention_like"
    if any(token in lowered for token in GEMM_KERNEL_TOKENS):
        return "gemm_like"
    if any(token in lowered for token in GATHER_KERNEL_TOKENS):
        return "gather_like"
    if any(token in lowered for token in SAMPLING_KERNEL_TOKENS):
        return "sampling_like"
    if any(token in lowered for token in COPY_KERNEL_TOKENS):
        return "copy_like"
    return "other"


def summarize_ncu_report(report_path: Path) -> Dict[str, Any]:
    result = run(
        [
            "ncu",
            "--import",
            str(report_path),
            "--csv",
            "--kernel-name-base",
            NCU_KERNEL_NAME_BASE,
            "--metrics",
            "gpu__time_duration.sum",
        ],
        capture_output=True,
    )

    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    per_kernel: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        metric_name = row.get("Metric Name")
        if metric_name not in {"gpu__time_duration.sum", "Duration"}:
            continue

        kernel_id = row.get("ID")
        if kernel_id is None:
            continue

        duration_ns = metric_value_to_ns(
            row.get("Metric Value", ""),
            row.get("Metric Unit", ""),
        )
        if duration_ns is None:
            continue

        per_kernel[kernel_id] = {
            "kernel_name": row.get("Kernel Name", ""),
            "duration_ns": duration_ns,
        }

    family_counts: Dict[str, int] = defaultdict(int)
    family_time_ns: Dict[str, int] = defaultdict(int)
    kernel_counter: Counter[str] = Counter()

    for kernel in per_kernel.values():
        family = classify_kernel_family(kernel["kernel_name"])
        family_counts[family] += 1
        family_time_ns[family] += kernel["duration_ns"]
        kernel_counter[kernel["kernel_name"]] += 1

    total_gpu_time_ns = sum(kernel["duration_ns"] for kernel in per_kernel.values())
    top_kernels = [
        {
            "kernel_name": kernel_name,
            "count": count,
            "family": classify_kernel_family(kernel_name),
        }
        for kernel_name, count in kernel_counter.most_common(5)
    ]

    inference_like_kernel_count = sum(
        family_counts.get(family, 0)
        for family in ("gemm_like", "attention_like", "gather_like")
    )
    rng_copy_kernel_count = sum(
        family_counts.get(family, 0)
        for family in ("sampling_like", "copy_like")
    )

    return {
        "kernel_id_count": len(per_kernel),
        "total_gpu_time_ns": total_gpu_time_ns,
        "family_counts": dict(sorted(family_counts.items())),
        "family_time_ns": dict(sorted(family_time_ns.items())),
        "inference_like_kernel_count": inference_like_kernel_count,
        "rng_copy_kernel_count": rng_copy_kernel_count,
        "is_rng_copy_only": (
            len(per_kernel) > 0
            and inference_like_kernel_count == 0
            and family_counts.get("other", 0) == 0
            and rng_copy_kernel_count == len(per_kernel)
        ),
        "top_kernels": top_kernels,
    }


NCU_SLICE_VARIANT_SUFFIXES = {
    "basic": "",
    "deep": "_deep",
    "cachevalid": "_cachevalid",
}

DEEP_METRIC_ALIASES_FOR_VARIANT = {
    "deep": (
        "l1_hit_rate",
        "l2_hit_rate",
        "eligible_warps_per_scheduler",
        "tensor_core_pipe_active",
        "warp_stall_long_scoreboard",
        "warp_stall_short_scoreboard",
        "warp_stall_membar",
        "dram_throughput",
    ),
    "cachevalid": (
        "l1_hit_rate",
        "l2_hit_rate",
        "dram_throughput",
    ),
}


def deep_metric_aliases_for_variant(variant: str) -> Tuple[str, ...]:
    return DEEP_METRIC_ALIASES_FOR_VARIANT.get(variant, ())


def metrics_list_for_variant(
    variant: str,
    capabilities: Optional[Dict[str, Any]] = None,
    *,
    extra_metrics: Optional[Sequence[str]] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    base = list(NCU_SLICE_METRICS.split(","))
    alias_keys = deep_metric_aliases_for_variant(variant)
    alias_subset: Dict[str, Any] = {
        key: METRIC_ALIASES[key] for key in alias_keys if key in METRIC_ALIASES
    }
    if alias_subset and capabilities is not None:
        resolution = resolve_metric_aliases(alias_subset, capabilities)
    elif alias_subset:
        resolution = resolve_metric_aliases(
            alias_subset,
            {
                "available_metrics": [
                    candidate
                    for spec in alias_subset.values()
                    for candidate in _metric_alias_candidates(spec)
                ]
            },
        )
    else:
        resolution = {}
    seen = set(base)
    metric_list = list(base)
    for entry in resolution.values():
        for raw_name in entry.get("resolved_raw_metrics", []):
            raw_name_text = str(raw_name).strip()
            if raw_name_text and raw_name_text not in seen:
                metric_list.append(raw_name_text)
                seen.add(raw_name_text)
    if extra_metrics:
        for extra in extra_metrics:
            extra_name = str(extra) if extra is not None else ""
            if extra_name and extra_name not in seen:
                metric_list.append(extra_name)
                seen.add(extra_name)
    return metric_list, resolution


def ncu_slice_cache_path(report_path: Path, variant: str = "basic") -> Path:
    if report_path.name.endswith(".ncu-rep"):
        stem = report_path.name[: -len(".ncu-rep")]
    else:
        stem = report_path.name
    extra = NCU_SLICE_VARIANT_SUFFIXES.get(variant, "")
    if extra and not stem.endswith(extra):
        stem = stem + extra
    return report_path.with_name(stem + ".ncu-slice.json")


def build_ncu_slice_cache(
    report_path: Path,
    *,
    variant: str = "basic",
    capabilities: Optional[Dict[str, Any]] = None,
    metrics_override: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    metrics_list, alias_resolution = metrics_list_for_variant(
        variant,
        capabilities,
        extra_metrics=metrics_override,
    )
    metrics_arg = ",".join(metrics_list)

    raw_to_alias: Dict[str, str] = {}
    for alias_key, entry in alias_resolution.items():
        for raw_name in entry.get("resolved_raw_metrics", []):
            raw_name_text = str(raw_name).strip()
            if raw_name_text:
                raw_to_alias[raw_name_text] = str(alias_key)

    result = run(
        [
            "ncu",
            "--import",
            str(report_path),
            "--csv",
            "--kernel-name-base",
            NCU_KERNEL_NAME_BASE,
            "--rename-kernels",
            "off",
            "--metrics",
            metrics_arg,
        ],
        capture_output=True,
    )

    launches: Dict[str, Dict[str, Any]] = {}
    alias_keys = list(alias_resolution.keys())
    alias_observation: Dict[str, set] = {key: set() for key in alias_resolution.keys()}

    for row in csv.DictReader(io.StringIO(result.stdout)):
        kernel_id = row.get("ID")
        kernel_name = row.get("Kernel Name", "")
        if not kernel_id or not kernel_name:
            continue

        metric_name = row.get("Metric Name", "")
        std_metric_key = NCU_METRIC_ALIASES.get(metric_name)
        alias_key = raw_to_alias.get(metric_name)
        if std_metric_key is None and alias_key is None:
            continue

        launch = launches.setdefault(
            kernel_id,
            {
                "id": kernel_id,
                "kernel_name": kernel_name,
                "family": classify_kernel_family(kernel_name),
                "process_id": row.get("Process ID", ""),
                "process_name": row.get("Process Name", ""),
                "context": row.get("Context", ""),
                "stream": row.get("Stream", ""),
                "device": row.get("Device", ""),
                "cc": row.get("CC", ""),
                "section_name": row.get("Section Name", ""),
                "block_size": row.get("Block Size", ""),
                "grid_size": row.get("Grid Size", ""),
                "duration_ns": None,
                "sm_pct": None,
                "mem_pct": None,
                "warps_pct": None,
                "deep_metric_components": {},
                "deep_metrics": {},
                "deep_metrics_present": {},
            },
        )

        if std_metric_key is not None:
            if std_metric_key == "duration_ns":
                duration_ns = metric_value_to_ns(
                    row.get("Metric Value", ""),
                    row.get("Metric Unit", ""),
                )
                if duration_ns is not None:
                    launch["duration_ns"] = duration_ns
                continue

            numeric_value = metric_value_to_float(row.get("Metric Value", ""))
            if numeric_value is not None:
                launch[std_metric_key] = numeric_value
            continue

        if alias_key is not None:
            numeric_value = metric_value_to_float(row.get("Metric Value", ""))
            if numeric_value is not None:
                components = launch["deep_metric_components"].setdefault(alias_key, {})
                components[str(metric_name)] = numeric_value
                alias_observation[alias_key].add(kernel_id)
            continue

    launch_rows = sorted(
        launches.values(),
        key=lambda row: (
            -(row.get("duration_ns") or 0),
            row["kernel_name"],
            row["id"],
        ),
    )

    for launch in launch_rows:
        deep_metric_components = launch.pop("deep_metric_components", {})
        deep_metrics: Dict[str, Optional[float]] = {}
        deep_metrics_present: Dict[str, bool] = {}
        for alias_key in alias_keys:
            components = deep_metric_components.get(alias_key, {})
            if components:
                deep_metrics[alias_key] = float(sum(float(value) for value in components.values()))
                deep_metrics_present[alias_key] = True
            else:
                deep_metrics[alias_key] = None
                deep_metrics_present[alias_key] = False
        launch["deep_metrics"] = deep_metrics
        launch["deep_metrics_present"] = deep_metrics_present

    family_counts: Dict[str, int] = defaultdict(int)
    family_time_ns: Dict[str, int] = defaultdict(int)
    kernel_groups: Dict[str, Dict[str, Any]] = {}

    for launch in launch_rows:
        family = str(launch["family"])
        duration_ns = int(launch.get("duration_ns") or 0)
        family_counts[family] += 1
        family_time_ns[family] += duration_ns

        group = kernel_groups.setdefault(
            launch["kernel_name"],
            {
                "kernel_name": launch["kernel_name"],
                "family": family,
                "count": 0,
                "total_duration_ns": 0,
                "duration_sample_count": 0,
                "sm_total": 0.0,
                "sm_count": 0,
                "mem_total": 0.0,
                "mem_count": 0,
                "warps_total": 0.0,
                "warps_count": 0,
                "deep_metric_totals": {key: 0.0 for key in alias_keys},
                "deep_metric_counts": {key: 0 for key in alias_keys},
            },
        )
        group["count"] += 1
        if duration_ns > 0:
            group["total_duration_ns"] += duration_ns
            group["duration_sample_count"] += 1
        if launch.get("sm_pct") is not None:
            group["sm_total"] += float(launch["sm_pct"])
            group["sm_count"] += 1
        if launch.get("mem_pct") is not None:
            group["mem_total"] += float(launch["mem_pct"])
            group["mem_count"] += 1
        if launch.get("warps_pct") is not None:
            group["warps_total"] += float(launch["warps_pct"])
            group["warps_count"] += 1
        deep_values = launch.get("deep_metrics") or {}
        for alias_key in alias_keys:
            deep_value = deep_values.get(alias_key)
            if deep_value is None:
                continue
            group["deep_metric_totals"][alias_key] += float(deep_value)
            group["deep_metric_counts"][alias_key] += 1

    kernel_rows: List[Dict[str, Any]] = []
    for kernel_name, group in kernel_groups.items():
        avg_duration_ns = average_or_none(
            float(group["total_duration_ns"]),
            int(group["duration_sample_count"]),
        )
        avg_deep_metrics: Dict[str, Optional[float]] = {}
        for alias_key in alias_keys:
            avg_deep_metrics[alias_key] = average_or_none(
                float(group["deep_metric_totals"][alias_key]),
                int(group["deep_metric_counts"][alias_key]),
            )
        kernel_row: Dict[str, Any] = {
            "kernel_name": kernel_name,
            "family": str(group["family"]),
            "count": int(group["count"]),
            "total_duration_ns": int(group["total_duration_ns"]),
            "avg_duration_ns": int(avg_duration_ns) if avg_duration_ns is not None else None,
            "avg_sm_pct": average_or_none(group["sm_total"], group["sm_count"]),
            "avg_mem_pct": average_or_none(group["mem_total"], group["mem_count"]),
            "avg_warps_pct": average_or_none(group["warps_total"], group["warps_count"]),
        }
        if alias_keys:
            kernel_row["avg_deep_metrics"] = avg_deep_metrics
        kernel_rows.append(kernel_row)

    kernel_rows.sort(
        key=lambda row: (
            -(row.get("total_duration_ns") or 0),
            -(row.get("count") or 0),
            row["kernel_name"],
        )
    )

    metric_presence: List[Dict[str, Any]] = []
    for alias_key, entry in alias_resolution.items():
        raw_name = entry.get("metric_name")
        resolved_raw_metrics = [
            str(metric_name)
            for metric_name in entry.get("resolved_raw_metrics", [])
            if str(metric_name).strip()
        ]
        any_present = bool(alias_observation.get(alias_key))
        metric_presence.append(
            {
                "alias": alias_key,
                "resolved_raw_metric": raw_name,
                "resolved_raw_metrics": resolved_raw_metrics,
                "resolution_mode": str(entry.get("resolution_mode") or "unresolved"),
                "found_in_query_metrics": bool(entry.get("available", False)),
                "actually_present_in_report": any_present,
                "candidates": list(entry.get("candidates", [])),
                "contributor_resolutions": list(entry.get("contributor_resolutions", [])),
            }
        )

    total_gpu_time_ns = sum(int(row.get("duration_ns") or 0) for row in launch_rows)
    report_stat = report_path.stat()
    cache_payload: Dict[str, Any] = {
        "report_path": str(report_path),
        "report_size_bytes": report_stat.st_size,
        "report_mtime_ns": report_stat.st_mtime_ns,
        "cache_schema_version": NCU_SLICE_CACHE_VERSION,
        "variant": variant,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics_list,
        "summary": {
            "kernel_id_count": len(launch_rows),
            "kernel_name_count": len(kernel_rows),
            "total_gpu_time_ns": total_gpu_time_ns,
            "family_counts": dict(sorted(family_counts.items())),
            "family_time_ns": dict(sorted(family_time_ns.items())),
            "top_kernels": kernel_rows[:20],
        },
        "launches": launch_rows,
        "kernels": kernel_rows,
    }
    if metric_presence:
        cache_payload["metric_presence"] = metric_presence
    return cache_payload


def load_ncu_slice_cache(
    report_path: Path,
    refresh: bool = False,
    *,
    variant: str = "basic",
    capabilities: Optional[Dict[str, Any]] = None,
    metrics_override: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    cache_path = ncu_slice_cache_path(report_path, variant=variant)
    report_stat = report_path.stat()

    if not refresh and cache_path.exists():
        cache = read_json(cache_path)
        if (
            int(cache.get("cache_schema_version", -1)) == NCU_SLICE_CACHE_VERSION
            and cache.get("report_path") == str(report_path)
            and int(cache.get("report_size_bytes", -1)) == report_stat.st_size
            and int(cache.get("report_mtime_ns", -1)) == report_stat.st_mtime_ns
            and str(cache.get("variant", "basic")) == variant
        ):
            return cache

    cache = build_ncu_slice_cache(
        report_path,
        variant=variant,
        capabilities=capabilities,
        metrics_override=metrics_override,
    )
    write_json(cache_path, cache)
    return cache


def build_deep_ncu_response_file(
    output_path: Path,
    *,
    kernel_name_regex: str,
    sections: Sequence[str],
    kernel_name_base: str = NCU_KERNEL_NAME_BASE,
    rename_kernels: str = "off",
    extra_metrics: Optional[Sequence[str]] = None,
) -> Path:
    if not kernel_name_regex:
        fail("build_deep_ncu_response_file requires a non-empty kernel_name_regex.")
    if not sections:
        fail("build_deep_ncu_response_file requires at least one section.")
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # NCU response files split on whitespace and do not support quoting;
    # demangled kernel names contain spaces, so --kernel-name-base,
    # --rename-kernels, and --kernel-name must be passed on the command line
    # where the shell handles quoting correctly via argv.  The response file
    # contains only --section and --metrics flags, which are always single
    # whitespace-free tokens.
    lines: List[str] = []
    for section in sections:
        section_text = str(section).strip()
        if not section_text:
            continue
        lines.append("--section")
        lines.append(section_text)
    if extra_metrics:
        joined = ",".join(str(metric).strip() for metric in extra_metrics if str(metric).strip())
        if joined:
            lines.append("--metrics")
            lines.append(joined)

    output_path.write_text("\n".join(lines) + "\n")
    return output_path


def run_nvtx_smoke_test(
    *,
    nvtx_include: str,
    kernel_name_regex: str,
    inference_command: Sequence[str],
    smoke_report_path: Path,
    inference_cwd: Optional[Path] = None,
    inference_env: Optional[Dict[str, str]] = None,
    kernel_name_base: str = NCU_KERNEL_NAME_BASE,
    rename_kernels: str = "off",
) -> Dict[str, Any]:
    if not nvtx_include:
        fail("run_nvtx_smoke_test requires a non-empty NVTX include filter.")
    if not kernel_name_regex:
        fail("run_nvtx_smoke_test requires a non-empty kernel-name regex.")
    if not inference_command:
        fail("run_nvtx_smoke_test requires an inference command to execute.")

    smoke_report_path = Path(smoke_report_path).resolve()
    smoke_report_path.parent.mkdir(parents=True, exist_ok=True)
    smoke_stem = (
        str(smoke_report_path)[: -len(".ncu-rep")]
        if smoke_report_path.name.endswith(".ncu-rep")
        else str(smoke_report_path)
    )
    smoke_actual = Path(smoke_stem + ".ncu-rep")
    if smoke_actual.exists():
        smoke_actual.unlink()

    cmd: List[str] = [
        "ncu",
        "--target-processes",
        "all",
        "--nvtx",
        "--nvtx-include",
        str(nvtx_include),
        "--launch-count",
        "1",
        "--set",
        "basic",
        "--kernel-name-base",
        str(kernel_name_base),
        "--rename-kernels",
        str(rename_kernels),
        "--kernel-name",
        f"regex:{kernel_name_regex}",
        "--force-overwrite",
        "-o",
        smoke_stem,
    ]
    cmd.extend(str(part) for part in inference_command)

    log("Running: " + " ".join(cmd))
    subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=sys.stderr,
        stderr=sys.stderr,
        cwd=str(inference_cwd) if inference_cwd is not None else None,
        env=inference_env or os.environ.copy(),
    )

    if not smoke_actual.exists():
        return {
            "matched_kernel_count": 0,
            "smoke_report_path": str(smoke_actual),
            "nvtx_include": nvtx_include,
            "kernel_name_regex": kernel_name_regex,
            "report_exists": False,
            "coverage_semantics": "nvtx_range_reachability_only",
        }

    summary = summarize_ncu_report(smoke_actual)
    return {
        "matched_kernel_count": int(summary.get("kernel_id_count", 0) or 0),
        "smoke_report_path": str(smoke_actual),
        "nvtx_include": nvtx_include,
        "kernel_name_regex": kernel_name_regex,
        "report_exists": True,
        "coverage_semantics": "nvtx_range_reachability_only",
        "ncu_summary": summary,
    }


def weighted_average(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    total_weight = 0.0
    total_value = 0.0
    for value, weight in pairs:
        numeric_weight = float(weight)
        if numeric_weight <= 0:
            continue
        total_weight += numeric_weight
        total_value += float(value) * numeric_weight
    if total_weight <= 0:
        return None
    return total_value / total_weight


def canonical_kernel_rows_from_cache(cache: Dict[str, Any]) -> List[Dict[str, Any]]:
    total_gpu_time_ns = int(cache.get("summary", {}).get("total_gpu_time_ns", 0) or 0)
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for row in cache.get("kernels", []):
        raw_kernel_name = str(row.get("kernel_name", ""))
        canonical_name = canonicalize_demangled_kernel_name(raw_kernel_name)
        family = classify_kernel_family(canonical_name)
        key = (family, canonical_name)

        entry = grouped.setdefault(
            key,
            {
                "family": family,
                "canonical_kernel_name": canonical_name,
                "raw_kernel_names": [],
                "count": 0,
                "total_duration_ns": 0,
                "duration_sample_count": 0,
                "sm_pairs": [],
                "mem_pairs": [],
                "warps_pairs": [],
            },
        )

        if raw_kernel_name and raw_kernel_name not in entry["raw_kernel_names"]:
            entry["raw_kernel_names"].append(raw_kernel_name)

        count = int(row.get("count") or 0)
        total_duration_ns = int(row.get("total_duration_ns") or 0)
        entry["count"] += count
        entry["total_duration_ns"] += total_duration_ns
        if total_duration_ns > 0:
            entry["duration_sample_count"] += count

        metric_weight = float(total_duration_ns or count or 1)
        if row.get("avg_sm_pct") is not None:
            entry["sm_pairs"].append((float(row["avg_sm_pct"]), metric_weight))
        if ncu_cache_metric_value(row, "avg_mem_pct", "avg_dram_pct") is not None:
            entry["mem_pairs"].append(
                (
                    float(ncu_cache_metric_value(row, "avg_mem_pct", "avg_dram_pct") or 0.0),
                    metric_weight,
                )
            )
        if row.get("avg_warps_pct") is not None:
            entry["warps_pairs"].append((float(row["avg_warps_pct"]), metric_weight))

    canonical_rows: List[Dict[str, Any]] = []
    for entry in grouped.values():
        total_duration_ns = int(entry["total_duration_ns"])
        launch_count = int(entry["count"])
        avg_duration_ns = (
            int(total_duration_ns / launch_count)
            if launch_count > 0 and total_duration_ns > 0
            else None
        )
        canonical_rows.append(
            {
                "family": entry["family"],
                "canonical_kernel_name": entry["canonical_kernel_name"],
                "raw_kernel_names": sorted(entry["raw_kernel_names"]),
                "count": launch_count,
                "total_duration_ns": total_duration_ns,
                "avg_duration_ns": avg_duration_ns,
                "duration_ratio": (
                    float(total_duration_ns) / float(total_gpu_time_ns)
                    if total_gpu_time_ns > 0
                    else 0.0
                ),
                "avg_sm_pct": weighted_average(entry["sm_pairs"]),
                "avg_mem_pct": weighted_average(entry["mem_pairs"]),
                "avg_warps_pct": weighted_average(entry["warps_pairs"]),
            }
        )

    canonical_rows.sort(
        key=lambda row: (
            -(row.get("total_duration_ns") or 0),
            -(row.get("count") or 0),
            str(row.get("canonical_kernel_name", "")),
        )
    )
    return canonical_rows


def deep_kernel_selection_entry_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    canonical_name = str(row.get("canonical_kernel_name") or "").strip()
    if not canonical_name:
        fail("Deep-kernel selection entry is missing canonical_kernel_name.")
    entry: Dict[str, Any] = {
        "family": str(row.get("family") or classify_kernel_family(canonical_name)),
        "canonical_kernel_name": canonical_name,
        "raw_kernel_names": _dedupe_preserve_order(
            [str(name) for name in row.get("raw_kernel_names", [])]
        ),
        "count": int(row.get("count") or 0),
        "total_duration_ns": int(row.get("total_duration_ns") or 0),
        "avg_duration_ns": _parse_optional_int(row.get("avg_duration_ns")),
        "duration_ratio": _optional_float(row.get("duration_ratio")),
    }
    selection_score = _optional_float(row.get("selection_score"))
    if selection_score is not None:
        entry["selection_score"] = selection_score
    return entry


def _normalize_deep_kernel_selection_entry(
    entry: Any,
    *,
    family: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if isinstance(entry, dict):
        canonical_name = str(entry.get("canonical_kernel_name") or "").strip()
        if not canonical_name:
            return None
        raw_kernel_names = _dedupe_preserve_order(
            [str(name) for name in entry.get("raw_kernel_names", [])]
        )
        payload: Dict[str, Any] = {
            "family": str(entry.get("family") or family or classify_kernel_family(canonical_name)),
            "canonical_kernel_name": canonical_name,
            "raw_kernel_names": raw_kernel_names,
            "count": int(entry.get("count") or 0),
            "total_duration_ns": int(entry.get("total_duration_ns") or 0),
            "avg_duration_ns": _parse_optional_int(entry.get("avg_duration_ns")),
            "duration_ratio": _optional_float(entry.get("duration_ratio")),
        }
        selection_score = _optional_float(entry.get("selection_score"))
        if selection_score is not None:
            payload["selection_score"] = selection_score
        return payload

    if isinstance(entry, str):
        canonical_name = regex_literal_to_text(entry).strip()
        if not canonical_name:
            return None
        return {
            "family": str(family or classify_kernel_family(canonical_name)),
            "canonical_kernel_name": canonical_name,
            "raw_kernel_names": [],
            "count": 0,
            "total_duration_ns": 0,
            "avg_duration_ns": None,
            "duration_ratio": None,
        }
    return None


def _merge_deep_kernel_selection_entries(
    entries: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        canonical_name = str(entry.get("canonical_kernel_name") or "").strip()
        if not canonical_name:
            continue
        normalized = deep_kernel_selection_entry_from_row(entry)
        existing = merged.get(canonical_name)
        if existing is None:
            merged[canonical_name] = normalized
            continue

        merged_raw_names = _dedupe_preserve_order(
            [
                *existing.get("raw_kernel_names", []),
                *normalized.get("raw_kernel_names", []),
            ]
        )
        existing["raw_kernel_names"] = merged_raw_names
        if existing.get("family") in {"", "other"} and normalized.get("family"):
            existing["family"] = normalized["family"]
        existing["count"] = max(int(existing.get("count") or 0), int(normalized.get("count") or 0))
        existing["total_duration_ns"] = max(
            int(existing.get("total_duration_ns") or 0),
            int(normalized.get("total_duration_ns") or 0),
        )
        if existing.get("avg_duration_ns") is None and normalized.get("avg_duration_ns") is not None:
            existing["avg_duration_ns"] = normalized.get("avg_duration_ns")
        existing_duration_ratio = _optional_float(existing.get("duration_ratio"))
        normalized_duration_ratio = _optional_float(normalized.get("duration_ratio"))
        if (
            normalized_duration_ratio is not None
            and (
                existing_duration_ratio is None
                or normalized_duration_ratio > existing_duration_ratio
            )
        ):
            existing["duration_ratio"] = normalized_duration_ratio
        existing_selection_score = _optional_float(existing.get("selection_score"))
        normalized_selection_score = _optional_float(normalized.get("selection_score"))
        if (
            normalized_selection_score is not None
            and (
                existing_selection_score is None
                or normalized_selection_score > existing_selection_score
            )
        ):
            existing["selection_score"] = normalized_selection_score

    merged_entries = list(merged.values())
    merged_entries.sort(
        key=lambda row: (
            -(row.get("total_duration_ns") or 0),
            -(row.get("count") or 0),
            str(row.get("canonical_kernel_name", "")),
        )
    )
    return merged_entries


def deep_kernel_selection_entries_from_config(
    kernel_config: Dict[str, Any],
    *,
    source_only: bool = False,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []

    if not source_only:
        core = kernel_config.get("deep_core_kernels", {})
        if isinstance(core, dict):
            for family, family_entries in core.items():
                if not isinstance(family_entries, list):
                    continue
                for entry in family_entries:
                    normalized = _normalize_deep_kernel_selection_entry(
                        entry,
                        family=str(family),
                    )
                    if normalized is not None:
                        entries.append(normalized)

        cache_validation = kernel_config.get("cache_validation_kernels", [])
        if isinstance(cache_validation, list):
            for entry in cache_validation:
                normalized = _normalize_deep_kernel_selection_entry(entry)
                if normalized is not None:
                    entries.append(normalized)

    source_entries = kernel_config.get("deep_source_kernels", [])
    if isinstance(source_entries, list):
        for entry in source_entries:
            normalized = _normalize_deep_kernel_selection_entry(entry)
            if normalized is not None:
                entries.append(normalized)

    return _merge_deep_kernel_selection_entries(entries)


def deep_kernel_selection_entries_by_canonical_name(
    entries: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    return {
        str(entry.get("canonical_kernel_name") or "").strip(): entry
        for entry in entries
        if str(entry.get("canonical_kernel_name") or "").strip()
    }


def deep_kernel_selection_summary(
    entries: Sequence[Dict[str, Any]],
) -> Dict[str, int]:
    unique_canonical_names = {
        str(entry.get("canonical_kernel_name") or "").strip()
        for entry in entries
        if str(entry.get("canonical_kernel_name") or "").strip()
    }
    unique_raw_names = {
        str(raw_name).strip()
        for entry in entries
        for raw_name in entry.get("raw_kernel_names", [])
        if str(raw_name).strip()
    }
    predicted_launch_match_count = sum(int(entry.get("count") or 0) for entry in entries)
    return {
        "selected_canonical_kernel_count": len(unique_canonical_names),
        "known_raw_kernel_name_count": len(unique_raw_names),
        "predicted_launch_match_count": predicted_launch_match_count,
    }


def _kernel_regex_fragment_from_canonical_name(canonical_name: str) -> str:
    fragments: List[str] = []
    for char in str(canonical_name):
        if char == ",":
            fragments.append(r",\s*")
        elif char.isspace():
            fragments.append(r"\ ")
        else:
            fragments.append(re.escape(char))

    pattern = "".join(fragments)
    if canonical_name.startswith("__mye") and "_kdag_" in canonical_name:
        pattern = pattern.replace(
            "_kdag_",
            r"_kdag(?:_0x[0-9a-fA-F]+)?_",
        )
    if canonical_name.startswith("__myl_"):
        pattern += r"(?:_0x[0-9a-fA-F]+)*"
    return pattern


def compile_deep_kernel_name_regex(
    entries: Sequence[Dict[str, Any]],
) -> str:
    patterns: List[str] = []
    for entry in entries:
        raw_kernel_names = _dedupe_preserve_order(
            [str(name) for name in entry.get("raw_kernel_names", [])]
        )
        if raw_kernel_names:
            patterns.extend(re.escape(raw_kernel_name) for raw_kernel_name in raw_kernel_names)
            continue
        canonical_name = str(entry.get("canonical_kernel_name") or "").strip()
        if canonical_name:
            patterns.append(_kernel_regex_fragment_from_canonical_name(canonical_name))

    patterns = _dedupe_preserve_order(patterns)
    if not patterns:
        return ""
    if len(patterns) == 1:
        return "^" + patterns[0] + "$"
    return "^(?:" + "|".join(patterns) + ")$"


def deep_kernel_capture_coverage(
    selected_entries: Sequence[Dict[str, Any]],
    slice_cache: Dict[str, Any],
) -> Dict[str, Any]:
    captured_rows = canonical_kernel_rows_from_cache(slice_cache)
    captured_rows_by_name = {
        str(row.get("canonical_kernel_name") or ""): row
        for row in captured_rows
    }
    return deep_kernel_capture_coverage_from_captured_rows(
        selected_entries,
        captured_rows_by_name,
    )


def deep_kernel_capture_coverage_from_captured_rows(
    selected_entries: Sequence[Dict[str, Any]],
    captured_rows_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    selected_canonical_names = {
        str(entry.get("canonical_kernel_name") or "").strip()
        for entry in selected_entries
        if str(entry.get("canonical_kernel_name") or "").strip()
    }
    if not selected_canonical_names:
        return {
            "captured_canonical_kernel_count": 0,
            "captured_launch_count": 0,
            "captured_selected_canonical_kernels": [],
            "missing_selected_canonical_kernels": [],
        }

    captured_selected = sorted(
        canonical_name
        for canonical_name in selected_canonical_names
        if canonical_name in captured_rows_by_name
    )
    missing_selected = sorted(selected_canonical_names.difference(captured_selected))
    captured_launch_count = sum(
        int(captured_rows_by_name[canonical_name].get("count") or 0)
        for canonical_name in captured_selected
    )
    return {
        "captured_canonical_kernel_count": len(captured_selected),
        "captured_launch_count": captured_launch_count,
        "captured_selected_canonical_kernels": captured_selected,
        "missing_selected_canonical_kernels": missing_selected,
    }


def deep_kernel_capture_coverage_from_caches(
    selected_entries: Sequence[Dict[str, Any]],
    slice_caches: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    captured_rows_by_name: Dict[str, Dict[str, Any]] = {}
    for slice_cache in slice_caches:
        for row in canonical_kernel_rows_from_cache(slice_cache):
            canonical_name = str(row.get("canonical_kernel_name") or "").strip()
            if not canonical_name:
                continue
            existing = captured_rows_by_name.get(canonical_name)
            if existing is None:
                captured_rows_by_name[canonical_name] = row
                continue
            row_sort_key = (
                int(row.get("count") or 0),
                int(row.get("total_duration_ns") or 0),
                str(row.get("canonical_kernel_name") or ""),
            )
            existing_sort_key = (
                int(existing.get("count") or 0),
                int(existing.get("total_duration_ns") or 0),
                str(existing.get("canonical_kernel_name") or ""),
            )
            if row_sort_key > existing_sort_key:
                captured_rows_by_name[canonical_name] = row

    return deep_kernel_capture_coverage_from_captured_rows(
        selected_entries,
        captured_rows_by_name,
    )


def resolve_precision_decode_selection_metadata(precision: str) -> Dict[str, Any]:
    metadata_path = precision_reports_dir(precision) / "decode_ncu_probe_metadata.json"
    metadata = read_json(metadata_path)
    if metadata:
        return metadata

    config = load_run_config(precision)
    phase_profile = config.get("profiles", {}).get("decode", {})
    if isinstance(phase_profile, dict):
        selection = phase_profile.get("ncu_iteration_selection")
        if isinstance(selection, dict) and selection:
            return {
                "decode_steady_state_iteration_selection": copy.deepcopy(selection),
                "actual_output_token_count": phase_profile.get("ncu_actual_output_token_count"),
            }
    return {}


def resolve_precision_decode_iteration(
    precision: str,
    explicit_iteration: Optional[int] = None,
) -> int:
    if explicit_iteration is not None:
        return int(explicit_iteration)

    metadata = resolve_precision_decode_selection_metadata(precision)
    selection = metadata.get("decode_steady_state_iteration_selection", {})
    representative = (
        selection.get("representative_iteration")
        or metadata.get("representative")
    )
    if representative is None:
        fail(
            f"Decode representative iteration is unavailable for precision {precision}. "
            "Expected decode_ncu_probe_metadata.json from Phase 1."
        )
    return int(representative)


def resolve_basic_ncu_report_path(
    precision: str,
    phase: str,
    *,
    decode_iteration: Optional[int] = None,
) -> Tuple[Path, Optional[int]]:
    config = load_run_config(precision)
    phase_profile = config.get("profiles", {}).get(phase, {})
    selected_iteration: Optional[int] = None

    if phase == "decode":
        selected_iteration = resolve_precision_decode_iteration(precision, decode_iteration)
        if isinstance(phase_profile, dict) and phase_profile.get("ncu_mode") == DECODE_STEADY_STATE_MODE:
            iteration_reports = decode_iteration_reports_from_phase_profile(phase_profile)
            report_path = iteration_reports.get(selected_iteration)
            if report_path is None:
                report_path = (
                    precision_reports_dir(precision)
                    / f"decode_iter{int(selected_iteration):03d}.ncu-rep"
                )
            return report_path.resolve(), selected_iteration

        fallback = (
            precision_reports_dir(precision)
            / f"decode_iter{int(selected_iteration):03d}.ncu-rep"
        )
        return fallback.resolve(), selected_iteration

    if isinstance(phase_profile, dict) and phase_profile.get("ncu_rep"):
        return Path(str(phase_profile["ncu_rep"])).resolve(), None
    return (precision_reports_dir(precision) / "prefill.ncu-rep").resolve(), None


def load_basic_ncu_slice_cache(
    precision: str,
    phase: str,
    *,
    decode_iteration: Optional[int] = None,
    refresh_cache: bool = False,
) -> Dict[str, Any]:
    report_path, selected_iteration = resolve_basic_ncu_report_path(
        precision,
        phase,
        decode_iteration=decode_iteration,
    )
    if not report_path.exists():
        phase_suffix = (
            f"decode iteration {selected_iteration}"
            if phase == "decode"
            else phase
        )
        fail(
            f"Missing basic-set Nsight Compute report for precision {precision} ({phase_suffix}): "
            f"{report_path}"
        )

    return {
        "precision": precision,
        "phase": phase,
        "iteration": selected_iteration,
        "report_path": report_path,
        "slice_cache": load_ncu_slice_cache(report_path, refresh=refresh_cache),
    }


def extract_tensorrt_version_from_packages(packages: Sequence[str]) -> Optional[str]:
    for package_line in packages:
        match = re.search(r"libnvinfer-bin\s+([0-9][^\s]*)", str(package_line))
        if match is not None:
            return match.group(1)
    return None


def collect_existing_build_versions(config: Dict[str, Any]) -> Dict[str, Any]:
    versions: Dict[str, Any] = {}
    target_preflight = config.get("target_preflight", {})
    engine_build = config.get("engine_build", {})

    if isinstance(target_preflight, dict):
        tensorrt_version = extract_tensorrt_version_from_packages(
            target_preflight.get("tensorrt_packages", [])
            if isinstance(target_preflight.get("tensorrt_packages"), list)
            else []
        )
        if tensorrt_version:
            versions["tensorrt_version"] = tensorrt_version

        nvcc_version = str(target_preflight.get("nvcc_version", "") or "")
        cuda_match = re.search(r"release\s+([0-9.]+)", nvcc_version)
        if cuda_match is not None:
            versions.setdefault("cuda_version", cuda_match.group(1))

    repo_root_text = None
    for candidate in (
        engine_build.get("repo_root") if isinstance(engine_build, dict) else None,
        target_preflight.get("repo_root") if isinstance(target_preflight, dict) else None,
        config.get("edge_llm", {}).get("repo_root")
        if isinstance(config.get("edge_llm"), dict)
        else None,
    ):
        if candidate:
            repo_root_text = str(candidate)
            break

    if repo_root_text:
        repo_root = Path(repo_root_text).expanduser().resolve()
        versions["edge_llm_repo_root"] = str(repo_root)
        try:
            commit_output = run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                check=False,
            )
        except FileNotFoundError:
            commit_output = None
        if commit_output is not None and commit_output.returncode == 0:
            commit_hash = (commit_output.stdout or "").strip()
            if commit_hash:
                versions["edge_llm_git_commit"] = commit_hash

    return versions


def build_family_aggregates(
    phase: str,
    precision: str,
    canonical_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows_by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in canonical_rows:
        rows_by_family[str(row.get("family", "other"))].append(row)

    aggregates: List[Dict[str, Any]] = []
    for family in NCU_FAMILIES:
        family_rows = rows_by_family.get(family, [])
        duration_ns = sum(int(row.get("total_duration_ns") or 0) for row in family_rows)
        total_duration_ratio = sum(float(row.get("duration_ratio") or 0.0) for row in family_rows)

        sm_pairs = [
            (float(row["avg_sm_pct"]), float(row.get("total_duration_ns") or row.get("count") or 1))
            for row in family_rows
            if row.get("avg_sm_pct") is not None
        ]
        mem_pairs = [
            (float(row["avg_mem_pct"]), float(row.get("total_duration_ns") or row.get("count") or 1))
            for row in family_rows
            if row.get("avg_mem_pct") is not None
        ]
        warps_pairs = [
            (float(row["avg_warps_pct"]), float(row.get("total_duration_ns") or row.get("count") or 1))
            for row in family_rows
            if row.get("avg_warps_pct") is not None
        ]

        aggregates.append(
            {
                "phase": phase,
                "precision": precision,
                "family": family,
                "kernel_count": len(family_rows),
                "duration_ns": duration_ns,
                "duration_ratio": total_duration_ratio,
                "weighted_mean_sm_pct": weighted_average(sm_pairs),
                "weighted_mean_mem_pct": weighted_average(mem_pairs),
                "weighted_mean_warps_pct": weighted_average(warps_pairs),
            }
        )

    return aggregates


def build_nvtx_op_aggregates(
    precision: str,
    phase: str,
    canonical_rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], bool]:
    precision_total_duration_ns = sum(
        int(row.get("total_duration_ns") or 0)
        for row in canonical_rows
    )
    config = load_run_config(precision)
    phase_profile = config.get("profiles", {}).get(phase, {})
    sqlite_candidate = None
    if isinstance(phase_profile, dict) and phase_profile.get("nsys_sqlite"):
        sqlite_candidate = Path(str(phase_profile["nsys_sqlite"])).resolve()
    else:
        sqlite_candidate = (precision_reports_dir(precision) / f"{phase}.sqlite").resolve()

    if sqlite_candidate is None or not sqlite_candidate.exists():
        return [], False

    canonical_lookup = {
        str(row.get("canonical_kernel_name")): row
        for row in canonical_rows
    }
    nvtx_patterns = {
        "attention": ("attention",),
        "mlp": ("mlp",),
        "norm": ("norm", "layernorm", "rmsnorm"),
        "kv-cache": ("kv", "kvcache", "kv_cache", "paged_kv"),
    }

    with sqlite3.connect(str(sqlite_candidate)) as connection:
        connection.row_factory = sqlite3.Row
        if not sqlite_table_exists(connection, "NVTX_EVENTS"):
            return [], False
        if not sqlite_table_exists(connection, "CUPTI_ACTIVITY_KIND_KERNEL"):
            return [], False

        nvtx_rows = list(
            connection.execute(
                """
                SELECT start, end, text
                FROM NVTX_EVENTS
                WHERE text IS NOT NULL AND end IS NOT NULL
                ORDER BY start
                """
            ).fetchall()
        )
        intervals_by_op: Dict[str, List[Tuple[int, int]]] = {key: [] for key in nvtx_patterns}
        for row in nvtx_rows:
            text = str(row["text"])
            lowered = text.lower()
            for op_name, tokens in nvtx_patterns.items():
                if any(token in lowered for token in tokens):
                    intervals_by_op[op_name].append((int(row["start"]), int(row["end"])))

        if not any(intervals_by_op.values()):
            return [], False

        kernel_rows = list(
            connection.execute(
                """
                SELECT
                    kernel.start AS start,
                    kernel.end AS end,
                    COALESCE(demangled.value, short_name.value, '<unknown>') AS kernel_name
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
                LEFT JOIN StringIds AS demangled ON kernel.demangledName = demangled.id
                LEFT JOIN StringIds AS short_name ON kernel.shortName = short_name.id
                """
            ).fetchall()
        )

    aggregates: List[Dict[str, Any]] = []
    for op_name, intervals in intervals_by_op.items():
        if not intervals:
            continue

        duration_by_kernel: Dict[str, int] = defaultdict(int)
        for kernel_row in kernel_rows:
            kernel_start = int(kernel_row["start"])
            kernel_end = int(kernel_row["end"])
            if kernel_end <= kernel_start:
                continue

            overlap_ns = 0
            for interval_start, interval_end in intervals:
                clipped_start = max(kernel_start, interval_start)
                clipped_end = min(kernel_end, interval_end)
                overlap_ns += max(0, clipped_end - clipped_start)
            if overlap_ns <= 0:
                continue

            canonical_name = canonicalize_demangled_kernel_name(str(kernel_row["kernel_name"]))
            duration_by_kernel[canonical_name] += overlap_ns

        if not duration_by_kernel:
            continue

        duration_ns = sum(duration_by_kernel.values())
        sm_pairs: List[Tuple[float, float]] = []
        mem_pairs: List[Tuple[float, float]] = []
        warps_pairs: List[Tuple[float, float]] = []
        matched_kernel_count = 0

        for canonical_name, kernel_duration_ns in duration_by_kernel.items():
            source_row = canonical_lookup.get(canonical_name)
            if source_row is None:
                continue
            matched_kernel_count += 1
            weight = float(kernel_duration_ns)
            if source_row.get("avg_sm_pct") is not None:
                sm_pairs.append((float(source_row["avg_sm_pct"]), weight))
            if source_row.get("avg_mem_pct") is not None:
                mem_pairs.append((float(source_row["avg_mem_pct"]), weight))
            if source_row.get("avg_warps_pct") is not None:
                warps_pairs.append((float(source_row["avg_warps_pct"]), weight))

        aggregates.append(
            {
                "phase": phase,
                "precision": precision,
                "nvtx_op": op_name,
                "kernel_count": matched_kernel_count,
                "duration_ns": duration_ns,
                "duration_ratio": (
                    float(duration_ns) / float(precision_total_duration_ns)
                    if precision_total_duration_ns > 0
                    else 0.0
                ),
                "weighted_mean_sm_pct": weighted_average(sm_pairs),
                "weighted_mean_mem_pct": weighted_average(mem_pairs),
                "weighted_mean_warps_pct": weighted_average(warps_pairs),
            }
        )

    aggregates.sort(key=lambda row: (row["precision"], row["nvtx_op"]))
    return aggregates, True


def parse_selection_weights_arg(weights_text: Optional[str]) -> Dict[str, float]:
    default_weights = {
        "duration_ratio": 1.0,
        "sm_pct": 1.0,
        "mem_pct": 1.0,
        "warps_pct": 1.0,
    }
    if not weights_text:
        return default_weights

    try:
        payload = json.loads(weights_text)
    except json.JSONDecodeError as exc:
        fail(f"--weights must be valid JSON. {exc}")

    if not isinstance(payload, dict):
        fail("--weights must be a JSON object keyed by selection-score component.")

    weights = dict(default_weights)
    for key, value in payload.items():
        if key not in default_weights:
            fail(
                "--weights keys must be one of: "
                + ", ".join(sorted(default_weights))
            )
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            fail(f"--weights[{key!r}] must be numeric. Got: {value!r}")
        if numeric_value < 0:
            fail(f"--weights[{key!r}] must be non-negative. Got: {numeric_value}")
        weights[key] = numeric_value

    return weights


def normalize_selection_component(component_key: str, delta_value: Optional[float]) -> Optional[float]:
    if delta_value is None:
        return None
    if component_key == "duration_ratio":
        return abs(float(delta_value))
    return abs(float(delta_value)) / 100.0

def ns_to_ms_text(value: Optional[int]) -> str:
    if value is None:
        return "-"
    return f"{value / 1_000_000.0:.3f}"


def pct_text(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def truncate_text(value: str, max_len: int) -> str:
    if len(value) <= max_len:
        return value
    if max_len <= 3:
        return value[:max_len]
    return value[: max_len - 3] + "..."


def print_table(rows: Sequence[Dict[str, Any]], columns: Sequence[Tuple[str, str]]) -> None:
    widths = []
    for key, header in columns:
        width = len(header)
        for row in rows:
            width = max(width, len(str(row.get(key, ""))))
        widths.append(width)

    header_line = "  ".join(header.ljust(width) for (_, header), width in zip(columns, widths))
    print(header_line)
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  ".join(
                str(row.get(key, "")).ljust(width)
                for (key, _), width in zip(columns, widths)
            )
        )


def _inspect_ncu_compare(config: Dict[str, Any], args: argparse.Namespace) -> int:
    profiles = config.get("profiles", {})
    prefill_profile = profiles.get("prefill", {})
    decode_profile = profiles.get("decode", {})

    prefill_rep = prefill_profile.get("ncu_rep")
    if not prefill_rep:
        fail("Prefill Nsight Compute report is not registered. Run script 08 first.")
    prefill_path = Path(str(prefill_rep)).resolve()
    if not prefill_path.exists():
        fail(f"Prefill Nsight Compute report not found: {prefill_path}")

    if decode_profile.get("ncu_mode") == DECODE_STEADY_STATE_MODE:
        iteration_reports = decode_iteration_reports_from_phase_profile(decode_profile)
        representative = decode_profile.get("ncu_representative_iteration")
        chosen = args.compare_iteration if args.compare_iteration is not None else representative
        if chosen is None:
            fail("No representative decode iteration registered; pass --compare-iteration.")
        if int(chosen) not in iteration_reports:
            fail(
                f"Decode iteration {chosen} is not registered. "
                f"Available: {', '.join(str(v) for v in sorted(iteration_reports))}"
            )
        decode_path = iteration_reports[int(chosen)]
        compare_label = f"decode_iter{int(chosen):03d}"
    else:
        decode_rep = decode_profile.get("ncu_rep")
        if not decode_rep:
            fail("Decode Nsight Compute report is not registered. Run script 10 first.")
        decode_path = Path(str(decode_rep)).resolve()
        compare_label = "decode"
    if not decode_path.exists():
        fail(f"Decode Nsight Compute report not found: {decode_path}")

    prefill_cache = load_ncu_slice_cache(prefill_path, refresh=args.refresh_cache)
    decode_cache = load_ncu_slice_cache(decode_path, refresh=args.refresh_cache)

    prefill_total_ns = int(prefill_cache.get("summary", {}).get("total_gpu_time_ns") or 0) or 1
    decode_total_ns = int(decode_cache.get("summary", {}).get("total_gpu_time_ns") or 0) or 1

    merged: Dict[str, Dict[str, Any]] = {}
    for kernel in prefill_cache.get("kernels", []):
        name = str(kernel.get("kernel_name", ""))
        merged.setdefault(
            name,
            {
                "kernel_name": name,
                "family": kernel.get("family", "-"),
                "pf_count": 0,
                "pf_total_ns": 0,
                "dec_count": 0,
                "dec_total_ns": 0,
            },
        )
        merged[name]["pf_count"] = int(kernel.get("count") or 0)
        merged[name]["pf_total_ns"] = int(kernel.get("total_duration_ns") or 0)
    for kernel in decode_cache.get("kernels", []):
        name = str(kernel.get("kernel_name", ""))
        entry = merged.setdefault(
            name,
            {
                "kernel_name": name,
                "family": kernel.get("family", "-"),
                "pf_count": 0,
                "pf_total_ns": 0,
                "dec_count": 0,
                "dec_total_ns": 0,
            },
        )
        entry["dec_count"] = int(kernel.get("count") or 0)
        entry["dec_total_ns"] = int(kernel.get("total_duration_ns") or 0)
        if entry["family"] == "-":
            entry["family"] = kernel.get("family", "-")

    family_filter = None if args.family == "all" else args.family
    name_filter = (args.name_contains or "").lower()

    def include(entry: Dict[str, Any]) -> bool:
        if family_filter and entry.get("family") != family_filter:
            return False
        if name_filter and name_filter not in entry["kernel_name"].lower():
            return False
        return True

    rows_sorted = sorted(
        (entry for entry in merged.values() if include(entry)),
        key=lambda r: -(int(r["pf_total_ns"]) + int(r["dec_total_ns"])),
    )[: args.limit]

    if args.format == "json":
        payload = []
        for entry in rows_sorted:
            payload.append(
                {
                    "kernel_name": entry["kernel_name"],
                    "family": entry["family"],
                    "prefill": {
                        "count": entry["pf_count"],
                        "total_duration_ns": entry["pf_total_ns"],
                        "pct_of_phase": (entry["pf_total_ns"] / prefill_total_ns) * 100,
                    },
                    compare_label: {
                        "count": entry["dec_count"],
                        "total_duration_ns": entry["dec_total_ns"],
                        "pct_of_phase": (entry["dec_total_ns"] / decode_total_ns) * 100,
                    },
                }
            )
        print(json.dumps(payload, indent=2))
        return 0

    print(f"prefill report: {prefill_path}")
    print(f"{compare_label} report: {decode_path}")
    print("")

    table_rows = []
    for entry in rows_sorted:
        pf_pct = (entry["pf_total_ns"] / prefill_total_ns) * 100
        dc_pct = (entry["dec_total_ns"] / decode_total_ns) * 100
        table_rows.append(
            {
                "family": entry["family"],
                "pf_count": entry["pf_count"] or "-",
                "pf_ms": ns_to_ms_text(entry["pf_total_ns"]) if entry["pf_total_ns"] else "-",
                "pf_pct": f"{pf_pct:.2f}" if entry["pf_total_ns"] else "-",
                "dec_count": entry["dec_count"] or "-",
                "dec_ms": ns_to_ms_text(entry["dec_total_ns"]) if entry["dec_total_ns"] else "-",
                "dec_pct": f"{dc_pct:.2f}" if entry["dec_total_ns"] else "-",
                "kernel_name": truncate_text(entry["kernel_name"], 80),
            }
        )

    print_table(
        table_rows,
        (
            ("family", "family"),
            ("pf_count", "pf_n"),
            ("pf_ms", "pf_ms"),
            ("pf_pct", "pf_%"),
            ("dec_count", f"{compare_label}_n"),
            ("dec_ms", f"{compare_label}_ms"),
            ("dec_pct", f"{compare_label}_%"),
            ("kernel_name", "kernel_name"),
        ),
    )
    return 0


def _resolve_inspect_phase_profile_section(
    phase_profile: Dict[str, Any],
    variant: str,
) -> Optional[Dict[str, Any]]:
    if variant == "basic":
        return phase_profile if isinstance(phase_profile, dict) else None
    if not isinstance(phase_profile, dict):
        return None
    section_key = "cache_validation" if variant == "cachevalid" else variant
    section = phase_profile.get(section_key)
    return section if isinstance(section, dict) else None


def _resolve_inspect_iteration_reports(
    section: Dict[str, Any],
) -> Dict[int, Path]:
    raw_reports = section.get("ncu_iteration_reports") or section.get("iteration_reports")
    resolved: Dict[int, Path] = {}
    if isinstance(raw_reports, dict):
        for iteration_key, report_path in raw_reports.items():
            try:
                iteration = int(iteration_key)
            except (TypeError, ValueError):
                continue
            if not report_path:
                continue
            resolved[iteration] = Path(str(report_path)).resolve()
        if resolved:
            return resolved
    iterations_block = section.get("iterations")
    if isinstance(iterations_block, dict):
        for iteration_key, entry in iterations_block.items():
            try:
                iteration = int(iteration_key)
            except (TypeError, ValueError):
                continue
            if not isinstance(entry, dict):
                continue
            report_value = entry.get("ncu_rep") or entry.get("report_path")
            if not report_value:
                continue
            resolved[iteration] = Path(str(report_value)).resolve()
    return resolved


def inspect_ncu_command(args: argparse.Namespace) -> int:
    config = load_run_config()

    if args.view == "compare":
        return _inspect_ncu_compare(config, args)

    variant = getattr(args, "variant", "basic") or "basic"

    report_path: Optional[Path] = None
    phase_profile = config.get("profiles", {}).get(args.phase or "")
    section = _resolve_inspect_phase_profile_section(phase_profile, variant)
    steady_state_context: Optional[Dict[str, Any]] = None
    selected_iteration: Optional[int] = None

    if args.report:
        report_path = Path(args.report).resolve()
        if args.iteration is not None:
            selected_iteration = int(args.iteration)
    else:
        if not isinstance(section, dict):
            if variant != "basic":
                fail(
                    f"No '{variant}' Nsight Compute capture registered for phase '{args.phase}'. "
                    "Run the corresponding deep/cache-validation stage first or pass --report."
                )
        section_dict = section if isinstance(section, dict) else {}
        if (
            args.phase == "decode"
            and (
                section_dict.get("ncu_mode") == DECODE_STEADY_STATE_MODE
                or _resolve_inspect_iteration_reports(section_dict)
            )
        ):
            iteration_reports = _resolve_inspect_iteration_reports(section_dict)
            if not iteration_reports and variant == "basic":
                iteration_reports = decode_iteration_reports_from_phase_profile(section_dict)
            iteration_selection = copy.deepcopy(section_dict.get("ncu_iteration_selection", {}))
            sampled_iterations = sorted(iteration_reports.keys())
            representative_iteration = iteration_selection.get("representative_iteration")
            if representative_iteration is None:
                representative_iteration = section_dict.get("ncu_representative_iteration")
            if representative_iteration is None:
                representative_iteration = section_dict.get("representative_iteration")

            selected_iteration = int(args.iteration) if args.iteration is not None else representative_iteration
            if selected_iteration is None:
                fail(
                    "No representative decode steady-state iteration is registered. "
                    "Rerun the decode NCU profiling step."
                )
            if selected_iteration not in iteration_reports:
                fail(
                    f"Decode steady-state NCU report for iteration {selected_iteration} is not registered. "
                    f"Available iterations: {', '.join(str(value) for value in sampled_iterations) or 'none'}"
                )

            report_path = iteration_reports[selected_iteration]
            steady_state_context = {
                "ncu_mode": DECODE_STEADY_STATE_MODE,
                "sampled_iterations": sampled_iterations,
                "representative_iteration": representative_iteration,
                "selected_iteration": selected_iteration,
                "summary_json": section_dict.get("ncu_steady_state_summary_json"),
                "variant": variant,
            }
        else:
            if args.iteration is not None:
                fail(
                    "--iteration is only supported for registered decode steady-state NCU profiles "
                    "or with an explicit --report."
                )
            ncu_rep_value = section_dict.get("ncu_rep") if section_dict else None
            if ncu_rep_value:
                report_path = Path(str(ncu_rep_value)).resolve()

    if report_path is None:
        if args.phase:
            fail(
                f"No registered Nsight Compute report is recorded for phase '{args.phase}' (variant={variant}). "
                "Pass --report explicitly or rerun the corresponding profiling step."
            )
        fail("Provide --report or --phase for a registered Nsight Compute report.")
    if not report_path.exists():
        fail(f"Nsight Compute report not found: {report_path}")

    capabilities_payload: Optional[Dict[str, Any]] = None
    if variant != "basic":
        capabilities_path = precision_reports_dir(read_active_precision()) / "ncu_capabilities.json"
        if capabilities_path.exists():
            capabilities_payload = read_json(capabilities_path)

    cache = load_ncu_slice_cache(
        report_path,
        refresh=args.refresh_cache,
        variant=variant,
        capabilities=capabilities_payload,
    )

    family_filter = None if args.family == "all" else args.family
    name_filter = (args.name_contains or "").lower()

    def include_row(row: Dict[str, Any]) -> bool:
        if family_filter and row.get("family") != family_filter:
            return False
        if name_filter and name_filter not in str(row.get("kernel_name", "")).lower():
            return False
        return True

    if args.view == "summary":
        summary = cache["summary"]
        family_counts = summary.get("family_counts", {})
        family_time_ns = summary.get("family_time_ns", {})
        rows = []
        for family in NCU_FAMILIES:
            if family_filter and family != family_filter:
                continue
            count = int(family_counts.get(family, 0))
            total_ns = int(family_time_ns.get(family, 0))
            if count == 0 and total_ns == 0:
                continue
            rows.append(
                {
                    "family": family,
                    "count": count,
                    "total_ms": ns_to_ms_text(total_ns),
                }
            )

        if args.format == "json":
            payload = {
                "report_path": str(report_path),
                "cache_path": str(ncu_slice_cache_path(report_path, variant=variant)),
                "variant": variant,
                "summary": summary,
            }
            if cache.get("metric_presence"):
                payload["metric_presence"] = cache.get("metric_presence")
            if steady_state_context is not None:
                payload.update(steady_state_context)
            print(json.dumps(payload, indent=2))
            return 0

        if steady_state_context is not None:
            print(f"ncu_mode: {steady_state_context['ncu_mode']}")
            print(
                "sampled iterations: "
                + ", ".join(str(value) for value in steady_state_context["sampled_iterations"])
            )
            print(f"representative iteration: {steady_state_context['representative_iteration']}")
            print(f"selected iteration: {steady_state_context['selected_iteration']}")
            print(f"steady-state summary: {steady_state_context.get('summary_json', '-')}")
            print("")
        print(f"variant: {variant}")
        print(f"report: {report_path}")
        print(f"cache:  {ncu_slice_cache_path(report_path, variant=variant)}")
        print(f"launches: {summary.get('kernel_id_count', 0)}")
        print(f"kernel names: {summary.get('kernel_name_count', 0)}")
        print(f"total gpu time (ms): {ns_to_ms_text(summary.get('total_gpu_time_ns'))}")
        print("")
        if rows:
            print("family breakdown:")
            print_table(rows, (("family", "family"), ("count", "count"), ("total_ms", "total_ms")))
            print("")

        top_rows = []
        for row in cache["kernels"]:
            if not include_row(row):
                continue
            top_rows.append(
                {
                    "family": row["family"],
                    "count": row["count"],
                    "total_ms": ns_to_ms_text(row.get("total_duration_ns")),
                    "avg_ms": ns_to_ms_text(row.get("avg_duration_ns")),
                    "name": truncate_text(str(row["kernel_name"]), 90),
                }
            )
            if len(top_rows) >= args.limit:
                break

        if top_rows:
            print("top kernels by total gpu time:")
            print_table(
                top_rows,
                (
                    ("family", "family"),
                    ("count", "count"),
                    ("total_ms", "total_ms"),
                    ("avg_ms", "avg_ms"),
                    ("name", "kernel_name"),
                ),
            )
        return 0

    items = cache["kernels"] if args.view == "kernels" else cache["launches"]
    filtered = [row for row in items if include_row(row)]

    sort_key = args.sort

    def sort_value(row: Dict[str, Any]) -> Any:
        metric_value: Optional[float]
        if sort_key == "count":
            return -(row.get("count") or 0)
        if sort_key == "total_ms":
            return -(row.get("total_duration_ns") or 0)
        if sort_key == "avg_ms":
            return -(row.get("avg_duration_ns") or row.get("duration_ns") or 0)
        if sort_key == "sm_pct":
            metric_value = row.get("avg_sm_pct") if args.view == "kernels" else row.get("sm_pct")
            return -(metric_value if metric_value is not None else -1)
        if sort_key in {"mem_pct", "dram_pct"}:
            metric_value = (
                ncu_cache_metric_value(row, "avg_mem_pct", "avg_dram_pct")
                if args.view == "kernels"
                else ncu_cache_metric_value(row, "mem_pct", "dram_pct")
            )
            return -(metric_value if metric_value is not None else -1)
        if sort_key == "warps_pct":
            metric_value = row.get("avg_warps_pct") if args.view == "kernels" else row.get("warps_pct")
            return -(metric_value if metric_value is not None else -1)
        if sort_key == "id":
            return int(row.get("id") or 0)
        return -(row.get("total_duration_ns") or row.get("duration_ns") or 0)

    filtered.sort(key=lambda row: (sort_value(row), str(row.get("kernel_name", "")), str(row.get("id", ""))))
    filtered = filtered[: args.limit]

    if args.format == "json":
        print(json.dumps(filtered, indent=2))
        return 0

    if args.view == "kernels":
        deep_metric_columns: List[Tuple[str, str]] = []
        if variant != "basic":
            deep_aliases_in_use = list(deep_metric_aliases_for_variant(variant))
            if deep_aliases_in_use:
                priority = (
                    "l2_hit_rate",
                    "l1_hit_rate",
                    "tensor_core_pipe_active",
                    "eligible_warps_per_scheduler",
                    "warp_stall_long_scoreboard",
                )
                ordered = [alias for alias in priority if alias in deep_aliases_in_use]
                ordered.extend(
                    alias for alias in deep_aliases_in_use if alias not in ordered
                )
                deep_metric_columns = [(alias, alias) for alias in ordered]
        rows = [
            {
                "family": row["family"],
                "count": row["count"],
                "total_ms": ns_to_ms_text(row.get("total_duration_ns")),
                "avg_ms": ns_to_ms_text(row.get("avg_duration_ns")),
                "sm_pct": pct_text(row.get("avg_sm_pct")),
                "mem_pct": pct_text(ncu_cache_metric_value(row, "avg_mem_pct", "avg_dram_pct")),
                "warps_pct": pct_text(row.get("avg_warps_pct")),
                **{
                    alias: pct_text(
                        (row.get("avg_deep_metrics") or {}).get(alias)
                    )
                    for alias, _ in deep_metric_columns
                },
                "kernel_name": truncate_text(str(row["kernel_name"]), 90),
            }
            for row in filtered
        ]
        print_table(
            rows,
            (
                ("family", "family"),
                ("count", "count"),
                ("total_ms", "total_ms"),
                ("avg_ms", "avg_ms"),
                ("sm_pct", "sm_pct"),
                ("mem_pct", "mem_pct"),
                ("warps_pct", "warps_pct"),
                *deep_metric_columns,
                ("kernel_name", "kernel_name"),
            ),
        )
        return 0

    rows = [
        {
            "id": row["id"],
            "family": row["family"],
            "duration_ms": ns_to_ms_text(row.get("duration_ns")),
            "sm_pct": pct_text(row.get("sm_pct")),
            "mem_pct": pct_text(ncu_cache_metric_value(row, "mem_pct", "dram_pct")),
            "warps_pct": pct_text(row.get("warps_pct")),
            "kernel_name": truncate_text(str(row["kernel_name"]), 80),
        }
        for row in filtered
    ]
    print_table(
        rows,
        (
            ("id", "id"),
            ("family", "family"),
            ("duration_ms", "duration_ms"),
            ("sm_pct", "sm_pct"),
            ("mem_pct", "mem_pct"),
            ("warps_pct", "warps_pct"),
            ("kernel_name", "kernel_name"),
        ),
    )
    return 0


def collect_gpu_info() -> Dict[str, Any]:
    if not command_path("nvidia-smi"):
        return {"available": False}

    result = run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ],
        capture_output=True,
    )
    line = result.stdout.strip().splitlines()[0]
    name, driver_version, memory_total, compute_cap = [part.strip() for part in line.split(",")]
    return {
        "available": True,
        "name": name,
        "driver_version": driver_version,
        "memory_total": memory_total,
        "compute_capability": compute_cap,
    }


def collect_python_info() -> Dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_prefix": sys.prefix,
    }


def ensure_host_export_platform() -> None:
    machine = platform.machine().lower()
    if machine not in {"x86_64", "amd64", "aarch64", "arm64"}:
        fail(
            "Host export requires Linux on a supported CPU architecture "
            "(x86_64 or aarch64). "
            f"Detected machine architecture: {platform.machine()}"
        )


def ensure_aarch64_target() -> None:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "arm64"}:
        fail(
            "Target runtime preparation is intended for DGX Spark / Thor-class aarch64 systems. "
            f"Detected machine architecture: {platform.machine()}"
        )


def detect_embedded_target() -> str:
    gb10_target_dir = Path("/usr/local/cuda/n1/targets/aarch64-linux")
    if gb10_target_dir.exists():
        return "gb10"
    return "jetson-thor"


def ensure_module_import(module_name: str, install_hint: str) -> Any:
    try:
        return __import__(module_name)
    except ImportError as exc:
        fail(f"Missing Python dependency '{module_name}': {exc}. {install_hint}")


def workflow_python_environment_hint() -> str:
    return (
        "Prepare the workflow Python environment first "
        f"(default: {DEFAULT_WORKFLOW_PYTHON_ENV}). "
        "Set DL_ENV_ROOT to an alternate prepared Python 3.12 environment if needed."
    )


def module_version_text(module: Any) -> Optional[str]:
    version = getattr(module, "__version__", None)
    if version is None:
        return None
    if isinstance(version, (str, int, float)):
        return str(version)
    return None


def verify_python_dependencies(
    requirements: Sequence[Tuple[str, str]],
) -> Dict[str, Dict[str, Optional[str]]]:
    verified: Dict[str, Dict[str, Optional[str]]] = {}
    hint = workflow_python_environment_hint()
    for module_name, display_name in requirements:
        module = ensure_module_import(module_name, hint)
        verified[module_name] = {
            "display_name": display_name,
            "version": module_version_text(module),
        }
    return verified


def preferred_export_device() -> str:
    try:
        torch = ensure_module_import(
            "torch",
            workflow_python_environment_hint(),
        )
    except WorkflowError:
        return "cpu"

    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)):
        try:
            if bool(cuda.is_available()):
                return "cuda"
        except Exception:
            pass
    return "cpu"


def positive_int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or not str(raw_value).strip():
        return int(default)
    try:
        value = int(str(raw_value).strip())
    except ValueError as exc:
        fail(f"{name} must be a positive integer. Received: {raw_value!r} ({exc})")
    if value <= 0:
        fail(f"{name} must be a positive integer. Received: {raw_value!r}")
    return value


def cpu_calibration_settings(precision_key: str) -> Dict[str, int]:
    normalized = normalize_precision(precision_key)
    suffix = normalized.upper()
    return {
        "num_samples": positive_int_env(
            f"EDGE_LLM_{suffix}_CPU_CALIBRATION_SAMPLES",
            CPU_CALIBRATION_SAMPLES_DEFAULT,
        ),
        "max_length": positive_int_env(
            f"EDGE_LLM_{suffix}_CPU_CALIBRATION_MAX_LENGTH",
            CPU_CALIBRATION_MAX_LENGTH_DEFAULT,
        ),
    }


def quantization_dataset_dir(precision_key: str) -> str:
    normalized = normalize_precision(precision_key)
    suffix = normalized.upper()
    override = os.environ.get(f"EDGE_LLM_{suffix}_DATASET_DIR")
    if override:
        return override
    return "cnn_dailymail"


def run_modelopt_quantization(
    precision_key: str,
    model_dir: str,
    output_dir: Path,
    device: str,
) -> Dict[str, Any]:
    normalized = normalize_precision(precision_key)
    display_name = precision_display_name(normalized)
    dataset_dir = quantization_dataset_dir(normalized)
    cpu_fallback = device == "cpu"
    settings = {
        "num_samples": 512,
        "max_length": 512,
    }
    if cpu_fallback:
        settings = cpu_calibration_settings(normalized)
        log(
            "CUDA-capable PyTorch is unavailable in the workflow Python environment; "
            f"running {display_name} quantization on CPU with a reduced calibration workload "
            f"({settings['num_samples']} samples, max_length={settings['max_length']})."
        )
    try:
        llm_quantization = importlib.import_module(
            "tensorrt_edgellm.quantization.llm_quantization"
        )
    except ImportError as exc:
        fail(
            "Unable to import TensorRT Edge-LLM quantization helpers for the CPU fallback path: "
            f"{exc}"
        )

    original_get_dataloader = llm_quantization.get_llm_calib_dataloader
    original_get_quant_config = llm_quantization.get_quant_config

    def limited_get_llm_calib_dataloader(
        *,
        tokenizer: Any,
        dataset_dir: str,
        batch_size: int,
        num_samples: int,
        max_length: int,
    ) -> Any:
        effective_num_samples = min(int(num_samples), int(settings["num_samples"]))
        effective_max_length = min(int(max_length), int(settings["max_length"]))
        if cpu_fallback:
            log(
                f"Limiting {display_name} CPU calibration dataloader to "
                f"{effective_num_samples} samples with max_length={effective_max_length}."
            )
        return original_get_dataloader(
            tokenizer=tokenizer,
            dataset_dir=dataset_dir,
            batch_size=batch_size,
            num_samples=effective_num_samples,
            max_length=effective_max_length,
        )

    def compat_get_quant_config(model_or_modules: Any) -> Dict[str, Any]:
        if isinstance(model_or_modules, dict):
            return original_get_quant_config(model_or_modules)
        named_modules = getattr(model_or_modules, "named_modules", None)
        if callable(named_modules):
            return original_get_quant_config(named_modules())
        return original_get_quant_config(model_or_modules)

    llm_quantization.get_llm_calib_dataloader = limited_get_llm_calib_dataloader
    llm_quantization.get_quant_config = compat_get_quant_config
    try:
        llm_quantization.quantize_and_save_llm(
            model_dir=model_dir,
            output_dir=str(output_dir),
            quantization=normalized,
            dataset_dir=dataset_dir,
            device=device,
        )
    finally:
        llm_quantization.get_llm_calib_dataloader = original_get_dataloader
        llm_quantization.get_quant_config = original_get_quant_config

    return {
        "mode": "python_cpu_fallback" if cpu_fallback else "python_default",
        "device": device,
        "dataset_dir": dataset_dir,
        "command": None,
        "calibration_num_samples": settings["num_samples"],
        "calibration_max_length": settings["max_length"],
        "patched_get_quant_config_call": True,
    }


def ensure_hf_access(model_id: str) -> Dict[str, Any]:
    ensure_module_import(
        "huggingface_hub",
        workflow_python_environment_hint(),
    )
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, HfHubHTTPError

    try:
        config_path = Path(
            hf_hub_download(
                repo_id=model_id,
                filename="config.json",
                repo_type="model",
            )
        )
    except GatedRepoError as exc:
        fail(
            f"Hugging Face access to {model_id} is required. "
            "Request access to the gated repo and authenticate with `huggingface-cli login` "
            f"before retrying. Original error: {exc}"
        )
    except EntryNotFoundError as exc:
        fail(f"{model_id} is missing config.json on Hugging Face: {exc}")
    except HfHubHTTPError as exc:
        fail(
            f"Failed to access {model_id} on Hugging Face. "
            "Confirm your token has read access and that the model terms were accepted. "
            f"Original error: {exc}"
        )
    except Exception as exc:
        fail(f"Failed to validate Hugging Face access for {model_id}: {type(exc).__name__}: {exc}")

    payload = read_json(config_path)
    return {
        "config_path": str(config_path),
        "config": payload,
    }


def export_tool_path() -> str:
    path = command_path("tensorrt-edgellm-export-llm")
    if not path:
        fail(
            "The TensorRT Edge-LLM export tool `tensorrt-edgellm-export-llm` was not found in PATH. "
            "Make the TensorRT Edge-LLM Python export pipeline available in the workflow Python environment first. "
            + workflow_python_environment_hint()
        )
    return path


def quantize_tool_path() -> str:
    path = command_path("tensorrt-edgellm-quantize-llm")
    if not path:
        fail(
            "The TensorRT Edge-LLM quantization tool `tensorrt-edgellm-quantize-llm` was not found in PATH. "
            "Make the TensorRT Edge-LLM Python export pipeline available in the workflow Python environment first. "
            + workflow_python_environment_hint()
        )
    return path


def target_repo_root(config: Dict[str, Any], override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    repo_root = config.get("edge_llm", {}).get("repo_root")
    if repo_root:
        return Path(str(repo_root)).expanduser().resolve()
    return default_edge_llm_repo_root()


def ensure_edge_llm_repo(repo_root: Path) -> Path:
    git_path = command_path("git")
    if repo_root.exists():
        if not git_path:
            return repo_root
        run([git_path, "submodule", "update", "--init", "--recursive"], cwd=repo_root)
        return repo_root

    if not git_path:
        fail(
            f"TensorRT Edge-LLM repository was not found at {repo_root}, and `git` is not available "
            "to clone it automatically."
        )

    repo_root.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            git_path,
            "clone",
            "--depth",
            "1",
            "--recurse-submodules",
            EDGE_LLM_GIT_URL,
            str(repo_root),
        ]
    )
    return repo_root


def llm_build_path(repo_root: Path) -> Path:
    return repo_root / "build" / "examples" / "llm" / "llm_build"


def llm_inference_path(repo_root: Path) -> Path:
    return repo_root / "build" / "examples" / "llm" / "llm_inference"


def check_required_paths(paths: Iterable[Path], description: str) -> None:
    for path in paths:
        if not path.exists():
            fail(f"Missing {description}: {path}")


def copy_local_model_file(source_dir: Path, filename: str, destination_dir: Path) -> Optional[Path]:
    source_path = source_dir / filename
    if not source_path.exists():
        return None
    destination = destination_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination)
    return destination


def copy_hf_file(model_id: str, filename: str, destination_dir: Path) -> Optional[Path]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, HfHubHTTPError

    try:
        downloaded_path = Path(
            hf_hub_download(
                repo_id=model_id,
                filename=filename,
                repo_type="model",
            )
        )
    except EntryNotFoundError:
        return None
    except GatedRepoError as exc:
        fail(
            f"Hugging Face access to {model_id} is required to fetch {filename}. "
            f"Original error: {exc}"
        )
    except HfHubHTTPError as exc:
        fail(f"Failed to download {filename} from {model_id}: {exc}")

    destination = destination_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded_path, destination)
    return destination


def materialize_model_assets(model_source: str, asset_dir: Path) -> Dict[str, Any]:
    copied: Dict[str, str] = {}
    asset_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(model_source).expanduser()
    source_is_local = source_dir.exists()

    for filename in REQUIRED_TOKENIZER_FILES + OPTIONAL_TOKENIZER_FILES:
        copied_path = (
            copy_local_model_file(source_dir, filename, asset_dir)
            if source_is_local
            else copy_hf_file(model_source, filename, asset_dir)
        )
        if copied_path is not None:
            copied[filename] = str(copied_path)

    if not (asset_dir / "tokenizer.json").exists() and not (asset_dir / "tokenizer.model").exists():
        fail(
            f"Expected tokenizer.json or tokenizer.model in {asset_dir}, but neither file was available."
        )

    tokenizer_config = read_json(asset_dir / "tokenizer_config.json")
    has_chat_template = (asset_dir / "chat_template.jinja").exists() or bool(
        tokenizer_config.get("chat_template")
    )
    if not has_chat_template:
        fail(
            "The export bundle is missing chat-template metadata. "
            "Expected chat_template.jinja or tokenizer_config.json['chat_template']."
        )

    return copied


def validate_export_tree(config: Dict[str, Any]) -> Dict[str, Any]:
    model_root = export_root(config)
    model_onnx_dir = onnx_dir(config)
    model_assets_dir = hf_assets_dir(config)

    if not model_onnx_dir.exists():
        fail(f"Expected ONNX export directory was not found: {model_onnx_dir}")
    if not model_assets_dir.exists():
        fail(f"Expected Hugging Face asset directory was not found: {model_assets_dir}")

    onnx_files = sorted(str(path.relative_to(model_root)) for path in model_onnx_dir.rglob("*.onnx"))
    if not onnx_files:
        fail(f"No ONNX files were found under {model_onnx_dir}")

    check_required_paths(
        [model_assets_dir / filename for filename in REQUIRED_TOKENIZER_FILES],
        "required tokenizer asset",
    )

    tokenizer_exists = (model_assets_dir / "tokenizer.json").exists() or (
        model_assets_dir / "tokenizer.model"
    ).exists()
    if not tokenizer_exists:
        fail(
            f"Tokenizer assets are incomplete in {model_assets_dir}. "
            "Expected tokenizer.json or tokenizer.model."
        )

    tokenizer_config = read_json(model_assets_dir / "tokenizer_config.json")
    has_chat_template = (model_assets_dir / "chat_template.jinja").exists() or bool(
        tokenizer_config.get("chat_template")
    )
    if not has_chat_template:
        fail(
            f"Chat-template metadata is incomplete in {model_assets_dir}. "
            "Expected chat_template.jinja or tokenizer_config.json['chat_template']."
        )

    hf_files = sorted(
        str(path.relative_to(model_root))
        for path in model_assets_dir.rglob("*")
        if path.is_file()
    )

    manifest = {
        "model_id": REQUESTED_MODEL_ID,
        "model_slug": MODEL_SLUG,
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": config["workflow_id"],
        "precision_key": config_precision_key(config),
        "export_precision": config_export_precision(config),
        "export_root": str(model_root),
        "onnx_dir": str(model_onnx_dir),
        "hf_assets_dir": str(model_assets_dir),
        "onnx_files": onnx_files,
        "hf_asset_files": hf_files,
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(bundle_manifest_path(config), manifest)
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_tar(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in tar.getmembers():
        member_path = (destination / member.name).resolve()
        if not member_path.is_relative_to(destination):
            fail(f"Refusing to extract bundle member outside destination: {member.name}")
    tar.extractall(destination)


def prune_generated_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


_ONNX_METADATA_FILENAMES: Tuple[str, ...] = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "hf_quant_config.json",
)


def _extract_embedding_safetensors(model_dir: Path, output_path: Path) -> None:
    """Extract embed_tokens weights from the model's safetensors shards into output_path."""
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError:
        log("Warning: safetensors not available; embedding.safetensors not extracted.")
        return

    embedding_key = "model.embed_tokens.weight"
    for shard in sorted(model_dir.glob("model-*.safetensors")):
        try:
            with safe_open(str(shard), framework="pt") as f:
                if embedding_key in f.keys():
                    embedding = f.get_tensor(embedding_key)
                    save_file({"embedding": embedding}, str(output_path))
                    log(f"Extracted embedding.safetensors → {output_path}.")
                    return
        except Exception as exc:
            log(f"Warning: failed to read {shard.name}: {exc}")

    log("Warning: could not find embed_tokens weights; embedding.safetensors not generated.")


def _generate_processed_chat_template(model_dir: Path, output_dir: Path) -> None:
    """Generate processed_chat_template.json via the TRT Edge-LLM chat_template module."""
    try:
        from tensorrt_edgellm.chat_templates.chat_template import process_chat_template

        process_chat_template(str(model_dir), str(output_dir))
        log(f"Generated processed_chat_template.json in {output_dir}.")
    except Exception as exc:
        log(f"Warning: could not generate processed_chat_template.json: {exc}")


def _ensure_onnx_metadata(onnx_dir: Path, source_model_dir: str) -> None:
    """Ensure all metadata files the engine builder needs are present in onnx_dir.

    The export tool writes these at the very end of its run. If it is killed before
    finishing (e.g., SIGKILL during OOM teardown after writing all weight data), we
    recover by copying/generating the missing files from the source model directory.
    """
    source = Path(source_model_dir)

    for filename in _ONNX_METADATA_FILENAMES:
        src = source / filename
        dst = onnx_dir / filename
        if src.exists() and not dst.exists():
            shutil.copy2(str(src), str(dst))
            log(f"Recovered missing {filename} into {onnx_dir.name}/.")

    dst_embedding = onnx_dir / "embedding.safetensors"
    if not dst_embedding.exists():
        _extract_embedding_safetensors(source, dst_embedding)

    dst_template = onnx_dir / "processed_chat_template.json"
    if not dst_template.exists():
        _generate_processed_chat_template(source, onnx_dir)


def quantized_model_ready(path: Path) -> bool:
    required = [
        path / "config.json",
        path / "tokenizer_config.json",
        path / "modelopt_state.pth",
    ]
    return all(item.exists() for item in required)


def set_precision_command(args: argparse.Namespace) -> int:
    payload = write_active_precision(args.precision)
    config = load_run_config(payload["active_precision"])
    save_run_config(config)
    result = {
        **payload,
        "workflow_id": config.get("workflow_id"),
        "reports_dir": config["artifacts"]["reports_dir"],
        "export_dir": config["artifacts"]["export_dir"],
        "runtime_dir": config["artifacts"]["runtime_dir"],
    }
    print(json.dumps(result, indent=2))
    return 0


def host_preflight_command(_: argparse.Namespace) -> int:
    config = load_run_config()
    ensure_host_export_platform()
    precision_key = config_precision_key(config)
    python_dependencies = verify_python_dependencies(REQUIRED_HOST_PYTHON_MODULES)

    hf_access = ensure_hf_access(REQUESTED_MODEL_ID)
    gpu_info = collect_gpu_info()

    tool_path = export_tool_path()
    quantize_path = (
        quantize_tool_path() if precision_requires_quantization(precision_key) else None
    )

    result = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "precision_key": precision_key,
        "export_precision": config_export_precision(config),
        "machine": platform.machine(),
        "python": collect_python_info(),
        "python_dependencies": python_dependencies,
        "gpu": gpu_info,
        "tensorrt_edgellm_export_llm": tool_path,
        "tensorrt_edgellm_quantize_llm": quantize_path,
        "hugging_face_access": {
            "config_path": hf_access["config_path"],
            "model_type": hf_access["config"].get("model_type"),
        },
    }

    config["host_preflight"] = result
    save_run_config(config)
    print(json.dumps(result, indent=2))
    return 0


def host_export_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    ensure_host_export_platform()
    precision_key = config_precision_key(config)
    export_precision = config_export_precision(config)

    hf_access = ensure_hf_access(REQUESTED_MODEL_ID)
    tool = export_tool_path()
    model_root = export_root(config)
    model_onnx_dir = onnx_dir(config)
    model_assets_dir = hf_assets_dir(config)
    quantized_root = quantized_model_dir(config)
    export_device = preferred_export_device()

    reuse_existing_quantized_model = False
    requires_quantization = precision_requires_quantization(precision_key)
    if args.force:
        prune_generated_tree(model_onnx_dir)
        prune_generated_tree(model_assets_dir)
        if requires_quantization:
            prune_generated_tree(quantized_root)

    model_root.mkdir(parents=True, exist_ok=True)
    quantization_cmd: Optional[List[str]] = None
    quantization_details: Optional[Dict[str, Any]] = None
    export_model_source = REQUESTED_MODEL_ID
    if requires_quantization:
        reuse_existing_quantized_model = (not args.force) and quantized_model_ready(quantized_root)
        if reuse_existing_quantized_model:
            log(
                f"Reusing existing {export_precision} quantized model from {quantized_root}."
            )
            quantization_details = {
                "mode": "reuse_existing_quantized_model",
                "device": export_device,
                "dataset_dir": quantization_dataset_dir(precision_key),
                "command": None,
                "calibration_num_samples": None,
                "calibration_max_length": None,
                "patched_get_quant_config_call": True,
            }
        else:
            prune_generated_tree(quantized_root)
            quantization_details = run_modelopt_quantization(
                precision_key,
                REQUESTED_MODEL_ID,
                quantized_root,
                export_device,
            )
            quantization_cmd = quantization_details.get("command")
        export_model_source = str(quantized_root)

    materialize_model_assets(export_model_source, model_assets_dir)

    export_cmd = [
        tool,
        "--model_dir",
        export_model_source,
        "--output_dir",
        str(model_onnx_dir),
        "--device",
        export_device,
    ]
    try:
        run(export_cmd)
    except subprocess.CalledProcessError as exc:
        import signal as _signal

        if exc.returncode != -_signal.SIGKILL:
            raise
        # The export tool wrote all output files but was killed by SIGKILL during
        # process teardown (typically an OOM spike after the ONNX trace is written).
        # Validate the output; if it passes we can safely continue.
        log(
            "Export process was terminated by SIGKILL. "
            "This can happen when the exporter runs out of memory during teardown "
            "after successfully writing all output. Validating output..."
        )
    _ensure_onnx_metadata(model_onnx_dir, export_model_source)
    manifest = validate_export_tree(config)

    metadata = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "actual_model_id": REQUESTED_MODEL_ID,
        "precision_key": precision_key,
        "export_precision": export_precision,
        "export_source_model": export_model_source,
        "quantized_model_dir": str(quantized_root) if requires_quantization else None,
        "reuse_existing_quantized_model": reuse_existing_quantized_model,
        "quantization_command": quantization_cmd,
        "quantization_details": quantization_details,
        "export_command": export_cmd,
        "export_root": str(model_root),
        "onnx_dir": str(model_onnx_dir),
        "hf_assets_dir": str(model_assets_dir),
        "hugging_face_config_path": hf_access["config_path"],
        "bundle_manifest_path": str(bundle_manifest_path(config)),
        "manifest": manifest,
    }

    config["host_preflight"] = {
        **config.get("host_preflight", {}),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "precision_key": precision_key,
        "export_precision": export_precision,
    }
    config["host_export"] = metadata
    save_run_config(config)
    print(json.dumps(metadata, indent=2))
    return 0


def host_package_export_command(_: argparse.Namespace) -> int:
    config = load_run_config()
    model_root = export_root(config)
    manifest = validate_export_tree(config)
    output_bundle = bundle_path(config)
    output_bundle.parent.mkdir(parents=True, exist_ok=True)

    if output_bundle.exists():
        output_bundle.unlink()

    with tarfile.open(output_bundle, "w") as archive:
        archive.add(onnx_dir(config), arcname="onnx")
        archive.add(hf_assets_dir(config), arcname="hf_assets")
        archive.add(bundle_manifest_path(config), arcname="bundle_manifest.json")

    checksum = sha256_file(output_bundle)
    payload = {
        **config.get("host_export", {}),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "actual_model_id": REQUESTED_MODEL_ID,
        "precision_key": config_precision_key(config),
        "export_precision": config_export_precision(config),
        "export_root": str(model_root),
        "onnx_dir": str(onnx_dir(config)),
        "hf_assets_dir": str(hf_assets_dir(config)),
        "bundle_manifest_path": str(bundle_manifest_path(config)),
        "bundle_path": str(output_bundle),
        "bundle_sha256": checksum,
        "manifest": manifest,
    }
    config["host_export"] = payload
    save_run_config(config)
    print(json.dumps(payload, indent=2))
    return 0


def default_bundle_source(config: Dict[str, Any]) -> str:
    existing_bundle = config.get("host_export", {}).get("bundle_path")
    if existing_bundle:
        return str(existing_bundle)
    return str(bundle_path(config))


def target_preflight_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    ensure_aarch64_target()
    python_dependencies = verify_python_dependencies(REQUIRED_TARGET_PYTHON_MODULES)

    repo_root = ensure_edge_llm_repo(target_repo_root(config, args.repo_root))

    required_commands = {}
    for command in ("cmake", "make", "nvcc"):
        resolved = command_path(command)
        if not resolved:
            fail(f"Required target command `{command}` was not found in PATH.")
        required_commands[command] = resolved

    build_dir = repo_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_cache = build_dir / "CMakeCache.txt"
    toolchain_file = repo_root / "cmake" / "aarch64_linux_toolchain.cmake"
    trt_package_dir = os.environ.get("TRT_PACKAGE_DIR", "/usr")
    embedded_target = detect_embedded_target()
    nvtx_enabled_before = cmake_cache_bool(cmake_cache, "ENABLE_NVTX_PROFILING")
    needs_nvtx_reconfigure = nvtx_enabled_before is not True
    cmake_ran = False
    if args.force_reconfigure or not cmake_cache.exists() or needs_nvtx_reconfigure:
        run(
            [
                required_commands["cmake"],
                str(repo_root),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DTRT_PACKAGE_DIR={trt_package_dir}",
                f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}",
                f"-DEMBEDDED_TARGET={embedded_target}",
                "-DENABLE_NVTX_PROFILING=ON",
            ],
            cwd=build_dir,
        )
        cmake_ran = True

    nvtx_enabled_after = cmake_cache_bool(cmake_cache, "ENABLE_NVTX_PROFILING")
    if nvtx_enabled_after is not True:
        fail(
            "TensorRT Edge-LLM was not configured with ENABLE_NVTX_PROFILING=ON. "
            f"Observed CMake cache value: {cmake_cache_value(cmake_cache, 'ENABLE_NVTX_PROFILING')!r}"
        )

    build_jobs = max(1, args.jobs or (os.cpu_count() or 1))
    build_binary_paths = [llm_build_path(repo_root), llm_inference_path(repo_root)]
    if cmake_ran or args.force_rebuild or any(not path.exists() for path in build_binary_paths):
        run([required_commands["make"], f"-j{build_jobs}"], cwd=build_dir)

    check_required_paths(build_binary_paths, "Edge-LLM runtime binary")

    nvcc_version = run([required_commands["nvcc"], "--version"], capture_output=True).stdout.strip()
    dpkg_output = run(["dpkg", "-l"], capture_output=True).stdout
    tensorrt_lines = [
        line
        for line in dpkg_output.splitlines()
        if "tensorrt" in line.lower() or "nvinfer" in line.lower()
    ]

    tegra_release = Path("/etc/nv_tegra_release")
    target_info = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": platform.machine(),
        "python": collect_python_info(),
        "python_dependencies": python_dependencies,
        "repo_root": str(repo_root),
        "build_dir": str(build_dir),
        "llm_build_path": str(llm_build_path(repo_root)),
        "llm_inference_path": str(llm_inference_path(repo_root)),
        "required_commands": required_commands,
        "trt_package_dir": trt_package_dir,
        "embedded_target": embedded_target,
        "nvtx_profiling_enabled": True,
        "cmake_reconfigured": cmake_ran,
        "nvcc_version": nvcc_version,
        "tensorrt_packages": tensorrt_lines,
        "nv_tegra_release": tegra_release.read_text().strip() if tegra_release.exists() else None,
    }

    config.setdefault("edge_llm", {})
    config["edge_llm"]["repo_root"] = str(repo_root)
    config["target_preflight"] = target_info
    save_run_config(config)
    print(json.dumps(target_info, indent=2))
    return 0


def fetch_bundle_to_local_path(source: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_path = Path(source).expanduser()

    if source_path.exists():
        if source_path.resolve() == destination.resolve():
            return destination
        shutil.copy2(source_path, destination)
        return destination

    if ":" in source:
        if not command_path("scp"):
            fail("The bundle source looks remote, but `scp` was not found in PATH.")
        run(["scp", source, str(destination)])
        return destination

    fail(f"Bundle source does not exist and is not a valid remote SCP source: {source}")


def target_fetch_export_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    model_root = export_root(config)
    bundle_copy = bundle_path(config)
    source = args.source or default_bundle_source(config)
    source_path = Path(source).expanduser()
    precision_key = config_precision_key(config)
    export_precision = config_export_precision(config)

    if source_path.exists():
        try:
            manifest = validate_export_tree(config)
        except WorkflowError:
            manifest = None
        else:
            checksum = sha256_file(source_path)
            config["host_export"] = {
                **config.get("host_export", {}),
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "requested_model_id": REQUESTED_MODEL_ID,
                "actual_model_id": REQUESTED_MODEL_ID,
                "precision_key": precision_key,
                "export_precision": export_precision,
                "source": source,
                "bundle_path": str(source_path.resolve()),
                "bundle_sha256": checksum,
                "export_root": str(model_root),
                "onnx_dir": str(onnx_dir(config)),
                "hf_assets_dir": str(hf_assets_dir(config)),
                "bundle_manifest_path": str(bundle_manifest_path(config)),
                "manifest": manifest,
                "reuse_existing_export_tree": True,
            }
            config.pop("engine_build", None)
            config.pop("selected_runtime", None)
            profiles = config.get("profiles")
            if isinstance(profiles, dict):
                profiles.clear()
            reports = config.get("reports")
            if isinstance(reports, dict):
                reports.clear()
            save_run_config(config)
            print(json.dumps(config["host_export"], indent=2))
            return 0

    if args.force:
        prune_generated_tree(model_root)
    model_root.mkdir(parents=True, exist_ok=True)

    fetched_bundle = fetch_bundle_to_local_path(source, bundle_copy)

    for child in ("onnx", "hf_assets", "bundle_manifest.json"):
        target = model_root / child
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()

    with tarfile.open(fetched_bundle, "r:*") as archive:
        safe_extract_tar(archive, model_root)

    manifest = validate_export_tree(config)
    checksum = sha256_file(fetched_bundle)

    config["host_export"] = {
        **config.get("host_export", {}),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "actual_model_id": REQUESTED_MODEL_ID,
        "precision_key": precision_key,
        "export_precision": export_precision,
        "source": source,
        "bundle_path": str(fetched_bundle),
        "bundle_sha256": checksum,
        "export_root": str(model_root),
        "onnx_dir": str(onnx_dir(config)),
        "hf_assets_dir": str(hf_assets_dir(config)),
        "bundle_manifest_path": str(bundle_manifest_path(config)),
        "manifest": manifest,
    }
    config.pop("engine_build", None)
    config.pop("selected_runtime", None)
    profiles = config.get("profiles")
    if isinstance(profiles, dict):
        profiles.clear()
    reports = config.get("reports")
    if isinstance(reports, dict):
        reports.clear()
    save_run_config(config)
    print(json.dumps(config["host_export"], indent=2))
    return 0


def ensure_target_binaries(config: Dict[str, Any], repo_override: Optional[str] = None) -> Dict[str, str]:
    repo_root = target_repo_root(config, repo_override)
    build_path = llm_build_path(repo_root)
    inference_path = llm_inference_path(repo_root)
    build_dir = repo_root / "build"
    cmake_cache = build_dir / "CMakeCache.txt"
    nvtx_enabled = cmake_cache_bool(cmake_cache, "ENABLE_NVTX_PROFILING") is True

    if build_path.exists() and inference_path.exists() and nvtx_enabled:
        return {
            "repo_root": str(repo_root),
            "llm_build_path": str(build_path),
            "llm_inference_path": str(inference_path),
        }

    target_preflight_command(
        argparse.Namespace(
            repo_root=repo_override,
            force_reconfigure=False,
            force_rebuild=False,
            jobs=None,
        )
    )
    return {
        "repo_root": str(repo_root),
        "llm_build_path": str(build_path),
        "llm_inference_path": str(inference_path),
    }


def build_engine_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    runtime_paths = ensure_target_binaries(config, args.repo_root)
    manifest = validate_export_tree(config)
    repo_root = Path(runtime_paths["repo_root"])
    plugin_path = repo_root / "build" / "libNvInfer_edgellm_plugin.so"
    export_precision = config_export_precision(config)

    build_config = copy.deepcopy(config["engine_build_config"])
    target_engine_dir = engine_dir(config)
    if args.force:
        prune_generated_tree(target_engine_dir)
    target_engine_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        runtime_paths["llm_build_path"],
        "--onnxDir",
        str(onnx_dir(config)),
        "--engineDir",
        str(target_engine_dir),
        "--maxBatchSize",
        str(build_config["maxBatchSize"]),
        "--maxInputLen",
        str(build_config["maxInputLen"]),
        "--maxKVCacheCapacity",
        str(build_config["maxKVCacheCapacity"]),
    ]
    env = os.environ.copy()
    if plugin_path.exists():
        env["EDGELLM_PLUGIN_PATH"] = str(plugin_path)
    run(cmd, cwd=repo_root, env=env)

    payload = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "requested_model_id": REQUESTED_MODEL_ID,
        "actual_model_id": REQUESTED_MODEL_ID,
        "precision": export_precision,
        "nvtx_profiling_enabled": cmake_cache_bool(repo_root / "build" / "CMakeCache.txt", "ENABLE_NVTX_PROFILING")
        is True,
        "engine_dir": str(target_engine_dir),
        "onnx_dir": str(onnx_dir(config)),
        "llm_build_path": runtime_paths["llm_build_path"],
        "llm_inference_path": runtime_paths["llm_inference_path"],
        "edgellm_plugin_path": str(plugin_path) if plugin_path.exists() else None,
        "build_command": cmd,
        "engine_build_config": build_config,
        "manifest": manifest,
    }

    config["engine_build"] = payload
    config["selected_runtime"] = {
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": config["workflow_id"],
        "requested_model_id": REQUESTED_MODEL_ID,
        "actual_model_id": REQUESTED_MODEL_ID,
        "precision": export_precision,
        "nvtx_profiling_enabled": cmake_cache_bool(repo_root / "build" / "CMakeCache.txt", "ENABLE_NVTX_PROFILING")
        is True,
        "engine_dir": str(target_engine_dir),
        "llm_inference_path": runtime_paths["llm_inference_path"],
        "llm_build_path": runtime_paths["llm_build_path"],
        "repo_root": str(repo_root),
        "edgellm_plugin_path": str(plugin_path) if plugin_path.exists() else None,
        "max_input_len": build_config["maxInputLen"],
    }
    save_run_config(config)
    print(json.dumps(payload, indent=2))
    return 0


def tokenizer_source(config: Dict[str, Any]) -> Tuple[str, bool]:
    asset_root = hf_assets_dir(config)
    if asset_root.exists():
        return str(asset_root), True
    return REQUESTED_MODEL_ID, False


def load_tokenizer(config: Dict[str, Any]) -> Any:
    ensure_module_import(
        "transformers",
        workflow_python_environment_hint(),
    )
    from transformers import AutoTokenizer

    source, local_only = tokenizer_source(config)
    return AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=True,
        local_files_only=local_only,
    )


def token_count_for_messages(tokenizer: Any, messages: List[Dict[str, Any]]) -> int:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            templated = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
            )
            if isinstance(templated, dict):
                input_ids = templated.get("input_ids", [])
                return len(input_ids[0] if input_ids and isinstance(input_ids[0], list) else input_ids)
            if hasattr(templated, "shape"):
                shape = getattr(templated, "shape")
                if len(shape) == 1:
                    return int(shape[0])
                if len(shape) >= 2:
                    return int(shape[-1])
            return len(templated)
        except TypeError:
            pass

    text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
    tokenized = tokenizer(text, return_tensors=None)
    input_ids = tokenized["input_ids"]
    return len(input_ids[0] if input_ids and isinstance(input_ids[0], list) else input_ids)


def build_prefill_prompt(tokenizer: Any, base_prompt: str, target_tokens: int) -> Tuple[List[Dict[str, Any]], int]:
    # The loop grows raw message content until the tokenized chat payload reaches
    # at least target_tokens. Because apply_chat_template() adds wrapper tokens
    # and generation markers, the final input_token_count can exceed the nominal
    # target. Recent NVFP4 runs landed at 1083 actual tokens for a 1024-token
    # target with RedHatAI/Llama-3.1-8B-Instruct.
    expanded_sections = [
        base_prompt.strip(),
        "Explain the tokenizer boundary conditions, special tokens, and chat-template expansion.",
        "Describe how embeddings, self-attention, MLP blocks, and the KV cache interact during autoregressive inference.",
        "Include practical notes about prefill bandwidth, decode latency, batching, sampling, and memory pressure.",
        "Summarize how export, engine build, and runtime execution differ between x86 host preparation and Jetson Thor deployment.",
    ]

    content = "\n\n".join(section for section in expanded_sections if section)
    messages = [{"role": "user", "content": content}]
    token_count = token_count_for_messages(tokenizer, messages)

    while token_count < target_tokens:
        content = content + "\n\n" + "\n\n".join(expanded_sections[1:])
        messages = [{"role": "user", "content": content}]
        token_count = token_count_for_messages(tokenizer, messages)

    return messages, token_count


def build_phase_payload(
    config: Dict[str, Any],
    phase: str,
    *,
    prompt_override: Optional[str] = None,
    max_generate_length_override: Optional[int] = None,
) -> Dict[str, Any]:
    phase_config = copy.deepcopy(config["phase_workloads"][phase])
    tokenizer = load_tokenizer(config)
    base_prompt = prompt_override or config.get("workload", {}).get("prompt") or DEFAULT_PROMPT

    target_tokens = phase_config.get("target_input_tokens")
    if target_tokens is not None and int(target_tokens) > 0:
        messages, input_tokens = build_prefill_prompt(tokenizer, base_prompt, int(target_tokens))
    else:
        messages = [{"role": "user", "content": base_prompt}]
        input_tokens = token_count_for_messages(tokenizer, messages)

    max_generate_length = (
        max_generate_length_override
        if max_generate_length_override is not None
        else int(phase_config["max_generate_length"])
    )

    payload = {
        "batch_size": int(phase_config.get("batch_size", 1)),
        "temperature": float(phase_config.get("temperature", 1.0)),
        "top_p": float(phase_config.get("top_p", 1.0)),
        "top_k": int(phase_config.get("top_k", 50)),
        "max_generate_length": int(max_generate_length),
        "requests": [
            {
                "messages": messages,
            }
        ],
    }

    phase_config.update(
        {
            "input_json": str(input_json_path(config, phase)),
            "input_token_count": int(input_tokens),
            "resolved_prompt": messages[0]["content"],
            "resolved_prompt_kind": phase_config.get("prompt_kind"),
            "max_generate_length": int(max_generate_length),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    config["phase_workloads"][phase] = phase_config
    return payload


def validate_phase_input_token_count(
    runtime: Dict[str, Any],
    phase: str,
    input_metadata: Dict[str, Any],
) -> None:
    input_token_count = int(input_metadata.get("input_token_count", 0) or 0)
    max_input_len = int(runtime.get("max_input_len", 0) or 0)
    if max_input_len > 0 and input_token_count > max_input_len:
        fail(
            f"{phase.title()} input token count ({input_token_count}) exceeds the engine's "
            f"maxInputLen ({max_input_len}). Rerun 06_target_build_engine.sh to rebuild "
            "the engine with a larger input length."
        )


def load_selected_runtime(config: Dict[str, Any]) -> Dict[str, Any]:
    runtime = config.get("selected_runtime")
    if not isinstance(runtime, dict):
        fail(
            "No selected Edge-LLM runtime is recorded. Run target-fetch-export and build-engine first."
        )

    runtime_engine_dir = Path(str(runtime.get("engine_dir", "")))
    runtime_binary = Path(str(runtime.get("llm_inference_path", "")))
    if not runtime_engine_dir.exists():
        fail(f"Selected engine directory does not exist: {runtime_engine_dir}")
    if not runtime_binary.exists():
        fail(f"Selected llm_inference binary does not exist: {runtime_binary}")
    return runtime


def resolve_inference_input(
    config: Dict[str, Any],
    runtime: Dict[str, Any],
    phase: str,
    *,
    input_file: Optional[str] = None,
    prompt_override: Optional[str] = None,
    max_generate_length_override: Optional[int] = None,
) -> Tuple[Path, Dict[str, Any]]:
    if input_file:
        input_path = Path(input_file).resolve()
        if not input_path.exists():
            fail(f"Input JSON file was not found: {input_path}")
        payload = read_json(input_path)
        return input_path, {
            "input_json": str(input_path),
            "resolved_prompt_kind": "external_input_file",
            "max_generate_length": payload.get("max_generate_length"),
        }

    payload = build_phase_payload(
        config,
        phase,
        prompt_override=prompt_override,
        max_generate_length_override=max_generate_length_override,
    )
    input_path = input_json_path(config, phase)
    write_json(input_path, payload)
    input_metadata = copy.deepcopy(config["phase_workloads"][phase])
    save_run_config(config)
    validate_phase_input_token_count(runtime, phase, input_metadata)
    return input_path, input_metadata


def extract_output_metadata(output_path: Path) -> Dict[str, Any]:
    if not output_path.exists():
        return {"output_exists": False}

    payload: Dict[str, Any] = {"output_exists": True, "output_file": str(output_path)}
    try:
        parsed = read_json(output_path)
    except json.JSONDecodeError:
        payload["output_json_valid"] = False
        return payload

    payload["output_json_valid"] = True
    if isinstance(parsed, dict):
        payload["output_top_level_keys"] = sorted(parsed.keys())
        requests = parsed.get("requests")
        if isinstance(requests, list):
            payload["request_count"] = len(requests)
        responses = parsed.get("responses")
        if isinstance(responses, list):
            payload["response_count"] = len(responses)
    return payload


def runtime_profile_stage_timings(runtime_profile: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    stages = runtime_profile.get("stages")
    if not isinstance(stages, list):
        return {}

    stage_timings: Dict[str, Dict[str, Any]] = {}
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_id = stage.get("stage_id")
        if not stage_id:
            continue
        stage_timings[str(stage_id)] = {
            "total_runs": stage.get("total_runs"),
            "total_gpu_time_ms": stage.get("total_gpu_time_ms"),
            "average_time_per_run_ms": stage.get("average_time_per_run_ms"),
            "gpu_time_stats": copy.deepcopy(stage.get("gpu_time_stats", {})),
        }
    return stage_timings


def runtime_profile_summary(runtime_profile: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for key in ("prefill", "generation", "eagle_generation", "multimodal"):
        section = runtime_profile.get(key)
        if isinstance(section, dict):
            summary[key] = copy.deepcopy(section)

    for key in (
        "peak_unified_memory_bytes",
        "peak_unified_memory_mb",
        "peak_gpu_memory_bytes",
        "peak_gpu_memory_mb",
        "peak_cpu_memory_bytes",
        "peak_cpu_memory_mb",
    ):
        if key in runtime_profile:
            summary[key] = runtime_profile.get(key)
    return summary


def runtime_profile_validation_payload(
    *,
    accepted: bool,
    reason_codes: Sequence[str],
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "accepted": bool(accepted),
        "reason_codes": sorted({str(code) for code in reason_codes if code}),
    }
    if extra_fields:
        payload.update(copy.deepcopy(extra_fields))
    return payload


def _positive_number(value: Any) -> Optional[float]:
    if not isinstance(value, (int, float)):
        return None
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or numeric_value <= 0:
        return None
    return numeric_value


def validate_runtime_profile_payload(
    raw_summary: Dict[str, Any],
    raw_stage_timings: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    reason_codes: List[str] = []
    if not raw_summary and not raw_stage_timings:
        reason_codes.append("missing_runtime_profile_sections")

    for section_name, section in raw_summary.items():
        if section_name.startswith("peak_") or not isinstance(section, dict):
            continue
        average_time_per_run_ms = section.get("average_time_per_run_ms")
        if average_time_per_run_ms is not None and _positive_number(average_time_per_run_ms) is None:
            reason_codes.append(f"invalid_{section_name}_average_time_per_run_ms")
        tokens_per_second = section.get("tokens_per_second")
        if tokens_per_second is not None and _positive_number(tokens_per_second) is None:
            reason_codes.append(f"invalid_{section_name}_tokens_per_second")

    for stage_id, stage in raw_stage_timings.items():
        if not isinstance(stage, dict):
            reason_codes.append(f"invalid_{stage_id}_stage")
            continue
        average_time_per_run_ms = stage.get("average_time_per_run_ms")
        if average_time_per_run_ms is not None and _positive_number(average_time_per_run_ms) is None:
            reason_codes.append(f"invalid_{stage_id}_stage_average_time_per_run_ms")
        total_gpu_time_ms = stage.get("total_gpu_time_ms")
        if total_gpu_time_ms is not None and _positive_number(total_gpu_time_ms) is None:
            reason_codes.append(f"invalid_{stage_id}_stage_total_gpu_time_ms")

    return runtime_profile_validation_payload(
        accepted=not reason_codes,
        reason_codes=reason_codes,
    )


def runtime_profile_trusted_fields_from_raw(
    raw_summary: Dict[str, Any],
    raw_stage_timings: Dict[str, Dict[str, Any]],
    validation: Dict[str, Any],
) -> Dict[str, Any]:
    trusted: Dict[str, Any] = {
        "runtime_profile_validation": copy.deepcopy(validation),
        "runtime_profile_valid": bool(validation.get("accepted")),
    }
    if validation.get("accepted"):
        trusted["runtime_profile_summary"] = copy.deepcopy(raw_summary)
        trusted["runtime_profile_stage_timings"] = copy.deepcopy(raw_stage_timings)
    return trusted


def apply_runtime_profile_validation(
    metadata: Dict[str, Any],
    raw_summary: Dict[str, Any],
    raw_stage_timings: Dict[str, Dict[str, Any]],
    validation: Dict[str, Any],
) -> None:
    metadata.update(runtime_profile_trusted_fields_from_raw(raw_summary, raw_stage_timings, validation))
    if not validation.get("accepted"):
        metadata.pop("runtime_profile_summary", None)
        metadata.pop("runtime_profile_stage_timings", None)


def runtime_profile_metadata_fields(
    runtime_profile: Dict[str, Any],
    requested_max_generate_length: Optional[Any],
    output_exists: bool,
) -> Dict[str, Any]:
    raw_summary = runtime_profile_summary(runtime_profile)
    raw_stage_timings = runtime_profile_stage_timings(runtime_profile)
    validation = validate_runtime_profile_payload(raw_summary, raw_stage_timings)

    metadata: Dict[str, Any] = {
        "runtime_profile_json_valid": True,
        "runtime_profile_raw_summary": copy.deepcopy(raw_summary),
        "runtime_profile_raw_stage_timings": copy.deepcopy(raw_stage_timings),
        "actual_output_token_count": infer_actual_output_token_count(
            runtime_profile,
            requested_max_generate_length,
            output_exists,
        ),
    }
    apply_runtime_profile_validation(metadata, raw_summary, raw_stage_timings, validation)
    return metadata


def load_phase_summary(config: Dict[str, Any], phase: str) -> Optional[Dict[str, Any]]:
    profiles = config.get("profiles", {})
    phase_profile = profiles.get(phase, {}) if isinstance(profiles, dict) else {}
    summary_path = None
    if isinstance(phase_profile, dict):
        raw_summary_path = phase_profile.get("summary_json")
        if raw_summary_path:
            summary_path = Path(str(raw_summary_path)).resolve()
    if summary_path is None:
        summary_path = _phase_report_path(config, phase, "_phase_summary.json")
    if not summary_path.exists():
        return None
    return read_json(summary_path)


def load_benchmark_summary(config: Dict[str, Any], phase: str) -> Optional[Dict[str, Any]]:
    profiles = config.get("profiles", {})
    phase_profile = profiles.get(phase, {}) if isinstance(profiles, dict) else {}
    if not isinstance(phase_profile, dict):
        return None

    summary_path = phase_profile.get("benchmark_summary_json")
    if not summary_path:
        return None

    resolved_path = Path(str(summary_path)).resolve()
    if not resolved_path.exists():
        return None
    return read_json(resolved_path)


def benchmark_metric_median(
    config: Dict[str, Any],
    phase: str,
    section_name: str,
    metric_name: str,
) -> Optional[float]:
    benchmark_summary = load_benchmark_summary(config, phase)
    if not isinstance(benchmark_summary, dict):
        return None

    summary = benchmark_summary.get("summary", {})
    if not isinstance(summary, dict):
        return None
    section = summary.get(section_name, {})
    if not isinstance(section, dict):
        return None
    metrics = section.get("metrics", {})
    if not isinstance(metrics, dict):
        return None
    metric = metrics.get(metric_name, {})
    if not isinstance(metric, dict):
        return None
    return _positive_number(metric.get("median"))


def _within_factor(value_ms: Optional[float], reference_ms: Optional[float], factor: float) -> bool:
    if value_ms is None or reference_ms is None:
        return False
    if value_ms <= 0 or reference_ms <= 0:
        return False
    larger = max(float(value_ms), float(reference_ms))
    smaller = min(float(value_ms), float(reference_ms))
    return (larger / smaller) <= float(factor)


def validate_prefill_ncu_runtime_profile(
    *,
    runtime_profile_path: Optional[Path],
    metadata_payload: Dict[str, Any],
    config: Dict[str, Any],
    ncu_summary: Dict[str, Any],
) -> Dict[str, Any]:
    output_exists = bool(metadata_payload.get("output_exists"))
    requested_max_generate_length = metadata_payload.get("requested_max_generate_length")
    extra_fields: Dict[str, Any] = {
        "raw_prefill_ms": None,
        "raw_stage_prefill_ms": None,
        "ncu_total_gpu_time_ms": None,
        "nsys_phase_wall_gpu_time_ms": None,
        "nsys_total_kernel_gpu_time_ms": None,
    }

    if runtime_profile_path is None:
        return runtime_profile_validation_payload(
            accepted=False,
            reason_codes=["missing_runtime_profile_path"],
            extra_fields=extra_fields,
        )

    extracted = extract_runtime_profile_metadata(
        runtime_profile_path,
        requested_max_generate_length,
        output_exists,
    )
    raw_summary = copy.deepcopy(extracted.get("runtime_profile_raw_summary", {}))
    raw_stage_timings = copy.deepcopy(extracted.get("runtime_profile_raw_stage_timings", {}))
    validation = copy.deepcopy(extracted.get("runtime_profile_validation", {}))
    reason_codes = list(validation.get("reason_codes", []))

    prefill_section = raw_summary.get("prefill", {}) if isinstance(raw_summary, dict) else {}
    prefill_stage = raw_stage_timings.get("llm_prefill", {}) if isinstance(raw_stage_timings, dict) else {}
    raw_prefill_ms = _positive_number(prefill_section.get("average_time_per_run_ms"))
    raw_stage_prefill_ms = _positive_number(prefill_stage.get("average_time_per_run_ms"))
    extra_fields["raw_prefill_ms"] = raw_prefill_ms
    extra_fields["raw_stage_prefill_ms"] = raw_stage_prefill_ms

    if raw_prefill_ms is None:
        reason_codes.append("missing_prefill_average_time_per_run_ms")
    if raw_stage_prefill_ms is None:
        reason_codes.append("missing_llm_prefill_stage_average_time_per_run_ms")

    ncu_total_gpu_time_ms = float(ncu_summary.get("total_gpu_time_ns", 0)) / 1_000_000.0
    extra_fields["ncu_total_gpu_time_ms"] = ncu_total_gpu_time_ms

    phase_summary = load_phase_summary(config, "prefill")
    nsys_phase_wall_gpu_time_ms = None
    nsys_total_kernel_gpu_time_ms = None
    if isinstance(phase_summary, dict):
        gpu_activity = phase_summary.get("nsys_activity_summary", {}).get("gpu_activity", {})
        if isinstance(gpu_activity, dict):
            nsys_phase_wall_gpu_time_ms = _positive_number(gpu_activity.get("phase_wall_gpu_time_ms"))
            nsys_total_kernel_gpu_time_ms = _positive_number(
                gpu_activity.get("total_kernel_gpu_time_ms")
            )
    extra_fields["nsys_phase_wall_gpu_time_ms"] = nsys_phase_wall_gpu_time_ms
    extra_fields["nsys_total_kernel_gpu_time_ms"] = nsys_total_kernel_gpu_time_ms

    if nsys_phase_wall_gpu_time_ms is None:
        reason_codes.append("missing_prefill_nsys_phase_wall_gpu_time_ms")
    if nsys_total_kernel_gpu_time_ms is None:
        reason_codes.append("missing_prefill_nsys_total_kernel_gpu_time_ms")

    references = [
        value
        for value in (
            ncu_total_gpu_time_ms,
            nsys_phase_wall_gpu_time_ms,
            nsys_total_kernel_gpu_time_ms,
        )
        if value is not None
    ]
    if raw_prefill_ms is not None and references:
        if not any(_within_factor(raw_prefill_ms, reference, 5.0) for reference in references):
            reason_codes.append("prefill_average_time_outside_5x_of_ncu_and_nsys")
    if raw_stage_prefill_ms is not None and references:
        if not any(_within_factor(raw_stage_prefill_ms, reference, 5.0) for reference in references):
            reason_codes.append("llm_prefill_stage_time_outside_5x_of_ncu_and_nsys")

    return runtime_profile_validation_payload(
        accepted=not reason_codes,
        reason_codes=reason_codes,
        extra_fields=extra_fields,
    )


def validate_decode_runtime_profile(
    *,
    runtime_profile_path: Optional[Path],
    metadata_payload: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    output_exists = bool(metadata_payload.get("output_exists"))
    requested_max_generate_length = metadata_payload.get("requested_max_generate_length")
    extra_fields: Dict[str, Any] = {
        "raw_prefill_ms": None,
        "raw_stage_prefill_ms": None,
        "raw_generation_ms_per_token": None,
        "raw_generation_tokens_per_second": None,
        "benchmark_prefill_ms": None,
        "benchmark_decode_ms_per_token": None,
    }

    if runtime_profile_path is None:
        return runtime_profile_validation_payload(
            accepted=False,
            reason_codes=["missing_runtime_profile_path"],
            extra_fields=extra_fields,
        )

    extracted = extract_runtime_profile_metadata(
        runtime_profile_path,
        requested_max_generate_length,
        output_exists,
    )
    raw_summary = copy.deepcopy(extracted.get("runtime_profile_raw_summary", {}))
    raw_stage_timings = copy.deepcopy(extracted.get("runtime_profile_raw_stage_timings", {}))
    validation = copy.deepcopy(extracted.get("runtime_profile_validation", {}))
    reason_codes = list(validation.get("reason_codes", []))

    prefill_section = raw_summary.get("prefill", {}) if isinstance(raw_summary, dict) else {}
    generation_section = raw_summary.get("generation", {}) if isinstance(raw_summary, dict) else {}
    prefill_stage = raw_stage_timings.get("llm_prefill", {}) if isinstance(raw_stage_timings, dict) else {}

    raw_prefill_ms = _positive_number(prefill_section.get("average_time_per_run_ms"))
    raw_stage_prefill_ms = _positive_number(prefill_stage.get("average_time_per_run_ms"))
    raw_generation_ms_per_token = _positive_number(generation_section.get("average_time_per_token_ms"))
    raw_generation_tokens_per_second = _positive_number(generation_section.get("tokens_per_second"))
    generated_tokens = int(generation_section.get("generated_tokens", 0) or 0)

    extra_fields["raw_prefill_ms"] = raw_prefill_ms
    extra_fields["raw_stage_prefill_ms"] = raw_stage_prefill_ms
    extra_fields["raw_generation_ms_per_token"] = raw_generation_ms_per_token
    extra_fields["raw_generation_tokens_per_second"] = raw_generation_tokens_per_second

    benchmark_prefill_ms = benchmark_metric_median(
        config,
        "prefill",
        "prefill",
        "average_time_per_run_ms",
    )
    benchmark_decode_ms_per_token = benchmark_metric_median(
        config,
        "decode",
        "generation",
        "average_time_per_token_ms",
    )
    extra_fields["benchmark_prefill_ms"] = benchmark_prefill_ms
    extra_fields["benchmark_decode_ms_per_token"] = benchmark_decode_ms_per_token

    if raw_prefill_ms is not None and benchmark_prefill_ms is not None:
        if not _within_factor(raw_prefill_ms, benchmark_prefill_ms, 5.0):
            reason_codes.append("decode_prefill_average_time_outside_5x_of_prefill_benchmark")
    if raw_stage_prefill_ms is not None and benchmark_prefill_ms is not None:
        if not _within_factor(raw_stage_prefill_ms, benchmark_prefill_ms, 5.0):
            reason_codes.append("decode_llm_prefill_stage_time_outside_5x_of_prefill_benchmark")

    if generated_tokens <= 1 and int(requested_max_generate_length or 0) > 1:
        reason_codes.append("decode_generation_has_insufficient_tokens_for_trusted_timing")
    if raw_generation_ms_per_token is not None and benchmark_decode_ms_per_token is not None:
        if not _within_factor(raw_generation_ms_per_token, benchmark_decode_ms_per_token, 10.0):
            reason_codes.append(
                "decode_generation_average_time_per_token_outside_10x_of_decode_benchmark"
            )

    return runtime_profile_validation_payload(
        accepted=not reason_codes,
        reason_codes=reason_codes,
        extra_fields=extra_fields,
    )


def apply_phase_runtime_profile_validation(
    *,
    config: Dict[str, Any],
    phase: str,
    metadata: Dict[str, Any],
    runtime_profile_path: Optional[Path],
) -> None:
    raw_summary = copy.deepcopy(metadata.get("runtime_profile_raw_summary", {}))
    raw_stage_timings = copy.deepcopy(metadata.get("runtime_profile_raw_stage_timings", {}))
    if not raw_summary and not raw_stage_timings and runtime_profile_path is not None:
        extracted = extract_runtime_profile_metadata(
            runtime_profile_path,
            metadata.get("requested_max_generate_length"),
            bool(metadata.get("output_exists")),
        )
        raw_summary = copy.deepcopy(extracted.get("runtime_profile_raw_summary", {}))
        raw_stage_timings = copy.deepcopy(extracted.get("runtime_profile_raw_stage_timings", {}))
        if raw_summary:
            metadata["runtime_profile_raw_summary"] = copy.deepcopy(raw_summary)
        if raw_stage_timings:
            metadata["runtime_profile_raw_stage_timings"] = copy.deepcopy(raw_stage_timings)
    if not raw_summary and not raw_stage_timings:
        return

    if phase == "decode":
        validation = validate_decode_runtime_profile(
            runtime_profile_path=runtime_profile_path,
            metadata_payload=metadata,
            config=config,
        )
    else:
        # Default to the generic structural validation for non-decode runs.
        validation = validate_runtime_profile_payload(raw_summary, raw_stage_timings)

    apply_runtime_profile_validation(
        metadata,
        raw_summary,
        raw_stage_timings,
        validation,
    )


def validate_ncu_summary_consistency(
    report_path: Path,
    ncu_summary: Dict[str, Any],
    *,
    refresh_cache: bool = False,
) -> Dict[str, Any]:
    slice_cache = load_ncu_slice_cache(report_path, refresh=refresh_cache)
    summary_total_ns = int(ncu_summary.get("total_gpu_time_ns", 0) or 0)
    cache_total_ns = int(slice_cache.get("summary", {}).get("total_gpu_time_ns", 0) or 0)
    delta_ns = abs(summary_total_ns - cache_total_ns)
    if delta_ns > 1_000_000:
        fail(
            "Nsight Compute summary mismatch for "
            f"{report_path}: summarize_ncu_report={summary_total_ns} ns, "
            f"slice_cache={cache_total_ns} ns, delta={delta_ns} ns."
        )
    return slice_cache


def infer_actual_output_token_count(
    runtime_profile: Dict[str, Any],
    requested_max_generate_length: Optional[Any],
    output_exists: bool,
) -> Optional[int]:
    if not output_exists:
        return None

    generation = runtime_profile.get("generation")
    generated_after_prefill = 0
    if isinstance(generation, dict):
        generated_after_prefill = int(generation.get("generated_tokens", 0) or 0)

    if generated_after_prefill > 0:
        return generated_after_prefill + 1

    try:
        max_generate_length = int(requested_max_generate_length)
    except (TypeError, ValueError):
        return None

    if max_generate_length <= 0:
        return 0
    return 1


def extract_runtime_profile_metadata(
    runtime_profile_path: Optional[Path],
    requested_max_generate_length: Optional[Any],
    output_exists: bool,
) -> Dict[str, Any]:
    if runtime_profile_path is None:
        return {}

    metadata: Dict[str, Any] = {
        "runtime_profile_json": str(runtime_profile_path),
        "runtime_profile_exists": runtime_profile_path.exists(),
        "runtime_profile_json_valid": False,
        "runtime_profile_valid": False,
    }
    if not runtime_profile_path.exists():
        return metadata

    try:
        runtime_profile = read_json(runtime_profile_path)
    except json.JSONDecodeError:
        metadata["runtime_profile_validation"] = runtime_profile_validation_payload(
            accepted=False,
            reason_codes=["invalid_runtime_profile_json"],
        )
        return metadata

    if not isinstance(runtime_profile, dict):
        metadata["runtime_profile_validation"] = runtime_profile_validation_payload(
            accepted=False,
            reason_codes=["runtime_profile_not_object"],
        )
        return metadata

    metadata.update(
        runtime_profile_metadata_fields(
            runtime_profile,
            requested_max_generate_length,
            output_exists,
        )
    )
    return metadata


def execute_inference_run(
    config: Dict[str, Any],
    runtime: Dict[str, Any],
    phase: str,
    input_path: Path,
    output_path: Path,
    input_metadata: Dict[str, Any],
    *,
    warmup_runs: int = 0,
    runtime_profile_output: Optional[Path] = None,
) -> Dict[str, Any]:
    if warmup_runs < 0:
        fail("--warmup-runs must be non-negative.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(runtime["llm_inference_path"]),
        "--engineDir",
        str(runtime["engine_dir"]),
        "--inputFile",
        str(input_path),
        "--outputFile",
        str(output_path),
    ]
    if warmup_runs > 0:
        cmd.extend(["--warmup", str(warmup_runs)])
    if runtime_profile_output is not None:
        runtime_profile_output.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(
            [
                "--dumpProfile",
                "--profileOutputFile",
                str(runtime_profile_output),
            ]
        )

    repo_root_str = runtime.get("repo_root")
    cwd = Path(str(repo_root_str)) if repo_root_str else None
    plugin_path_str = runtime.get("edgellm_plugin_path")
    env = os.environ.copy()
    if plugin_path_str:
        env["EDGELLM_PLUGIN_PATH"] = str(plugin_path_str)
        log(f"Resolved Edge-LLM plugin path: {plugin_path_str}")

    started = time.time()
    run(cmd, cwd=cwd, env=env)
    elapsed = round(time.time() - started, 3)

    metadata = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase,
        "workflow_backend": WORKFLOW_BACKEND,
        "requested_model_id": str(runtime.get("requested_model_id", REQUESTED_MODEL_ID)),
        "actual_model_id": str(runtime.get("actual_model_id", REQUESTED_MODEL_ID)),
        "precision": str(runtime.get("precision", precision_display_name())),
        "engine_dir": str(runtime["engine_dir"]),
        "llm_inference_path": str(runtime["llm_inference_path"]),
        "input_file": str(input_path),
        "output_file": str(output_path),
        "run_command": cmd,
        "elapsed_seconds": elapsed,
        "requested_max_generate_length": input_metadata.get("max_generate_length"),
        "phase_workload": input_metadata,
        "warmup_runs": int(warmup_runs),
    }
    metadata.update(extract_output_metadata(output_path))
    metadata.update(
        extract_runtime_profile_metadata(
            runtime_profile_output,
            input_metadata.get("max_generate_length"),
            bool(metadata.get("output_exists")),
        )
    )
    apply_phase_runtime_profile_validation(
        config=config,
        phase=phase,
        metadata=metadata,
        runtime_profile_path=runtime_profile_output,
    )
    if phase == "decode":
        selection = select_decode_steady_state_iterations(metadata.get("actual_output_token_count"))
        if selection:
            metadata["decode_steady_state_iteration_selection"] = selection
    return metadata


def build_inference_launch_spec(
    runtime: Dict[str, Any],
    phase: str,
    input_path: Path,
    output_path: Path,
    input_metadata: Dict[str, Any],
    *,
    warmup_runs: int = 0,
    runtime_profile_output: Optional[Path] = None,
) -> Dict[str, Any]:
    if warmup_runs < 0:
        fail("--warmup-runs must be non-negative.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(runtime["llm_inference_path"]),
        "--engineDir",
        str(runtime["engine_dir"]),
        "--inputFile",
        str(input_path),
        "--outputFile",
        str(output_path),
    ]
    if warmup_runs > 0:
        cmd.extend(["--warmup", str(warmup_runs)])
    if runtime_profile_output is not None:
        runtime_profile_output.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(
            [
                "--dumpProfile",
                "--profileOutputFile",
                str(runtime_profile_output),
            ]
        )

    repo_root_str = runtime.get("repo_root")
    cwd = Path(str(repo_root_str)) if repo_root_str else None
    plugin_path_str = runtime.get("edgellm_plugin_path")
    env_overrides: Dict[str, str] = {}
    if plugin_path_str:
        env_overrides["EDGELLM_PLUGIN_PATH"] = str(plugin_path_str)

    return {
        "prepared_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase,
        "workflow_backend": WORKFLOW_BACKEND,
        "requested_model_id": str(runtime.get("requested_model_id", REQUESTED_MODEL_ID)),
        "actual_model_id": str(runtime.get("actual_model_id", REQUESTED_MODEL_ID)),
        "precision": str(runtime.get("precision", precision_display_name())),
        "engine_dir": str(runtime["engine_dir"]),
        "llm_inference_path": str(runtime["llm_inference_path"]),
        "input_file": str(input_path),
        "output_file": str(output_path),
        "runtime_profile_json": str(runtime_profile_output) if runtime_profile_output is not None else None,
        "requested_max_generate_length": input_metadata.get("max_generate_length"),
        "phase_workload": copy.deepcopy(input_metadata),
        "warmup_runs": int(warmup_runs),
        "run_command": cmd,
        "cwd": str(cwd) if cwd is not None else None,
        "env_overrides": env_overrides,
    }


def emit_inference_launch_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    runtime = load_selected_runtime(config)
    phase = args.phase
    input_path, input_metadata = resolve_inference_input(
        config,
        runtime,
        phase,
        input_file=args.input_file,
        prompt_override=args.prompt,
        max_generate_length_override=args.max_generate_length,
    )
    output_path = Path(args.output_file).resolve() if args.output_file else runtime_output_path(config, phase)
    runtime_profile_output = (
        Path(args.runtime_profile_output).resolve() if args.runtime_profile_output else None
    )
    launch_spec = build_inference_launch_spec(
        runtime,
        phase,
        input_path,
        output_path,
        input_metadata,
        warmup_runs=args.warmup_runs,
        runtime_profile_output=runtime_profile_output,
    )

    if args.output:
        write_json(Path(args.output).resolve(), launch_spec)
    else:
        print(json.dumps(launch_spec, indent=2))
    return 0


def run_inference_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    runtime = load_selected_runtime(config)
    phase = args.phase
    input_path, input_metadata = resolve_inference_input(
        config,
        runtime,
        phase,
        input_file=args.input_file,
        prompt_override=args.prompt,
        max_generate_length_override=args.max_generate_length,
    )
    output_path = Path(args.output_file).resolve() if args.output_file else runtime_output_path(config, phase)
    runtime_profile_output = (
        Path(args.runtime_profile_output).resolve() if args.runtime_profile_output else None
    )
    metadata = execute_inference_run(
        config,
        runtime,
        phase,
        input_path,
        output_path,
        input_metadata,
        warmup_runs=args.warmup_runs,
        runtime_profile_output=runtime_profile_output,
    )

    if args.metadata_output:
        write_json(Path(args.metadata_output).resolve(), metadata)
    else:
        print(json.dumps(metadata, indent=2))

    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault(phase, {})
    phase_profile["last_output_json"] = str(output_path)
    phase_profile["last_runtime_metadata"] = metadata
    if metadata.get("runtime_profile_json"):
        phase_profile["last_runtime_profile_json"] = str(metadata["runtime_profile_json"])
    save_run_config(config)
    return 0


def refresh_runtime_metadata_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    metadata_path = Path(args.metadata).resolve()
    if not metadata_path.exists():
        fail(f"Metadata JSON was not found: {metadata_path}")

    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        fail(f"Metadata JSON must contain an object: {metadata_path}")

    phase = args.phase or metadata.get("phase")
    if phase not in {"prefill", "decode"}:
        fail("--phase must be provided when the metadata file does not include a valid phase.")

    runtime_profile_path = (
        Path(args.runtime_profile).resolve()
        if args.runtime_profile
        else Path(str(metadata.get("runtime_profile_json", ""))).resolve()
        if metadata.get("runtime_profile_json")
        else None
    )
    if runtime_profile_path is None:
        fail("No runtime profile path was provided and none is recorded in the metadata JSON.")

    output_path = (
        Path(args.output_file).resolve()
        if args.output_file
        else Path(str(metadata.get("output_file", ""))).resolve()
        if metadata.get("output_file")
        else None
    )
    if output_path is None:
        fail("No output file path was provided and none is recorded in the metadata JSON.")

    requested_max_generate_length = metadata.get("requested_max_generate_length")
    if args.requested_max_generate_length is not None:
        requested_max_generate_length = int(args.requested_max_generate_length)

    refreshed_metadata = copy.deepcopy(metadata)
    refreshed_metadata.update(extract_output_metadata(output_path))
    refreshed_metadata.update(
        extract_runtime_profile_metadata(
            runtime_profile_path,
            requested_max_generate_length,
            bool(refreshed_metadata.get("output_exists")),
        )
    )
    refreshed_metadata["phase"] = phase
    refreshed_metadata["output_file"] = str(output_path)
    refreshed_metadata["requested_max_generate_length"] = requested_max_generate_length
    apply_phase_runtime_profile_validation(
        config=config,
        phase=phase,
        metadata=refreshed_metadata,
        runtime_profile_path=runtime_profile_path,
    )
    if phase == "decode":
        selection = select_decode_steady_state_iterations(
            refreshed_metadata.get("actual_output_token_count")
        )
        if selection:
            refreshed_metadata["decode_steady_state_iteration_selection"] = selection
        else:
            refreshed_metadata.pop("decode_steady_state_iteration_selection", None)

    write_json(metadata_path, refreshed_metadata)
    log(f"Refreshed runtime metadata at {metadata_path}")
    return 0


def percentile_value(values: Sequence[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    sorted_values = sorted(float(value) for value in values)
    index = min(int(len(sorted_values) * percentile), len(sorted_values) - 1)
    return sorted_values[index]


def numeric_series_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}

    normalized = [float(value) for value in values]
    return {
        "count": len(normalized),
        "min": min(normalized),
        "max": max(normalized),
        "mean": statistics.fmean(normalized),
        "median": statistics.median(normalized),
        "p95": percentile_value(normalized, 0.95),
        "p99": percentile_value(normalized, 0.99),
        "stddev": statistics.pstdev(normalized) if len(normalized) > 1 else 0.0,
    }


def benchmark_output_path(config: Dict[str, Any], phase: str, run_index: int) -> Path:
    return Path(config["artifacts"]["runtime_dir"]) / MODEL_SLUG / f"{phase}_benchmark_run_{run_index:02d}_output.json"


def benchmark_runtime_profile_path(config: Dict[str, Any], phase: str, run_index: int) -> Path:
    return runtime_metadata_path(config, phase, f"benchmark_run_{run_index:02d}_runtime_profile")


def benchmark_metadata_path(config: Dict[str, Any], phase: str, run_index: int) -> Path:
    return runtime_metadata_path(config, phase, f"benchmark_run_{run_index:02d}_metadata")


def benchmark_summary_path(config: Dict[str, Any], phase: str) -> Path:
    return runtime_metadata_path(config, phase, "benchmark_summary")


def runtime_profile_section_from_metadata(
    metadata: Dict[str, Any],
    section_name: str,
) -> Optional[Dict[str, Any]]:
    runtime_profile_summary_payload = metadata.get("runtime_profile_summary")
    if not isinstance(runtime_profile_summary_payload, dict):
        return None
    section = runtime_profile_summary_payload.get(section_name)
    if not isinstance(section, dict):
        return None
    return section


def runtime_stage_from_metadata(
    metadata: Dict[str, Any],
    stage_id: str,
) -> Optional[Dict[str, Any]]:
    stage_timings = metadata.get("runtime_profile_stage_timings")
    if not isinstance(stage_timings, dict):
        return None
    stage = stage_timings.get(stage_id)
    if not isinstance(stage, dict):
        return None
    return stage


def build_benchmark_section_summary(
    run_metadata: Sequence[Dict[str, Any]],
    section_name: str,
    stage_id: str,
    metric_names: Sequence[str],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "present_in_runs": 0,
        "metrics": {},
    }

    for metadata in run_metadata:
        if runtime_profile_section_from_metadata(metadata, section_name):
            summary["present_in_runs"] += 1

    for metric_name in metric_names:
        values: List[float] = []
        for metadata in run_metadata:
            section = runtime_profile_section_from_metadata(metadata, section_name)
            if not section:
                continue
            value = section.get(metric_name)
            if isinstance(value, (int, float)):
                values.append(float(value))
        if values:
            summary["metrics"][metric_name] = numeric_series_stats(values)

    for metric_name in ("total_gpu_time_ms", "average_time_per_run_ms"):
        values = []
        for metadata in run_metadata:
            stage = runtime_stage_from_metadata(metadata, stage_id)
            if not stage:
                continue
            value = stage.get(metric_name)
            if isinstance(value, (int, float)):
                values.append(float(value))
        if values:
            summary["metrics"][f"stage_{metric_name}"] = numeric_series_stats(values)

    return summary


def _print_benchmark_table(summaries: Sequence[Dict[str, Any]]) -> None:
    if not summaries:
        return
    rows: List[Dict[str, Any]] = []
    outlier_lines: List[str] = []
    for summary in summaries:
        phase = summary.get("phase", "-")
        section_key = "prefill" if phase == "prefill" else "generation"
        section = summary.get("summary", {}).get(section_key, {})
        metrics = section.get("metrics", {}) if isinstance(section, dict) else {}
        tps = metrics.get("tokens_per_second", {}) if isinstance(metrics, dict) else {}
        ms_per_tok = metrics.get("average_time_per_token_ms", {}) if isinstance(metrics, dict) else {}
        if not tps.get("count"):
            rows.append(
                {
                    "phase": phase,
                    "n": 0,
                    "min_tps": "-",
                    "p50_tps": "-",
                    "p95_tps": "-",
                    "max_tps": "-",
                    "p50_ms_per_tok": "-",
                    "stddev_ms_per_tok": "-",
                }
            )
            continue
        rows.append(
            {
                "phase": phase,
                "n": int(tps["count"]),
                "min_tps": f"{tps['min']:.2f}",
                "p50_tps": f"{tps['median']:.2f}",
                "p95_tps": f"{tps['p95']:.2f}",
                "max_tps": f"{tps['max']:.2f}",
                "p50_ms_per_tok": f"{ms_per_tok['median']:.4f}" if ms_per_tok.get("count") else "-",
                "stddev_ms_per_tok": f"{ms_per_tok['stddev']:.4f}" if ms_per_tok.get("count") else "-",
            }
        )

        median = float(tps["median"])
        if median <= 0:
            continue
        per_run_values: List[Tuple[int, float]] = []
        for run in summary.get("runs", []):
            run_index = run.get("run_index")
            run_section = run.get(section_key) if isinstance(run, dict) else None
            if not isinstance(run_section, dict):
                continue
            value = run_section.get("tokens_per_second")
            if isinstance(value, (int, float)) and run_index is not None:
                per_run_values.append((int(run_index), float(value)))
        for run_index, value in per_run_values:
            if abs(value - median) / median > 0.10:
                outlier_lines.append(
                    f"  outlier ({phase}): run {run_index} = {value:.2f} tok/s "
                    f"(p50 {median:.2f}, deviation {((value - median) / median) * 100:+.1f}%)"
                )

    print("")
    print("benchmark summary:")
    print_table(
        rows,
        (
            ("phase", "phase"),
            ("n", "n"),
            ("min_tps", "min_tps"),
            ("p50_tps", "p50_tps"),
            ("p95_tps", "p95_tps"),
            ("max_tps", "max_tps"),
            ("p50_ms_per_tok", "p50_ms_per_tok"),
            ("stddev_ms_per_tok", "stddev_ms_per_tok"),
        ),
    )
    for line in outlier_lines:
        print(line)


def benchmark_phase_command(args: argparse.Namespace) -> int:
    if args.repeats <= 0:
        fail("--repeats must be positive.")
    if args.warmup_runs < 0:
        fail("--warmup-runs must be non-negative.")

    if args.phase == "both":
        summaries: List[Dict[str, Any]] = []
        for phase in ("prefill", "decode"):
            sub_args = argparse.Namespace(**vars(args))
            sub_args.phase = phase
            summary = _run_benchmark_phase(sub_args)
            summaries.append(summary)
        _print_benchmark_table(summaries)
        return 0

    summary = _run_benchmark_phase(args)
    _print_benchmark_table([summary])
    return 0


def _run_benchmark_phase(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_run_config()
    runtime = load_selected_runtime(config)
    phase = args.phase
    input_path, input_metadata = resolve_inference_input(
        config,
        runtime,
        phase,
        prompt_override=args.prompt,
        max_generate_length_override=args.max_generate_length,
    )

    collected_metadata: List[Dict[str, Any]] = []
    run_summaries: List[Dict[str, Any]] = []
    for run_index in range(1, args.repeats + 1):
        output_path = benchmark_output_path(config, phase, run_index)
        runtime_profile_path = benchmark_runtime_profile_path(config, phase, run_index)
        metadata_path = benchmark_metadata_path(config, phase, run_index)

        metadata = execute_inference_run(
            config,
            runtime,
            phase,
            input_path,
            output_path,
            input_metadata,
            warmup_runs=args.warmup_runs,
            runtime_profile_output=runtime_profile_path,
        )
        if not metadata.get("runtime_profile_valid"):
            fail(
                f"Benchmark run {run_index} did not produce a valid runtime profile at "
                f"{runtime_profile_path}."
            )

        write_json(metadata_path, metadata)
        collected_metadata.append(metadata)
        run_summaries.append(
            {
                "run_index": run_index,
                "metadata_json": str(metadata_path),
                "runtime_profile_json": metadata.get("runtime_profile_json"),
                "output_file": metadata.get("output_file"),
                "elapsed_seconds": metadata.get("elapsed_seconds"),
                "actual_output_token_count": metadata.get("actual_output_token_count"),
                "prefill": copy.deepcopy(runtime_profile_section_from_metadata(metadata, "prefill")),
                "generation": copy.deepcopy(runtime_profile_section_from_metadata(metadata, "generation")),
                "runtime_profile_stage_timings": copy.deepcopy(
                    metadata.get("runtime_profile_stage_timings", {})
                ),
            }
        )

    benchmark_summary = {
        "phase": phase,
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": config.get("workflow_id"),
        "requested_model_id": str(runtime.get("requested_model_id", REQUESTED_MODEL_ID)),
        "actual_model_id": str(runtime.get("actual_model_id", REQUESTED_MODEL_ID)),
        "precision": str(runtime.get("precision", config_export_precision(config))),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repeats": int(args.repeats),
        "warmup_runs": int(args.warmup_runs),
        "input_file": str(input_path),
        "phase_workload": copy.deepcopy(input_metadata),
        "runs": run_summaries,
        "summary": {
            "prefill": build_benchmark_section_summary(
                collected_metadata,
                "prefill",
                "llm_prefill",
                (
                    "reused_tokens",
                    "computed_tokens",
                    "average_tokens_per_run",
                    "average_time_per_run_ms",
                    "tokens_per_second",
                    "average_time_per_token_ms",
                ),
            ),
            "generation": build_benchmark_section_summary(
                collected_metadata,
                "generation",
                "llm_generation",
                (
                    "generated_tokens",
                    "average_tokens_per_run",
                    "tokens_per_second",
                    "average_time_per_token_ms",
                ),
            ),
            "actual_output_token_count": numeric_series_stats(
                [
                    float(metadata["actual_output_token_count"])
                    for metadata in collected_metadata
                    if metadata.get("actual_output_token_count") is not None
                ]
            ),
        },
    }

    summary_path = benchmark_summary_path(config, phase)
    write_json(summary_path, benchmark_summary)

    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault(phase, {})
    phase_profile["benchmark_summary_json"] = str(summary_path)
    phase_profile["benchmark_repeats"] = int(args.repeats)
    phase_profile["benchmark_warmup_runs"] = int(args.warmup_runs)
    phase_profile["benchmark_runtime_profile_jsons"] = [
        str(metadata.get("runtime_profile_json"))
        for metadata in collected_metadata
        if metadata.get("runtime_profile_json")
    ]
    phase_profile["benchmark_metadata_jsons"] = [str(run["metadata_json"]) for run in run_summaries]
    phase_profile["last_runtime_metadata"] = collected_metadata[-1]
    phase_profile["last_output_json"] = str(collected_metadata[-1]["output_file"])
    if collected_metadata[-1].get("runtime_profile_json"):
        phase_profile["last_runtime_profile_json"] = str(collected_metadata[-1]["runtime_profile_json"])
    save_run_config(config)

    log(f"Saved {phase} benchmark summary to {summary_path}")
    return benchmark_summary


def export_nsys_sqlite(report_path: Path) -> Path:
    sqlite_prefix = report_path.with_suffix(".sqlite")
    run(
        [
            "nsys",
            "export",
            "--type",
            "sqlite",
            "--force-overwrite=true",
            "--output",
            str(sqlite_prefix),
            str(report_path),
        ]
    )

    if sqlite_prefix.exists():
        return sqlite_prefix
    fail(f"Expected exported SQLite report was not created at {sqlite_prefix}")


def sqlite_table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def summarize_nsys_sqlite(
    sqlite_path: Path,
    phase_range_name: Optional[str] = None,
    top_limit: int = 20,
) -> Dict[str, Any]:
    with sqlite3.connect(str(sqlite_path)) as connection:
        connection.row_factory = sqlite3.Row

        def select_rows(query: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
            return list(connection.execute(query, tuple(params)).fetchall())

        def find_phase_window(range_name: str) -> Dict[str, Any]:
            if not sqlite_table_exists(connection, "NVTX_EVENTS"):
                fail(f"Nsight Systems SQLite report {sqlite_path} does not contain NVTX_EVENTS.")

            rows = select_rows(
                """
                SELECT start, end, domainId, text
                FROM NVTX_EVENTS
                WHERE text = ? AND end IS NOT NULL
                ORDER BY start
                """,
                (range_name,),
            )
            if not rows:
                fail(
                    f"Nsight Systems SQLite report {sqlite_path} does not contain the NVTX range "
                    f"{range_name!r}."
                )

            intervals = [(int(row["start"]), int(row["end"])) for row in rows]
            start_ns = min(start for start, _ in intervals)
            end_ns = max(end for _, end in intervals)
            total_duration_ns = sum(max(0, end - start) for start, end in intervals)
            return {
                "range_name": range_name,
                "match_count": len(intervals),
                "domain_ids": sorted({int(row["domainId"] or 0) for row in rows}),
                "start_ns": start_ns,
                "end_ns": end_ns,
                "span_ns": max(0, end_ns - start_ns),
                "span_ms": max(0, end_ns - start_ns) / 1_000_000.0,
                "total_duration_ns": total_duration_ns,
                "total_duration_ms": total_duration_ns / 1_000_000.0,
            }

        phase_capture = find_phase_window(phase_range_name) if phase_range_name else None
        phase_start_ns = int(phase_capture["start_ns"]) if phase_capture else None
        phase_end_ns = int(phase_capture["end_ns"]) if phase_capture else None

        def phase_predicate(alias: str) -> Tuple[str, Tuple[Any, ...]]:
            if phase_start_ns is None or phase_end_ns is None:
                return "", ()
            return f" WHERE {alias}.end > ? AND {alias}.start < ?", (phase_start_ns, phase_end_ns)

        def clip_interval(start_ns: int, end_ns: int) -> Tuple[int, int, int]:
            start_ns = int(start_ns)
            end_ns = int(end_ns)
            if phase_start_ns is None or phase_end_ns is None:
                return start_ns, end_ns, max(0, end_ns - start_ns)

            clipped_start_ns = max(start_ns, phase_start_ns)
            clipped_end_ns = min(end_ns, phase_end_ns)
            return clipped_start_ns, clipped_end_ns, max(0, clipped_end_ns - clipped_start_ns)

        def duration_stats_from_rows(rows: Sequence[sqlite3.Row]) -> Dict[str, Any]:
            durations: List[int] = []
            clipped_starts: List[int] = []
            clipped_ends: List[int] = []
            for row in rows:
                clipped_start_ns, clipped_end_ns, duration_ns = clip_interval(row["start"], row["end"])
                if duration_ns <= 0:
                    continue
                durations.append(duration_ns)
                clipped_starts.append(clipped_start_ns)
                clipped_ends.append(clipped_end_ns)

            total_ns = sum(durations)
            return {
                "count": len(durations),
                "total_ns": total_ns,
                "avg_ns": (float(total_ns) / len(durations)) if durations else 0.0,
                "min_ns": min(durations) if durations else 0,
                "max_ns": max(durations) if durations else 0,
                "start_ns": min(clipped_starts) if clipped_starts else 0,
                "end_ns": max(clipped_ends) if clipped_ends else 0,
                "span_ns": (
                    max(clipped_ends) - min(clipped_starts)
                    if clipped_starts and clipped_ends
                    else 0
                ),
            }

        def fetch_interval_rows(table_name: str, alias: str) -> List[sqlite3.Row]:
            if not sqlite_table_exists(connection, table_name):
                return []
            where_sql, params = phase_predicate(alias)
            return select_rows(
                f"SELECT {alias}.start AS start, {alias}.end AS end FROM {table_name} AS {alias}{where_sql}",
                params,
            )

        kernel_rows = fetch_interval_rows("CUPTI_ACTIVITY_KIND_KERNEL", "kernel")
        memcpy_rows = fetch_interval_rows("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")
        memset_rows = fetch_interval_rows("CUPTI_ACTIVITY_KIND_MEMSET", "memset")
        graph_rows = fetch_interval_rows("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "graph_trace")

        kernel_stats = duration_stats_from_rows(kernel_rows)
        memcpy_stats = duration_stats_from_rows(memcpy_rows)
        memset_stats = duration_stats_from_rows(memset_rows)
        graph_stats = duration_stats_from_rows(graph_rows)

        activity_starts = [
            stats["start_ns"]
            for stats in (kernel_stats, memcpy_stats, memset_stats, graph_stats)
            if int(stats["count"]) > 0
        ]
        activity_ends = [
            stats["end_ns"]
            for stats in (kernel_stats, memcpy_stats, memset_stats, graph_stats)
            if int(stats["count"]) > 0
        ]
        activity_bounds = {
            "start_ns": min(activity_starts) if activity_starts else 0,
            "end_ns": max(activity_ends) if activity_ends else 0,
            "span_ns": (
                max(activity_ends) - min(activity_starts)
                if activity_starts and activity_ends
                else 0
            ),
        }

        top_kernels: List[Dict[str, Any]] = []
        if sqlite_table_exists(connection, "CUPTI_ACTIVITY_KIND_KERNEL"):
            where_sql, params = phase_predicate("kernel")
            rows = select_rows(
                f"""
                SELECT
                    kernel.start AS start,
                    kernel.end AS end,
                    COALESCE(demangled.value, short_name.value, '<unknown>') AS kernel_name
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
                LEFT JOIN StringIds AS demangled ON kernel.demangledName = demangled.id
                LEFT JOIN StringIds AS short_name ON kernel.shortName = short_name.id
                {where_sql}
                """,
                params,
            )

            kernel_totals: Dict[str, Dict[str, Any]] = {}
            for row in rows:
                _, _, duration_ns = clip_interval(row["start"], row["end"])
                if duration_ns <= 0:
                    continue
                kernel_name = str(row["kernel_name"])
                entry = kernel_totals.setdefault(
                    kernel_name,
                    {
                        "kernel_name": kernel_name,
                        "launch_count": 0,
                        "total_duration_ns": 0,
                        "max_duration_ns": 0,
                    },
                )
                entry["launch_count"] += 1
                entry["total_duration_ns"] += duration_ns
                entry["max_duration_ns"] = max(int(entry["max_duration_ns"]), duration_ns)

            sorted_kernel_totals = sorted(
                kernel_totals.values(),
                key=lambda entry: (int(entry["total_duration_ns"]), int(entry["launch_count"])),
                reverse=True,
            )[:top_limit]
            for entry in sorted_kernel_totals:
                total_duration_ns = int(entry["total_duration_ns"])
                launch_count = int(entry["launch_count"])
                avg_duration_ns = float(total_duration_ns) / launch_count if launch_count else 0.0
                max_duration_ns = int(entry["max_duration_ns"])
                top_kernels.append(
                    {
                        "kernel_name": str(entry["kernel_name"]),
                        "launch_count": launch_count,
                        "total_duration_ns": total_duration_ns,
                        "total_duration_ms": total_duration_ns / 1_000_000.0,
                        "avg_duration_ns": avg_duration_ns,
                        "avg_duration_ms": avg_duration_ns / 1_000_000.0,
                        "max_duration_ns": max_duration_ns,
                        "max_duration_ms": max_duration_ns / 1_000_000.0,
                    }
                )

        top_memcpy: List[Dict[str, Any]] = []
        if sqlite_table_exists(connection, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            where_sql, params = phase_predicate("memcpy")
            rows = select_rows(
                f"""
                SELECT
                    memcpy.start AS start,
                    memcpy.end AS end,
                    memcpy.bytes AS bytes,
                    memcpy.streamId AS stream_id,
                    memcpy.contextId AS context_id,
                    COALESCE(copy_kind.label, CAST(memcpy.copyKind AS TEXT)) AS copy_kind
                FROM CUPTI_ACTIVITY_KIND_MEMCPY AS memcpy
                LEFT JOIN ENUM_CUDA_MEMCPY_OPER AS copy_kind ON memcpy.copyKind = copy_kind.id
                {where_sql}
                """,
                params,
            )

            memcpy_events: List[Dict[str, Any]] = []
            for row in rows:
                clipped_start_ns, clipped_end_ns, duration_ns = clip_interval(row["start"], row["end"])
                if duration_ns <= 0:
                    continue
                byte_count = int(row["bytes"] or 0)
                throughput_mb_per_s = (
                    (byte_count / 1_000_000.0) / (duration_ns / 1_000_000_000.0)
                    if duration_ns > 0
                    else 0.0
                )
                memcpy_events.append(
                    {
                        "copy_kind": str(row["copy_kind"]),
                        "bytes": byte_count,
                        "duration_ns": duration_ns,
                        "duration_ms": duration_ns / 1_000_000.0,
                        "throughput_mb_per_s": throughput_mb_per_s,
                        "stream_id": int(row["stream_id"] or 0),
                        "context_id": int(row["context_id"] or 0),
                        "start_ns": clipped_start_ns,
                        "end_ns": clipped_end_ns,
                    }
                )
            top_memcpy = sorted(
                memcpy_events,
                key=lambda entry: int(entry["duration_ns"]),
                reverse=True,
            )[:top_limit]

        top_memset: List[Dict[str, Any]] = []
        if sqlite_table_exists(connection, "CUPTI_ACTIVITY_KIND_MEMSET"):
            where_sql, params = phase_predicate("memset")
            rows = select_rows(
                f"""
                SELECT
                    memset.start AS start,
                    memset.end AS end,
                    memset.bytes AS bytes,
                    memset.value AS value,
                    memset.streamId AS stream_id,
                    memset.contextId AS context_id
                FROM CUPTI_ACTIVITY_KIND_MEMSET AS memset
                {where_sql}
                """,
                params,
            )

            memset_events: List[Dict[str, Any]] = []
            for row in rows:
                clipped_start_ns, clipped_end_ns, duration_ns = clip_interval(row["start"], row["end"])
                if duration_ns <= 0:
                    continue
                byte_count = int(row["bytes"] or 0)
                throughput_mb_per_s = (
                    (byte_count / 1_000_000.0) / (duration_ns / 1_000_000_000.0)
                    if duration_ns > 0
                    else 0.0
                )
                memset_events.append(
                    {
                        "bytes": byte_count,
                        "value": int(row["value"] or 0),
                        "duration_ns": duration_ns,
                        "duration_ms": duration_ns / 1_000_000.0,
                        "throughput_mb_per_s": throughput_mb_per_s,
                        "stream_id": int(row["stream_id"] or 0),
                        "context_id": int(row["context_id"] or 0),
                        "start_ns": clipped_start_ns,
                        "end_ns": clipped_end_ns,
                    }
                )
            top_memset = sorted(
                memset_events,
                key=lambda entry: int(entry["duration_ns"]),
                reverse=True,
            )[:top_limit]

        kernel_total_ns = int(kernel_stats["total_ns"])
        memcpy_total_ns = int(memcpy_stats["total_ns"])
        memset_total_ns = int(memset_stats["total_ns"])
        total_gpu_activity_ns = kernel_total_ns + memcpy_total_ns + memset_total_ns
        phase_wall_gpu_time_ns = (
            int(graph_stats["total_ns"])
            if int(graph_stats["count"]) > 0
            else int(activity_bounds["span_ns"])
        )
        phase_wall_source = "graph_trace" if int(graph_stats["count"]) > 0 else "activity_span"

        return {
            "phase_capture": phase_capture,
            "gpu_activity": {
                "kernel_launch_count": int(kernel_stats["count"]),
                "memcpy_count": int(memcpy_stats["count"]),
                "memset_count": int(memset_stats["count"]),
                "graph_launch_count": int(graph_stats["count"]),
                "total_kernel_gpu_time_ns": kernel_total_ns,
                "total_kernel_gpu_time_ms": kernel_total_ns / 1_000_000.0,
                "total_memcpy_gpu_time_ns": memcpy_total_ns,
                "total_memcpy_gpu_time_ms": memcpy_total_ns / 1_000_000.0,
                "total_memset_gpu_time_ns": memset_total_ns,
                "total_memset_gpu_time_ms": memset_total_ns / 1_000_000.0,
                "graph_total_gpu_time_ns": int(graph_stats["total_ns"]),
                "graph_total_gpu_time_ms": int(graph_stats["total_ns"]) / 1_000_000.0,
                "graph_avg_gpu_time_ns": float(graph_stats["avg_ns"]),
                "graph_avg_gpu_time_ms": float(graph_stats["avg_ns"]) / 1_000_000.0,
                "graph_min_gpu_time_ns": int(graph_stats["min_ns"]),
                "graph_min_gpu_time_ms": int(graph_stats["min_ns"]) / 1_000_000.0,
                "graph_max_gpu_time_ns": int(graph_stats["max_ns"]),
                "graph_max_gpu_time_ms": int(graph_stats["max_ns"]) / 1_000_000.0,
                "activity_start_ns": int(activity_bounds["start_ns"]),
                "activity_end_ns": int(activity_bounds["end_ns"]),
                "activity_span_gpu_time_ns": int(activity_bounds["span_ns"]),
                "activity_span_gpu_time_ms": int(activity_bounds["span_ns"]) / 1_000_000.0,
                "phase_wall_source": phase_wall_source,
                "phase_wall_gpu_time_ns": phase_wall_gpu_time_ns,
                "phase_wall_gpu_time_ms": phase_wall_gpu_time_ns / 1_000_000.0,
                "total_activity_gpu_time_ns": total_gpu_activity_ns,
                "total_activity_gpu_time_ms": total_gpu_activity_ns / 1_000_000.0,
                "total_captured_gpu_time_ns": total_gpu_activity_ns,
                "total_captured_gpu_time_ms": total_gpu_activity_ns / 1_000_000.0,
            },
            "top_kernels": top_kernels,
            "top_memcpy": top_memcpy,
            "top_memset": top_memset,
        }


def summarize_nsys_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    runtime = load_selected_runtime(config)
    report_path = Path(args.report).resolve()
    if not report_path.exists():
        fail(f"Nsight Systems report not found: {report_path}")

    sqlite_path = export_nsys_sqlite(report_path)
    phase_workload = copy.deepcopy(config["phase_workloads"][args.phase])
    phase_range_name = "LLM_PREFILL" if args.phase == "prefill" else "LLM_GENERATION"
    nsys_activity_summary = summarize_nsys_sqlite(sqlite_path, phase_range_name=phase_range_name)
    summary = {
        "phase": args.phase,
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": config["workflow_id"],
        "requested_model_id": runtime["requested_model_id"],
        "actual_model_id": runtime["actual_model_id"],
        "precision": runtime["precision"],
        "report_path": str(report_path),
        "sqlite_path": str(sqlite_path),
        "phase_workload": phase_workload,
        "nsys_activity_summary": nsys_activity_summary,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    summary_path = Path(config["artifacts"]["reports_dir"]) / f"{args.phase}_phase_summary.json"
    write_json(summary_path, summary)

    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault(args.phase, {})
    phase_profile.update(
        {
            "nsys_rep": str(report_path),
            "nsys_sqlite": str(sqlite_path),
            "summary_json": str(summary_path),
            "phase_definition": phase_workload,
            "nsys_activity_summary": nsys_activity_summary,
        }
    )
    save_run_config(config)

    log(f"Saved {args.phase} phase summary to {summary_path}")
    return 0


def clear_decode_steady_state_fields(phase_profile: Dict[str, Any]) -> None:
    for key in (
        "ncu_iteration_selection",
        "ncu_iteration_reports",
        "ncu_iteration_metadata_jsons",
        "ncu_iteration_runtime_profile_jsons",
        "ncu_iteration_summaries",
        "ncu_representative_iteration",
        "ncu_steady_state_summary_json",
    ):
        phase_profile.pop(key, None)


def register_ncu_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault(args.phase, {})
    report_path = Path(args.report).resolve()
    metadata_path = Path(args.metadata).resolve() if args.metadata else None
    runtime_profile_path = Path(args.runtime_profile).resolve() if args.runtime_profile else None

    if not report_path.exists():
        fail(f"Nsight Compute report was not found: {report_path}")

    ncu_summary = summarize_ncu_report(report_path)
    validate_ncu_summary_consistency(report_path, ncu_summary)
    registered_at = time.strftime("%Y-%m-%d %H:%M:%S")

    metadata_payload: Dict[str, Any] = {}
    if metadata_path and metadata_path.exists():
        metadata_payload = read_json(metadata_path)

    requested_max_new_tokens = args.requested_max_new_tokens
    if requested_max_new_tokens is None:
        requested_max_new_tokens = metadata_payload.get("requested_max_generate_length")
    if requested_max_new_tokens is None:
        requested_max_new_tokens = config["phase_workloads"][args.phase].get("max_generate_length")

    output_exists = bool(metadata_payload.get("output_exists"))
    if runtime_profile_path is not None:
        metadata_payload.update(
            extract_runtime_profile_metadata(
                runtime_profile_path,
                requested_max_new_tokens,
                output_exists,
            )
        )

    if args.phase == "prefill":
        prefill_runtime_validation = validate_prefill_ncu_runtime_profile(
            runtime_profile_path=runtime_profile_path,
            metadata_payload=metadata_payload,
            config=config,
            ncu_summary=ncu_summary,
        )
        raw_summary = copy.deepcopy(metadata_payload.get("runtime_profile_raw_summary", {}))
        raw_stage_timings = copy.deepcopy(
            metadata_payload.get("runtime_profile_raw_stage_timings", {})
        )
        apply_runtime_profile_validation(
            metadata_payload,
            raw_summary,
            raw_stage_timings,
            prefill_runtime_validation,
        )
        if not prefill_runtime_validation.get("accepted"):
            log(
                "Prefill runtime profile validation rejected "
                f"{runtime_profile_path}: "
                + ", ".join(prefill_runtime_validation.get("reason_codes", []))
            )

    actual_output_token_count = metadata_payload.get("actual_output_token_count")

    if metadata_path:
        metadata_payload["collection_backend"] = args.collection_backend
        metadata_payload["replay_mode"] = args.replay_mode
        metadata_payload["collection_profile"] = args.collection_profile
        metadata_payload["phase_filter"] = args.phase_filter
        metadata_payload["requested_max_generate_length"] = requested_max_new_tokens
        metadata_payload["actual_output_token_count"] = actual_output_token_count
        metadata_payload["report_created_at"] = registered_at
        metadata_payload["ncu_summary"] = ncu_summary
        if runtime_profile_path is not None:
            metadata_payload["runtime_profile_json"] = str(runtime_profile_path)
        write_json(metadata_path, metadata_payload)

    phase_profile["ncu_mode"] = SINGLE_REPORT_NCU_MODE
    phase_profile["ncu_rep"] = str(report_path)
    phase_profile["ncu_registered_at"] = registered_at
    phase_profile["ncu_collection_backend"] = args.collection_backend
    phase_profile["ncu_replay_mode"] = args.replay_mode
    phase_profile["ncu_collection_profile"] = args.collection_profile
    phase_profile["ncu_phase_filter"] = args.phase_filter
    phase_profile["ncu_requested_max_generate_length"] = requested_max_new_tokens
    phase_profile["ncu_actual_output_token_count"] = actual_output_token_count
    phase_profile["ncu_summary"] = ncu_summary
    if metadata_path:
        phase_profile["ncu_metadata_json"] = str(metadata_path)
    if runtime_profile_path is not None:
        phase_profile["ncu_runtime_profile_json"] = str(runtime_profile_path)
    if args.phase == "decode":
        clear_decode_steady_state_fields(phase_profile)

    save_run_config(config)
    return 0


def build_decode_steady_state_summary(
    *,
    phase_workload: Dict[str, Any],
    selection_metadata_path: Path,
    selection_metadata: Dict[str, Any],
    collection_backend: str,
    replay_mode: str,
    collection_profile: str,
    iteration_selection: Dict[str, Any],
    iteration_reports: Dict[int, Path],
    iteration_metadata_paths: Dict[int, Path],
    iteration_runtime_profile_paths: Dict[int, Path],
    registered_at: str,
) -> Dict[str, Any]:
    selected_iterations = [int(value) for value in iteration_selection.get("iterations", [])]
    representative_iteration = iteration_selection.get("representative_iteration")
    representative_key = str(representative_iteration) if representative_iteration is not None else None

    per_iteration: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []
    total_gpu_time_values: List[float] = []

    for iteration in selected_iterations:
        iteration_key = str(iteration)
        report_path = iteration_reports[iteration]
        metadata_path = iteration_metadata_paths.get(iteration)
        runtime_profile_path = iteration_runtime_profile_paths.get(iteration)
        metadata_payload = read_json(metadata_path) if metadata_path and metadata_path.exists() else {}
        iteration_phase_filter = str(
            metadata_payload.get("phase_filter")
            or decode_iteration_phase_filter_from_selection(
                iteration_selection,
                iteration,
                actual_output_token_count=selection_metadata.get("actual_output_token_count"),
            )
        )
        slice_cache = load_ncu_slice_cache(report_path)
        slice_summary = copy.deepcopy(slice_cache.get("summary", {}))
        ncu_summary = summarize_ncu_report(report_path)
        validate_ncu_summary_consistency(report_path, ncu_summary)

        total_gpu_time_ms = float(ncu_summary.get("total_gpu_time_ns", 0)) / 1_000_000.0
        total_gpu_time_values.append(total_gpu_time_ms)
        comparison_rows.append(
            {
                "iteration": iteration,
                "report_path": str(report_path),
                "phase_filter": iteration_phase_filter,
                "launch_skip": metadata_payload.get("ncu_launch_skip"),
                "launch_count": metadata_payload.get("ncu_launch_count"),
                "kernel_id_count": int(ncu_summary.get("kernel_id_count", 0)),
                "total_gpu_time_ms": total_gpu_time_ms,
                "gemm_kernel_ids": int(ncu_summary.get("family_counts", {}).get("gemm_like", 0)),
                "attention_kernel_ids": int(
                    ncu_summary.get("family_counts", {}).get("attention_like", 0)
                ),
            }
        )

        per_iteration[iteration_key] = {
            "iteration": iteration,
            "range_name": decode_iteration_range_name(iteration),
            "phase_filter": iteration_phase_filter,
            "launch_skip": metadata_payload.get("ncu_launch_skip"),
            "launch_count": metadata_payload.get("ncu_launch_count"),
            "selection_strategy": metadata_payload.get("ncu_selection_strategy"),
            "report_path": str(report_path),
            "metadata_json": str(metadata_path) if metadata_path else None,
            "runtime_profile_json": str(runtime_profile_path) if runtime_profile_path else None,
            "actual_output_token_count": metadata_payload.get("actual_output_token_count"),
            "ncu_summary": ncu_summary,
            "slice_summary": slice_summary,
            "top_kernels": top_ncu_kernel_rows(slice_cache.get("kernels", []), limit=10),
            "top_gemm_kernels": top_ncu_kernel_rows(
                slice_cache.get("kernels", []),
                family="gemm_like",
                limit=10,
            ),
        }

    representative_gemm_kernels = []
    if representative_key is not None and representative_key in per_iteration:
        representative_gemm_kernels = copy.deepcopy(
            per_iteration[representative_key].get("top_gemm_kernels", [])
        )

    return {
        "phase": "decode",
        "ncu_mode": DECODE_STEADY_STATE_MODE,
        "workflow_backend": WORKFLOW_BACKEND,
        "workflow_id": workflow_id_for_precision(
            selection_metadata.get("precision") or read_active_precision()
        ),
        "registered_at": registered_at,
        "selection_metadata_json": str(selection_metadata_path),
        "phase_workload": copy.deepcopy(phase_workload),
        "collection_backend": collection_backend,
        "replay_mode": replay_mode,
        "collection_profile": collection_profile,
        "iteration_selection": copy.deepcopy(iteration_selection),
        "representative_iteration": representative_iteration,
        "requested_max_generate_length": selection_metadata.get("requested_max_generate_length"),
        "actual_output_token_count": selection_metadata.get("actual_output_token_count"),
        "iteration_comparison": comparison_rows,
        "iteration_total_gpu_time_ms": numeric_series_stats(total_gpu_time_values),
        "per_iteration": per_iteration,
        "representative_gemm_kernels": representative_gemm_kernels,
    }


def register_decode_steady_state_ncu_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault("decode", {})

    selection_metadata_path = Path(args.selection_metadata).resolve()
    summary_output_path = Path(args.summary_output).resolve()
    if not selection_metadata_path.exists():
        fail(f"Decode steady-state selection metadata was not found: {selection_metadata_path}")

    selection_metadata = read_json(selection_metadata_path)
    iteration_selection = decode_iteration_selection_from_metadata(selection_metadata)
    selected_iterations = [int(value) for value in iteration_selection.get("iterations", [])]
    representative_iteration = iteration_selection.get("representative_iteration")
    if not selected_iterations:
        fail(
            "Decode steady-state selection metadata did not resolve any decode iterations. "
            "Rerun the decode probe with a workload that produces decode iterations."
        )
    if representative_iteration is None:
        fail("Decode steady-state selection metadata did not include a representative iteration.")

    iteration_reports = parse_iteration_path_specs(args.iteration_report, "--iteration-report")
    iteration_metadata_paths = parse_iteration_path_specs(
        args.iteration_metadata,
        "--iteration-metadata",
    )
    iteration_runtime_profile_paths = parse_iteration_path_specs(
        args.iteration_runtime_profile,
        "--iteration-runtime-profile",
    )

    missing_reports = [iteration for iteration in selected_iterations if iteration not in iteration_reports]
    if missing_reports:
        fail(
            "Missing decode steady-state Nsight Compute report paths for iterations: "
            + ", ".join(str(iteration) for iteration in missing_reports)
        )
    if representative_iteration not in iteration_reports:
        fail(
            f"Representative decode iteration {representative_iteration} does not have a registered report path."
        )

    registered_at = time.strftime("%Y-%m-%d %H:%M:%S")
    representative_metadata_json = None
    representative_runtime_profile_json = None
    representative_summary = None
    representative_requested_max_generate_length = selection_metadata.get("requested_max_generate_length")
    representative_phase_filter = decode_iteration_phase_filter_from_selection(
        iteration_selection,
        representative_iteration,
        actual_output_token_count=selection_metadata.get("actual_output_token_count"),
    )

    for iteration in selected_iterations:
        report_path = iteration_reports[iteration]
        if not report_path.exists():
            fail(f"Nsight Compute report was not found: {report_path}")

        metadata_path = iteration_metadata_paths.get(iteration)
        runtime_profile_path = iteration_runtime_profile_paths.get(iteration)
        metadata_payload = read_json(metadata_path) if metadata_path and metadata_path.exists() else {}
        iteration_phase_filter = str(
            metadata_payload.get("phase_filter")
            or decode_iteration_phase_filter_from_selection(
                iteration_selection,
                iteration,
                actual_output_token_count=selection_metadata.get("actual_output_token_count"),
            )
        )
        requested_max_new_tokens = metadata_payload.get("requested_max_generate_length")
        if requested_max_new_tokens is None:
            requested_max_new_tokens = selection_metadata.get("requested_max_generate_length")
        if requested_max_new_tokens is None:
            requested_max_new_tokens = config["phase_workloads"]["decode"].get("max_generate_length")

        ncu_summary = summarize_ncu_report(report_path)

        if metadata_path:
            metadata_payload["collection_backend"] = args.collection_backend
            metadata_payload["replay_mode"] = args.replay_mode
            metadata_payload["collection_profile"] = args.collection_profile
            metadata_payload["phase_filter"] = iteration_phase_filter
            metadata_payload["requested_max_generate_length"] = requested_max_new_tokens
            metadata_payload["actual_output_token_count"] = metadata_payload.get(
                "actual_output_token_count",
                selection_metadata.get("actual_output_token_count"),
            )
            metadata_payload["report_created_at"] = registered_at
            metadata_payload["ncu_iteration"] = iteration
            metadata_payload["ncu_range_name"] = decode_iteration_range_name(iteration)
            metadata_payload["ncu_summary"] = ncu_summary
            metadata_payload["decode_steady_state_iteration_selection"] = copy.deepcopy(iteration_selection)
            if runtime_profile_path is not None:
                metadata_payload["runtime_profile_json"] = str(runtime_profile_path)
            write_json(metadata_path, metadata_payload)

        if iteration == representative_iteration:
            representative_summary = ncu_summary
            representative_phase_filter = iteration_phase_filter
            if metadata_path is not None:
                representative_metadata_json = str(metadata_path)
            if runtime_profile_path is not None:
                representative_runtime_profile_json = str(runtime_profile_path)
            representative_requested_max_generate_length = requested_max_new_tokens

    steady_state_summary = build_decode_steady_state_summary(
        phase_workload=copy.deepcopy(config["phase_workloads"]["decode"]),
        selection_metadata_path=selection_metadata_path,
        selection_metadata=selection_metadata,
        collection_backend=args.collection_backend,
        replay_mode=args.replay_mode,
        collection_profile=args.collection_profile,
        iteration_selection=iteration_selection,
        iteration_reports=iteration_reports,
        iteration_metadata_paths=iteration_metadata_paths,
        iteration_runtime_profile_paths=iteration_runtime_profile_paths,
        registered_at=registered_at,
    )
    write_json(summary_output_path, steady_state_summary)

    clear_decode_steady_state_fields(phase_profile)
    phase_profile["ncu_mode"] = DECODE_STEADY_STATE_MODE
    phase_profile["ncu_rep"] = str(iteration_reports[representative_iteration])
    phase_profile["ncu_registered_at"] = registered_at
    phase_profile["ncu_collection_backend"] = args.collection_backend
    phase_profile["ncu_replay_mode"] = args.replay_mode
    phase_profile["ncu_collection_profile"] = args.collection_profile
    phase_profile["ncu_phase_filter"] = representative_phase_filter
    phase_profile["ncu_requested_max_generate_length"] = representative_requested_max_generate_length
    phase_profile["ncu_actual_output_token_count"] = selection_metadata.get("actual_output_token_count")
    phase_profile["ncu_summary"] = representative_summary or {}
    phase_profile["ncu_representative_iteration"] = representative_iteration
    phase_profile["ncu_iteration_selection"] = copy.deepcopy(iteration_selection)
    phase_profile["ncu_iteration_reports"] = {
        str(iteration): str(path)
        for iteration, path in sorted(iteration_reports.items())
    }
    phase_profile["ncu_iteration_metadata_jsons"] = {
        str(iteration): str(path)
        for iteration, path in sorted(iteration_metadata_paths.items())
        if path
    }
    phase_profile["ncu_iteration_runtime_profile_jsons"] = {
        str(iteration): str(path)
        for iteration, path in sorted(iteration_runtime_profile_paths.items())
        if path
    }
    phase_profile["ncu_iteration_summaries"] = copy.deepcopy(
        steady_state_summary.get("per_iteration", {})
    )
    phase_profile["ncu_steady_state_summary_json"] = str(summary_output_path)
    phase_profile["ncu_metadata_json"] = representative_metadata_json
    phase_profile["ncu_runtime_profile_json"] = representative_runtime_profile_json

    save_run_config(config)
    log(f"Saved decode steady-state NCU summary to {summary_output_path}")
    return 0


def _capabilities_payload_for_variant(
    variant: str,
    capabilities_path: Optional[Path],
) -> Optional[Dict[str, Any]]:
    if variant == "basic":
        return None
    if capabilities_path is None:
        capabilities_path = (
            precision_reports_dir(read_active_precision()) / "ncu_capabilities.json"
        )
    if not capabilities_path.exists():
        return None
    return read_json(capabilities_path)


def build_ncu_slice_cache_command(args: argparse.Namespace) -> int:
    report_path = Path(args.report).resolve()
    if not report_path.exists():
        fail(f"Nsight Compute report was not found: {report_path}")
    variant = args.variant or "basic"
    capabilities_path = Path(args.capabilities).resolve() if args.capabilities else None
    capabilities_payload = _capabilities_payload_for_variant(variant, capabilities_path)
    cache = load_ncu_slice_cache(
        report_path,
        refresh=args.refresh,
        variant=variant,
        capabilities=capabilities_payload,
    )
    cache_path = ncu_slice_cache_path(report_path, variant=variant)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "cache_path": str(cache_path),
                "variant": variant,
                "kernel_id_count": int(cache.get("summary", {}).get("kernel_id_count", 0) or 0),
                "kernel_name_count": int(
                    cache.get("summary", {}).get("kernel_name_count", 0) or 0
                ),
                "metric_presence": cache.get("metric_presence", []),
            },
            indent=2,
        )
    )
    return 0


def _resolve_variant_sections(
    variant: str,
    capabilities: Optional[Dict[str, Any]],
    *,
    source_only: bool = False,
) -> Tuple[List[str], List[str]]:
    if variant == "deep" and source_only:
        requested = list(DEEP_SOURCE_SECTIONS)
    elif variant == "deep":
        requested = list(DEEP_CORE_SECTIONS)
    elif variant == "cachevalid":
        requested = list(CACHE_VALIDATION_SECTIONS)
    else:
        fail(f"Unsupported variant for response-file build: {variant!r}")
        return [], []
    if capabilities is None:
        return requested, []
    available, unavailable = filter_sections_for_capability(requested, capabilities)
    return available, unavailable


def build_deep_response_file_command(args: argparse.Namespace) -> int:
    variant = args.variant
    if variant not in ("deep", "cachevalid"):
        fail(f"--variant must be 'deep' or 'cachevalid'. Got: {variant!r}")

    kernel_config_path = Path(args.kernel_config).resolve()
    if not kernel_config_path.exists():
        fail(f"Deep-kernel config was not found: {kernel_config_path}")
    kernel_config = read_json(kernel_config_path)

    default_selected_entries = deep_kernel_selection_entries_from_config(
        kernel_config,
        source_only=bool(args.source_only),
    )
    all_selected_entries = deep_kernel_selection_entries_from_config(
        kernel_config,
        source_only=False,
    )
    requested_canonical_kernels = _dedupe_preserve_order(
        [str(kernel_name).strip() for kernel_name in (args.canonical_kernel or []) if str(kernel_name).strip()]
    )
    selected_entries = list(default_selected_entries)
    if requested_canonical_kernels:
        entries_by_canonical_name = deep_kernel_selection_entries_by_canonical_name(
            all_selected_entries
        )
        missing_requested = [
            kernel_name
            for kernel_name in requested_canonical_kernels
            if kernel_name not in entries_by_canonical_name
        ]
        if missing_requested:
            fail(
                "Requested canonical kernel(s) are absent from the deep-kernel config: "
                + ", ".join(missing_requested)
            )
        selected_entries = [
            entries_by_canonical_name[kernel_name]
            for kernel_name in requested_canonical_kernels
        ]

    if args.source_only and not selected_entries:
        fail(
            "deep_source_kernels is empty in the kernel config; "
            "lower DL_NCU_DEEP_SOURCE_N or skip the source pass."
        )
    kernel_name_regex = compile_deep_kernel_name_regex(selected_entries)
    if not kernel_name_regex:
        kernel_name_regex = str(kernel_config.get("kernel_name_regex") or "").strip()
    if not kernel_name_regex:
        fail(
            "Deep-kernel config is missing a usable kernel_name_regex. "
            "Re-run select-deep-kernels to regenerate it."
        )

    capabilities_path: Optional[Path] = None
    if args.capabilities:
        capabilities_path = Path(args.capabilities).resolve()
        if not capabilities_path.exists():
            fail(f"NCU capabilities snapshot was not found: {capabilities_path}")
    capabilities = read_json(capabilities_path) if capabilities_path else None

    sections_available, sections_unavailable = _resolve_variant_sections(
        variant, capabilities, source_only=args.source_only
    )
    if not sections_available:
        fail(
            "No NCU sections are available for the requested capture variant. "
            "Re-run ncu-preflight or pass --capabilities."
        )

    # Resolve deep alias raw metric names so they are explicitly captured during
    # the NCU run — section-based import does not store queryable raw counters.
    _, alias_resolution = metrics_list_for_variant(variant, capabilities)
    alias_raw_metrics = _dedupe_preserve_order(
        [
            str(raw_metric)
            for entry in alias_resolution.values()
            for raw_metric in entry.get("resolved_raw_metrics", [])
            if str(raw_metric).strip() and entry.get("available")
        ]
    )

    extra_metrics: List[str] = list(alias_raw_metrics)
    if args.extra_metrics:
        for m in args.extra_metrics.split(","):
            m = m.strip()
            if m and m not in extra_metrics:
                extra_metrics.append(m)

    output_path = Path(args.output).resolve()
    response_path = build_deep_ncu_response_file(
        output_path,
        kernel_name_regex=kernel_name_regex,
        sections=sections_available,
        kernel_name_base=str(kernel_config.get("kernel_name_base", NCU_KERNEL_NAME_BASE)),
        rename_kernels=str(kernel_config.get("rename_kernels", "off")),
        extra_metrics=extra_metrics or None,
    )

    selection_summary = deep_kernel_selection_summary(selected_entries)
    selected_canonical_kernel_count = (
        selection_summary["selected_canonical_kernel_count"]
        or int(kernel_config.get("selected_canonical_kernel_count") or 0)
        or int(kernel_config.get("predicted_kernel_match_count") or 0)
    )
    known_raw_kernel_name_count = (
        selection_summary["known_raw_kernel_name_count"]
        or int(kernel_config.get("known_raw_kernel_name_count") or 0)
    )
    predicted_launch_match_count = (
        selection_summary["predicted_launch_match_count"]
        or int(kernel_config.get("predicted_launch_match_count") or 0)
    )

    payload = {
        "kernel_config": str(kernel_config_path),
        "response_file": str(response_path),
        "variant": variant,
        "source_only": bool(args.source_only),
        "requested_canonical_kernels": requested_canonical_kernels,
        "kernel_name_regex": kernel_name_regex,
        "sections_resolved": sections_available,
        "sections_unavailable": sections_unavailable,
        "extra_metrics_in_response_file": extra_metrics,
        "predicted_kernel_match_count": int(
            selected_canonical_kernel_count
            or kernel_config.get("predicted_kernel_match_count")
        ),
        "selected_canonical_kernel_count": selected_canonical_kernel_count,
        "known_raw_kernel_name_count": known_raw_kernel_name_count,
        "predicted_launch_match_count": predicted_launch_match_count,
        "max_kernels_per_run": int(kernel_config.get("max_kernels_per_run") or 0),
        "kernel_name_base": str(kernel_config.get("kernel_name_base", NCU_KERNEL_NAME_BASE)),
        "rename_kernels": str(kernel_config.get("rename_kernels", "off")),
    }
    print(json.dumps(payload, indent=2))
    return 0


def nvtx_smoke_test_command(args: argparse.Namespace) -> int:
    if not args.inference_command:
        fail(
            "nvtx-smoke-test requires the inference command after '--' "
            "(e.g. nvtx-smoke-test ... -- /path/to/launcher.sh)."
        )

    smoke_report_path = Path(args.smoke_report).resolve()
    inference_cwd = Path(args.cwd).resolve() if args.cwd else None
    inference_env: Optional[Dict[str, str]] = None
    if args.env_passthrough:
        inference_env = os.environ.copy()

    result = run_nvtx_smoke_test(
        nvtx_include=args.nvtx_include,
        kernel_name_regex=args.kernel_name_regex,
        inference_command=list(args.inference_command),
        smoke_report_path=smoke_report_path,
        inference_cwd=inference_cwd,
        inference_env=inference_env,
    )
    print(json.dumps(result, indent=2))
    return 0


def _resolve_deep_section_decode(
    config: Dict[str, Any],
    iteration: int,
    variant: str,
) -> Dict[str, Any]:
    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault("decode", {})
    section_key = "cache_validation" if variant == "cachevalid" else variant
    section = phase_profile.setdefault(section_key, {})
    if not isinstance(section, dict):
        section = {}
        phase_profile[section_key] = section
    iterations_block = section.setdefault("iterations", {})
    if not isinstance(iterations_block, dict):
        iterations_block = {}
        section["iterations"] = iterations_block
    iteration_entry = iterations_block.setdefault(str(iteration), {})
    if not isinstance(iteration_entry, dict):
        iteration_entry = {}
        iterations_block[str(iteration)] = iteration_entry
    return iteration_entry


def _parse_optional_int(value: Optional[Any]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def register_deep_ncu_command(args: argparse.Namespace) -> int:
    if args.variant not in ("deep", "cachevalid"):
        fail(f"--variant must be 'deep' or 'cachevalid'. Got: {args.variant!r}")
    if args.phase == "decode" and args.iteration is None:
        fail("--iteration is required for register-deep-ncu --phase decode.")

    config = load_run_config()
    profiles = config.setdefault("profiles", {})
    phase_profile = profiles.setdefault(args.phase, {})

    report_path = Path(args.report).resolve()
    if not report_path.exists():
        fail(f"Nsight Compute report was not found: {report_path}")

    capabilities_path: Optional[Path] = None
    if args.platform_json:
        capabilities_path = Path(args.platform_json).resolve()
        if not capabilities_path.exists():
            fail(f"Platform/capabilities snapshot was not found: {capabilities_path}")
    capabilities_payload = read_json(capabilities_path) if capabilities_path else None

    kernel_config_path: Optional[Path] = None
    selected_entries: List[Dict[str, Any]] = []
    if args.kernel_config:
        kernel_config_path = Path(args.kernel_config).resolve()
        if not kernel_config_path.exists():
            fail(f"Deep-kernel config was not found: {kernel_config_path}")
        selected_entries = deep_kernel_selection_entries_from_config(read_json(kernel_config_path))

    slice_cache = load_ncu_slice_cache(
        report_path,
        refresh=False,
        variant=args.variant,
        capabilities=capabilities_payload,
    )
    slice_cache_path = ncu_slice_cache_path(report_path, variant=args.variant)
    ncu_summary = summarize_ncu_report(report_path)
    registered_at = time.strftime("%Y-%m-%d %H:%M:%S")

    sections_resolved: List[str] = []
    sections_unavailable: List[str] = []
    if args.sections_resolved:
        try:
            sections_resolved = list(json.loads(args.sections_resolved))
        except json.JSONDecodeError as exc:
            fail(f"--sections-resolved must be valid JSON list: {exc}")
    if args.sections_unavailable:
        try:
            sections_unavailable = list(json.loads(args.sections_unavailable))
        except json.JSONDecodeError as exc:
            fail(f"--sections-unavailable must be valid JSON list: {exc}")

    metric_presence = slice_cache.get("metric_presence", [])
    report_stat = report_path.stat()
    actual_match_count = (
        int(args.actual_match_count)
        if args.actual_match_count is not None
        else int(ncu_summary.get("kernel_id_count") or 0)
    )
    selection_summary = deep_kernel_selection_summary(selected_entries)
    if selection_summary["selected_canonical_kernel_count"] <= 0:
        predicted_match_count = _parse_optional_int(args.predicted_match_count)
        if predicted_match_count is not None:
            selection_summary["selected_canonical_kernel_count"] = predicted_match_count
    primary_coverage = deep_kernel_capture_coverage(selected_entries, slice_cache)

    supplemental_reports: List[Dict[str, Any]] = []
    supplemental_slice_caches: List[Dict[str, Any]] = []
    for supplemental_report in args.coverage_supplemental_report or []:
        supplemental_report_path = Path(supplemental_report).resolve()
        if not supplemental_report_path.exists():
            fail(f"Supplemental Nsight Compute report was not found: {supplemental_report_path}")
        supplemental_slice_cache = load_ncu_slice_cache(
            supplemental_report_path,
            refresh=False,
            variant=args.variant,
            capabilities=capabilities_payload,
        )
        supplemental_slice_caches.append(supplemental_slice_cache)
        supplemental_coverage = deep_kernel_capture_coverage(selected_entries, supplemental_slice_cache)
        supplemental_reports.append(
            {
                "coverage_role": "missing-kernel-source-recovery",
                "ncu_rep": str(supplemental_report_path),
                "ncu_slice_cache": str(
                    ncu_slice_cache_path(supplemental_report_path, variant=args.variant)
                ),
                "captured_selected_canonical_kernels": supplemental_coverage[
                    "captured_selected_canonical_kernels"
                ],
            }
        )

    coverage_aggregation_mode = (
        "primary_plus_supplemental_union" if supplemental_slice_caches else "primary_only"
    )
    coverage = (
        deep_kernel_capture_coverage_from_caches(
            selected_entries,
            [slice_cache, *supplemental_slice_caches],
        )
        if supplemental_slice_caches
        else primary_coverage
    )

    determinism: Dict[str, Any] = {
        "replay_mode": str(args.replay_mode or ""),
        "cache_control": str(args.cache_control or ""),
        "graph_profiling": str(args.graph_profiling or ""),
    }
    if args.replay_mode_used:
        determinism["replay_mode_used"] = str(args.replay_mode_used)
    if args.strict_failed_reason:
        determinism["strict_failed_reason"] = str(args.strict_failed_reason)

    capture_metadata: Dict[str, Any] = {
        "variant": args.variant,
        "ncu_rep": str(report_path),
        "ncu_slice_cache": str(slice_cache_path),
        "ncu_summary": ncu_summary,
        "ncu_report_size_bytes": report_stat.st_size,
        "kernel_filter_regex": args.kernel_filter_regex,
        "response_file": str(Path(args.response_file).resolve()) if args.response_file else None,
        "kernel_config": str(kernel_config_path) if kernel_config_path is not None else None,
        "sections_resolved": sections_resolved,
        "sections_unavailable": sections_unavailable,
        "predicted_kernel_match_count": _parse_optional_int(args.predicted_match_count),
        "selected_canonical_kernel_count": selection_summary["selected_canonical_kernel_count"],
        "known_raw_kernel_name_count": selection_summary["known_raw_kernel_name_count"],
        "predicted_launch_match_count": selection_summary["predicted_launch_match_count"],
        "actual_match_count": actual_match_count,
        "coverage_aggregation_mode": coverage_aggregation_mode,
        "captured_canonical_kernel_count": coverage["captured_canonical_kernel_count"],
        "captured_launch_count": coverage["captured_launch_count"],
        "captured_selected_canonical_kernels": coverage["captured_selected_canonical_kernels"],
        "missing_selected_canonical_kernels": coverage["missing_selected_canonical_kernels"],
        "primary_report_coverage": primary_coverage,
        "supplemental_reports": supplemental_reports,
        "metric_presence": metric_presence,
        "determinism": determinism,
        "platform_capabilities_json": (
            str(capabilities_path) if capabilities_path is not None else None
        ),
        "registered_at": registered_at,
    }
    if capabilities_payload is not None:
        capture_metadata["platform"] = {
            "ncu_version": capabilities_payload.get("ncu_version"),
            "cuda_version": capabilities_payload.get("cuda_version"),
            "driver_version": capabilities_payload.get("driver_version"),
            "gpu_name": capabilities_payload.get("gpu_name"),
            "gpu_arch": capabilities_payload.get("gpu_arch"),
            "compute_capability": capabilities_payload.get("compute_capability"),
            "tensorrt_version": capabilities_payload.get("tensorrt_version"),
            "edge_llm_repo_root": capabilities_payload.get("edge_llm_repo_root"),
            "edge_llm_git_commit": capabilities_payload.get("edge_llm_git_commit"),
            "platform_metadata_source": capabilities_payload.get("platform_metadata_source"),
        }

    if args.phase == "decode":
        iteration_entry = _resolve_deep_section_decode(config, int(args.iteration), args.variant)
        iteration_entry.clear()
        iteration_entry.update(capture_metadata)
        iteration_entry["iteration"] = int(args.iteration)
        iteration_entry["range_name"] = decode_iteration_range_name(int(args.iteration))
        section_key = "cache_validation" if args.variant == "cachevalid" else args.variant
        section = phase_profile.setdefault(section_key, {})
        section["ncu_mode"] = DECODE_STEADY_STATE_MODE
    else:
        section_key = "cache_validation" if args.variant == "cachevalid" else args.variant
        section = phase_profile.setdefault(section_key, {})
        for stale_key in list(section.keys()):
            if stale_key in {"iterations"}:
                continue
            section.pop(stale_key, None)
        section.update(capture_metadata)
        section["ncu_mode"] = SINGLE_REPORT_NCU_MODE

    save_run_config(config)
    log(
        f"Registered {args.variant} NCU report for {args.phase}"
        + (f" iter={args.iteration}" if args.iteration is not None else "")
        + f" at {report_path}"
    )
    print(
        json.dumps(
            {
                "phase": args.phase,
                "variant": args.variant,
                "iteration": _parse_optional_int(args.iteration),
                "ncu_rep": str(report_path),
                "ncu_slice_cache": str(slice_cache_path),
                "actual_match_count": actual_match_count,
                "predicted_match_count": _parse_optional_int(args.predicted_match_count),
                "selected_canonical_kernel_count": selection_summary["selected_canonical_kernel_count"],
                "known_raw_kernel_name_count": selection_summary["known_raw_kernel_name_count"],
                "predicted_launch_match_count": selection_summary["predicted_launch_match_count"],
                "coverage_aggregation_mode": coverage_aggregation_mode,
                "captured_canonical_kernel_count": coverage["captured_canonical_kernel_count"],
                "captured_launch_count": coverage["captured_launch_count"],
                "captured_selected_canonical_kernels": coverage["captured_selected_canonical_kernels"],
                "missing_selected_canonical_kernels": coverage["missing_selected_canonical_kernels"],
                "primary_report_coverage": primary_coverage,
                "supplemental_reports": supplemental_reports,
                "sections_resolved": sections_resolved,
                "sections_unavailable": sections_unavailable,
                "metric_presence": metric_presence,
                "determinism": determinism,
            },
            indent=2,
        )
    )
    return 0


def default_precision_comparison_output_path(
    phase: str,
    *,
    decode_iteration: Optional[int] = None,
) -> Path:
    if phase == "decode" and decode_iteration is not None:
        return LEGACY_SHARED_REPORTS_DIR / f"precision_comparison_decode_iter{int(decode_iteration):03d}.json"
    return LEGACY_SHARED_REPORTS_DIR / f"precision_comparison_{phase}.json"


def default_deep_kernel_config_output_path(
    precision: str,
    phase: str,
    *,
    iteration: Optional[int] = None,
) -> Path:
    if phase == "decode" and iteration is not None:
        filename = f"deep_kernel_config_decode_iter{int(iteration):03d}.json"
    else:
        filename = f"deep_kernel_config_{phase}.json"
    return precision_reports_dir(precision) / filename


def compare_precisions_command(args: argparse.Namespace) -> int:
    weights = parse_selection_weights_arg(args.weights)
    per_precision_infos = [
        load_basic_ncu_slice_cache(
            precision,
            args.phase,
            decode_iteration=args.decode_iter,
        )
        for precision in SUPPORTED_PRECISIONS
    ]

    canonical_rows_by_precision: Dict[str, List[Dict[str, Any]]] = {}
    row_lookup_by_precision: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    family_aggregates: List[Dict[str, Any]] = []
    nvtx_aggregate_rows: List[Dict[str, Any]] = []
    nvtx_available_flags: List[bool] = []
    precision_inputs: Dict[str, Dict[str, Any]] = {}

    for info in per_precision_infos:
        precision = str(info["precision"])
        slice_cache = info["slice_cache"]
        canonical_rows = canonical_kernel_rows_from_cache(slice_cache)
        canonical_rows_by_precision[precision] = canonical_rows
        row_lookup_by_precision[precision] = {
            (str(row["family"]), str(row["canonical_kernel_name"])): row
            for row in canonical_rows
        }
        family_aggregates.extend(
            build_family_aggregates(args.phase, precision, canonical_rows)
        )
        precision_inputs[precision] = {
            "report_path": str(info["report_path"]),
            "slice_cache_path": str(ncu_slice_cache_path(Path(info["report_path"]))),
            "selected_iteration": info["iteration"],
            "total_gpu_time_ns": int(slice_cache.get("summary", {}).get("total_gpu_time_ns", 0) or 0),
        }

        nvtx_rows, nvtx_available = build_nvtx_op_aggregates(
            precision,
            args.phase,
            canonical_rows,
        )
        nvtx_aggregate_rows.extend(nvtx_rows)
        nvtx_available_flags.append(nvtx_available)

    nvtx_available = bool(nvtx_available_flags) and all(nvtx_available_flags)
    if not nvtx_available:
        nvtx_aggregate_rows = []

    all_keys: List[Tuple[str, str]] = sorted(
        {
            key
            for lookup in row_lookup_by_precision.values()
            for key in lookup.keys()
        },
        key=lambda item: (item[0], item[1]),
    )

    matched_kernels: List[Dict[str, Any]] = []
    unmatched_kernels: Dict[str, List[Dict[str, Any]]] = {
        precision: []
        for precision in SUPPORTED_PRECISIONS
    }
    unmatched_runtime_fraction: Dict[str, float] = {}

    for precision in SUPPORTED_PRECISIONS:
        precision_rows = row_lookup_by_precision[precision]
        unmatched_total_duration_ns = 0
        for key, row in precision_rows.items():
            present_precisions = [
                candidate
                for candidate in SUPPORTED_PRECISIONS
                if key in row_lookup_by_precision[candidate]
            ]
            if len(present_precisions) == 1:
                unmatched_total_duration_ns += int(row.get("total_duration_ns") or 0)
                unmatched_kernels[precision].append(
                    {
                        "family": row["family"],
                        "canonical_kernel_name": row["canonical_kernel_name"],
                        "count": int(row.get("count") or 0),
                        "total_duration_ns": int(row.get("total_duration_ns") or 0),
                        "duration_ratio": float(row.get("duration_ratio") or 0.0),
                        "avg_sm_pct": row.get("avg_sm_pct"),
                        "avg_mem_pct": row.get("avg_mem_pct"),
                        "avg_warps_pct": row.get("avg_warps_pct"),
                        "raw_kernel_names": list(row.get("raw_kernel_names", [])),
                    }
                )

        total_gpu_time_ns = int(precision_inputs[precision]["total_gpu_time_ns"] or 0)
        unmatched_runtime_fraction[precision] = (
            float(unmatched_total_duration_ns) / float(total_gpu_time_ns)
            if total_gpu_time_ns > 0
            else 0.0
        )
        unmatched_kernels[precision].sort(
            key=lambda row: (
                -(row.get("total_duration_ns") or 0),
                row["family"],
                row["canonical_kernel_name"],
            )
        )

    for key in all_keys:
        family, canonical_name = key
        present_precisions = [
            precision
            for precision in SUPPORTED_PRECISIONS
            if key in row_lookup_by_precision[precision]
        ]
        if len(present_precisions) < 2:
            continue

        per_precision: Dict[str, Dict[str, Any]] = {}
        component_values: Dict[str, List[float]] = {
            "duration_ratio": [],
            "sm_pct": [],
            "mem_pct": [],
            "warps_pct": [],
        }
        max_per_precision_duration_ns = 0
        for precision in present_precisions:
            row = row_lookup_by_precision[precision][key]
            per_precision[precision] = {
                "count": int(row.get("count") or 0),
                "total_duration_ns": int(row.get("total_duration_ns") or 0),
                "duration_ratio": float(row.get("duration_ratio") or 0.0),
                "avg_sm_pct": row.get("avg_sm_pct"),
                "avg_mem_pct": row.get("avg_mem_pct"),
                "avg_warps_pct": row.get("avg_warps_pct"),
                "raw_kernel_names": list(row.get("raw_kernel_names", [])),
            }
            component_values["duration_ratio"].append(float(row.get("duration_ratio") or 0.0))
            if row.get("avg_sm_pct") is not None:
                component_values["sm_pct"].append(float(row["avg_sm_pct"]))
            if row.get("avg_mem_pct") is not None:
                component_values["mem_pct"].append(float(row["avg_mem_pct"]))
            if row.get("avg_warps_pct") is not None:
                component_values["warps_pct"].append(float(row["avg_warps_pct"]))
            max_per_precision_duration_ns = max(
                max_per_precision_duration_ns,
                int(row.get("total_duration_ns") or 0),
            )

        component_payload: Dict[str, Dict[str, Any]] = {}
        selection_score_terms: List[float] = []
        for component_key, values in component_values.items():
            delta_value: Optional[float]
            if len(values) >= 2:
                delta_value = max(values) - min(values)
            else:
                delta_value = None
            normalized_delta = normalize_selection_component(component_key, delta_value)
            component_payload[component_key] = {
                "weight": float(weights[component_key]),
                "delta": delta_value,
                "normalized_delta": normalized_delta,
            }
            if normalized_delta is not None:
                selection_score_terms.append(float(weights[component_key]) * normalized_delta * normalized_delta)

        matched_kernels.append(
            {
                "family": family,
                "canonical_kernel_name": canonical_name,
                "match_precision_count": len(present_precisions),
                "present_in_precisions": present_precisions,
                "max_per_precision_duration_ns": max_per_precision_duration_ns,
                "selection_score": math.sqrt(sum(selection_score_terms)),
                "selection_score_components": component_payload,
                "per_precision": per_precision,
            }
        )

    matched_kernels.sort(
        key=lambda row: (
            -(row.get("selection_score") or 0.0),
            -(row.get("max_per_precision_duration_ns") or 0),
            row["family"],
            row["canonical_kernel_name"],
        )
    )
    family_aggregates.sort(key=lambda row: (row["precision"], NCU_FAMILIES.index(row["family"])))
    nvtx_aggregate_rows.sort(key=lambda row: (row["precision"], row["nvtx_op"]))

    for family in (
        "quantize_like",
        "dequantize_like",
        "kvcache_like",
        "norm_like",
        "layout_convert_like",
    ):
        family_total = sum(
            int(row.get("kernel_count") or 0)
            for row in family_aggregates
            if row.get("family") == family
        )
        if family_total == 0:
            log(f"Info: compare-precisions found no kernels in optional family {family}.")

    output_path = path_for_json_output(
        args.out,
        default_precision_comparison_output_path(
            args.phase,
            decode_iteration=args.decode_iter if args.phase == "decode" else None,
        ),
    )

    payload = {
        "phase": args.phase,
        "iteration": args.decode_iter if args.phase == "decode" else None,
        "generated_at_utc": utc_timestamp(),
        "kernel_name_base": NCU_KERNEL_NAME_BASE,
        "disclaimer": (
            "selection_score is for kernel selection only; use family_aggregates and "
            "nvtx_op_aggregates as the primary bottleneck-shift evidence."
        ),
        "primary_evidence": ["family_aggregates", "nvtx_op_aggregates"],
        "secondary_evidence": ["matched_kernels"],
        "weights": weights,
        "precision_inputs": precision_inputs,
        "family_aggregates": family_aggregates,
        "nvtx_op_aggregates": nvtx_aggregate_rows,
        "matched_kernels": matched_kernels,
        "unmatched_kernels": unmatched_kernels,
        "comparison_caveats": {
            "unmatched_runtime_fraction": unmatched_runtime_fraction,
            "nvtx_op_aggregates_available": nvtx_available,
        },
        "metadata": {
            "nvtx_op_aggregates_available": nvtx_available,
            "supported_precisions": list(SUPPORTED_PRECISIONS),
        },
    }
    write_json(output_path, payload, sort_keys=False)
    log(f"Saved cross-precision comparison to {output_path}")
    print(json.dumps({"output_path": str(output_path)}, indent=2))
    return 0


def _candidate_sort_key(candidate: Dict[str, Any]) -> Tuple[float, int, str]:
    return (
        float(candidate.get("selection_score") or -1.0),
        int(candidate.get("max_per_precision_duration_ns") or 0),
        str(candidate.get("canonical_kernel_name", "")),
    )


def _family_duration_sort_key(candidate: Dict[str, Any]) -> Tuple[int, float, str]:
    return (
        int(candidate.get("max_per_precision_duration_ns") or 0),
        float(candidate.get("selection_score") or -1.0),
        str(candidate.get("canonical_kernel_name", "")),
    )


def _selection_comparison_path_for_phase(
    active_precision: str,
    phase: str,
    *,
    iteration: Optional[int] = None,
) -> Path:
    if phase == "prefill":
        return default_precision_comparison_output_path("prefill")

    representative_iteration = resolve_precision_decode_iteration(active_precision)
    representative_path = default_precision_comparison_output_path(
        "decode",
        decode_iteration=representative_iteration,
    )
    if representative_path.exists():
        return representative_path

    if iteration is not None:
        explicit_path = default_precision_comparison_output_path(
            "decode",
            decode_iteration=iteration,
        )
        if explicit_path.exists():
            return explicit_path

    return default_precision_comparison_output_path("decode")


def _deep_kernel_selection_entry_for_candidate(
    candidate: Dict[str, Any],
    active_rows_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    canonical_name = str(candidate.get("canonical_kernel_name") or "").strip()
    active_cache_row = active_rows_by_name.get(canonical_name, {})
    selection_row = dict(active_cache_row)
    selection_row.update(
        {
            "family": str(
                candidate.get("family")
                or active_cache_row.get("family")
                or classify_kernel_family(canonical_name)
            ),
            "canonical_kernel_name": canonical_name,
            "count": int(candidate.get("count") or active_cache_row.get("count") or 0),
            "total_duration_ns": int(
                candidate.get("total_duration_ns")
                or active_cache_row.get("total_duration_ns")
                or 0
            ),
            "selection_score": _optional_float(candidate.get("selection_score")),
        }
    )
    return deep_kernel_selection_entry_from_row(selection_row)


def _ambiguity_score(candidate: Dict[str, Any]) -> float:
    values: List[float] = []
    for key in ("avg_sm_pct", "avg_mem_pct", "avg_warps_pct"):
        value = candidate.get(key)
        if not isinstance(value, (int, float)):
            continue
        values.append(max(0.0, 1.0 - min(abs(float(value) - 50.0), 50.0) / 50.0))
    if len(values) < 2:
        return -1.0
    return float(sum(values) / len(values))


def select_deep_kernels_command(args: argparse.Namespace) -> int:
    active_precision = read_active_precision()
    if args.phase == "decode" and args.iteration is None:
        fail("--iteration is required when --phase decode is selected.")

    config_output_path = path_for_json_output(
        args.config_out,
        default_deep_kernel_config_output_path(
            active_precision,
            args.phase,
            iteration=args.iteration if args.phase == "decode" else None,
        ),
    )
    if config_output_path.exists() and not args.force:
        fail(
            f"Deep-kernel config already exists and is editable: {config_output_path}. "
            "Pass --force to regenerate it."
        )

    comparison_path = _selection_comparison_path_for_phase(
        active_precision,
        args.phase,
        iteration=args.iteration if args.phase == "decode" else None,
    )
    if not comparison_path.exists():
        fail(
            f"Required precision comparison file was not found: {comparison_path}. "
            "Run compare-precisions for this phase first."
        )
    comparison_payload = read_json(comparison_path)
    if not comparison_payload:
        fail(f"Precision comparison file is empty or invalid: {comparison_path}")

    selection_reference_iteration = args.iteration if args.phase == "decode" else None
    if args.phase == "decode" and args.iteration is not None:
        requested_report_path, _ = resolve_basic_ncu_report_path(
            active_precision,
            "decode",
            decode_iteration=args.iteration,
        )
        if not requested_report_path.exists():
            representative_iteration = resolve_precision_decode_iteration(active_precision)
            representative_report_path, _ = resolve_basic_ncu_report_path(
                active_precision,
                "decode",
                decode_iteration=representative_iteration,
            )
            if not representative_report_path.exists():
                fail(
                    f"Missing basic-set Nsight Compute report for precision {active_precision} "
                    f"(decode iteration {args.iteration}) and the representative fallback "
                    f"iteration {representative_iteration}: {representative_report_path}"
                )
            selection_reference_iteration = representative_iteration
            log(
                "Info: no Phase 1 basic-set report exists for decode iteration "
                f"{args.iteration}; using representative iteration "
                f"{representative_iteration} as the read-side selection reference."
            )

    active_info = load_basic_ncu_slice_cache(
        active_precision,
        args.phase,
        decode_iteration=selection_reference_iteration,
    )
    active_rows_by_name = {
        str(row["canonical_kernel_name"]): row
        for row in canonical_kernel_rows_from_cache(active_info["slice_cache"])
    }

    candidate_rows: List[Dict[str, Any]] = []
    for matched_row in comparison_payload.get("matched_kernels", []):
        per_precision = matched_row.get("per_precision", {})
        active_row = per_precision.get(active_precision)
        if not isinstance(active_row, dict):
            continue
        canonical_name = str(matched_row.get("canonical_kernel_name", ""))
        active_cache_row = active_rows_by_name.get(canonical_name)
        if active_cache_row is None:
            continue
        candidate_rows.append(
            {
                "family": str(matched_row.get("family", active_cache_row.get("family", "other"))),
                "canonical_kernel_name": canonical_name,
                "selection_score": matched_row.get("selection_score"),
                "max_per_precision_duration_ns": int(
                    matched_row.get("max_per_precision_duration_ns") or 0
                ),
                "count": int(active_row.get("count") or active_cache_row.get("count") or 0),
                "total_duration_ns": int(
                    active_row.get("total_duration_ns")
                    or active_cache_row.get("total_duration_ns")
                    or 0
                ),
                "avg_sm_pct": active_row.get("avg_sm_pct", active_cache_row.get("avg_sm_pct")),
                "avg_mem_pct": active_row.get("avg_mem_pct", active_cache_row.get("avg_mem_pct")),
                "avg_warps_pct": active_row.get("avg_warps_pct", active_cache_row.get("avg_warps_pct")),
            }
        )

    for unmatched_row in comparison_payload.get("unmatched_kernels", {}).get(active_precision, []):
        canonical_name = str(unmatched_row.get("canonical_kernel_name", ""))
        active_cache_row = active_rows_by_name.get(canonical_name)
        if active_cache_row is None:
            continue
        candidate_rows.append(
            {
                "family": str(unmatched_row.get("family", active_cache_row.get("family", "other"))),
                "canonical_kernel_name": canonical_name,
                "selection_score": None,
                "max_per_precision_duration_ns": int(
                    unmatched_row.get("total_duration_ns")
                    or active_cache_row.get("total_duration_ns")
                    or 0
                ),
                "count": int(unmatched_row.get("count") or active_cache_row.get("count") or 0),
                "total_duration_ns": int(
                    unmatched_row.get("total_duration_ns")
                    or active_cache_row.get("total_duration_ns")
                    or 0
                ),
                "avg_sm_pct": unmatched_row.get("avg_sm_pct", active_cache_row.get("avg_sm_pct")),
                "avg_mem_pct": unmatched_row.get("avg_mem_pct", active_cache_row.get("avg_mem_pct")),
                "avg_warps_pct": unmatched_row.get("avg_warps_pct", active_cache_row.get("avg_warps_pct")),
            }
        )

    deduped_candidates: Dict[str, Dict[str, Any]] = {}
    for candidate in candidate_rows:
        canonical_name = str(candidate["canonical_kernel_name"])
        existing = deduped_candidates.get(canonical_name)
        if existing is None:
            deduped_candidates[canonical_name] = candidate
            continue
        if _candidate_sort_key(candidate) > _candidate_sort_key(existing):
            deduped_candidates[canonical_name] = candidate
    candidate_rows = list(deduped_candidates.values())

    candidates_by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for candidate in candidate_rows:
        candidates_by_family[str(candidate["family"])].append(candidate)

    candidate_rows_by_name = {
        str(candidate["canonical_kernel_name"]): candidate
        for candidate in candidate_rows
    }

    def entries_for_names(kernel_names: Sequence[str]) -> List[Dict[str, Any]]:
        return [
            _deep_kernel_selection_entry_for_candidate(
                candidate_rows_by_name[str(kernel_name)],
                active_rows_by_name,
            )
            for kernel_name in kernel_names
            if str(kernel_name) in candidate_rows_by_name
        ]

    deep_core_kernel_names: Dict[str, List[str]] = {}
    for family in NCU_FAMILIES:
        family_candidates = candidates_by_family.get(family, [])
        if not family_candidates:
            if family in {
                "quantize_like",
                "dequantize_like",
                "kvcache_like",
                "norm_like",
                "layout_convert_like",
            }:
                log(f"Info: no active-precision candidates for optional family {family}.")
            continue

        by_duration = sorted(
            family_candidates,
            key=_family_duration_sort_key,
            reverse=True,
        )[: args.top_n_per_family]
        by_shift = sorted(
            family_candidates,
            key=_candidate_sort_key,
            reverse=True,
        )[: args.top_n_shift]

        ordered_names: List[str] = []
        seen_names = set()
        for candidate in [*by_duration, *by_shift]:
            canonical_name = str(candidate["canonical_kernel_name"])
            if canonical_name in seen_names:
                continue
            ordered_names.append(canonical_name)
            seen_names.add(canonical_name)

        if ordered_names:
            deep_core_kernel_names[family] = ordered_names

    source_candidates = sorted(
        candidate_rows,
        key=lambda candidate: (
            float(candidate.get("selection_score") or -1.0),
            _ambiguity_score(candidate),
            int(candidate.get("total_duration_ns") or 0),
            str(candidate.get("canonical_kernel_name", "")),
        ),
        reverse=True,
    )
    deep_source_kernel_names = [
        str(candidate["canonical_kernel_name"])
        for candidate in source_candidates[: args.source_counter_n]
    ]

    cache_validation_names: List[str] = []
    chosen_validation_names = set()
    for family in ("attention_like", "kvcache_like"):
        family_candidates = sorted(
            candidates_by_family.get(family, []),
            key=_candidate_sort_key,
            reverse=True,
        )
        if not family_candidates:
            log(f"Info: cache-validation family slot {family} is empty for {active_precision}.")
            continue
        canonical_name = str(family_candidates[0]["canonical_kernel_name"])
        cache_validation_names.append(canonical_name)
        chosen_validation_names.add(canonical_name)

    tertiary_family = (
        "dequantize_like"
        if candidates_by_family.get("dequantize_like")
        else "layout_convert_like"
    )
    tertiary_candidates = sorted(
        candidates_by_family.get(tertiary_family, []),
        key=_candidate_sort_key,
        reverse=True,
    )
    if tertiary_candidates:
        canonical_name = str(tertiary_candidates[0]["canonical_kernel_name"])
        if canonical_name not in chosen_validation_names:
            cache_validation_names.append(canonical_name)
            chosen_validation_names.add(canonical_name)
    else:
        log(
            "Info: cache-validation layout/dequant slot is empty for "
            f"{active_precision} ({tertiary_family})."
        )

    overall_shift_candidates = sorted(
        candidate_rows,
        key=_candidate_sort_key,
        reverse=True,
    )
    if overall_shift_candidates:
        canonical_name = str(overall_shift_candidates[0]["canonical_kernel_name"])
        if canonical_name not in chosen_validation_names:
            cache_validation_names.append(canonical_name)
            chosen_validation_names.add(canonical_name)

    cache_validation_names = cache_validation_names[: args.cache_validation_max_kernels]

    all_selected_names: List[str] = []
    for kernel_names in deep_core_kernel_names.values():
        all_selected_names.extend(kernel_names)
    all_selected_names.extend(deep_source_kernel_names)
    all_selected_names.extend(cache_validation_names)

    deduped_selected_names: List[str] = []
    seen_selected_names = set()
    for kernel_name in all_selected_names:
        if kernel_name in seen_selected_names:
            continue
        deduped_selected_names.append(kernel_name)
        seen_selected_names.add(kernel_name)

    if not deduped_selected_names:
        fail(
            f"No deep-kernel candidates were selected for {active_precision} {args.phase}. "
            "Check the comparison JSON and basic-set slice cache inputs."
        )

    if len(deduped_selected_names) > args.max_kernels_per_run:
        fail(
            "Selected canonical kernel count "
            f"{len(deduped_selected_names)} exceeds --max-kernels-per-run {args.max_kernels_per_run}. "
            "Lower --top-n-per-family or --top-n-shift and regenerate the config."
        )

    deep_core_kernel_entries = {
        family: entries_for_names(kernel_names)
        for family, kernel_names in deep_core_kernel_names.items()
    }
    deep_source_kernel_entries = entries_for_names(deep_source_kernel_names)
    cache_validation_kernel_entries = entries_for_names(cache_validation_names)
    selected_entries = entries_for_names(deduped_selected_names)
    kernel_name_regex = compile_deep_kernel_name_regex(selected_entries)
    if not kernel_name_regex:
        fail("Selected deep-kernel entries did not produce a usable kernel-name regex.")

    selection_summary = deep_kernel_selection_summary(selected_entries)
    predicted_match_count = selection_summary["selected_canonical_kernel_count"]

    payload = {
        "phase": args.phase,
        "iteration": args.iteration if args.phase == "decode" else None,
        "active_precision": active_precision,
        "kernel_name_base": NCU_KERNEL_NAME_BASE,
        "rename_kernels": "off",
        "deep_core_kernels": deep_core_kernel_entries,
        "deep_source_kernels": deep_source_kernel_entries,
        "cache_validation_kernels": cache_validation_kernel_entries,
        "kernel_name_regex": kernel_name_regex,
        "predicted_kernel_match_count": predicted_match_count,
        "selected_canonical_kernel_count": selection_summary["selected_canonical_kernel_count"],
        "known_raw_kernel_name_count": selection_summary["known_raw_kernel_name_count"],
        "predicted_launch_match_count": selection_summary["predicted_launch_match_count"],
        "max_kernels_per_run": args.max_kernels_per_run,
        "source_comparison_file": path_text_relative_to_root(comparison_path),
        "generated_at_utc": utc_timestamp(),
        "editable": True,
    }
    write_json(config_output_path, payload, sort_keys=False)
    log(f"Saved deep-kernel selection config to {config_output_path}")
    print(
        json.dumps(
            {
                "config_path": str(config_output_path),
                "predicted_kernel_match_count": predicted_match_count,
                "selected_canonical_kernel_count": selection_summary["selected_canonical_kernel_count"],
                "known_raw_kernel_name_count": selection_summary["known_raw_kernel_name_count"],
                "predicted_launch_match_count": selection_summary["predicted_launch_match_count"],
            },
            indent=2,
        )
    )
    return 0


def ncu_preflight_command(args: argparse.Namespace) -> int:
    active_precision = read_active_precision()
    output_path = path_for_json_output(
        args.out,
        precision_reports_dir(active_precision) / "ncu_capabilities.json",
    )
    if output_path.exists() and not args.force:
        log(f"Reusing existing NCU capability snapshot at {output_path}")
        print(json.dumps(read_json(output_path), indent=2))
        return 0

    ncu_path = command_path("ncu")
    if not ncu_path:
        fail("ncu was not found in PATH. Source edge_llm_env.sh or use the numbered wrapper.")

    version_output = run([ncu_path, "--version"], capture_output=True).stdout
    sections_output = run([ncu_path, "--list-sections"], capture_output=True).stdout
    sets_output = run([ncu_path, "--list-sets"], capture_output=True).stdout
    metrics_output = run(
        [ncu_path, "--query-metrics", "--query-metrics-mode", "all"],
        capture_output=True,
    ).stdout

    config = load_run_config(active_precision)
    build_versions = collect_existing_build_versions(config)
    platform_metadata = collect_platform_metadata()

    capabilities = {
        "available_sections": parse_identifier_table(sections_output),
        "available_sets": parse_identifier_table(sets_output),
        "available_metrics": parse_identifier_table(metrics_output),
    }
    deep_core_available, deep_core_unavailable = filter_sections_for_capability(
        DEEP_CORE_SECTIONS,
        capabilities,
    )
    deep_source_available, deep_source_unavailable = filter_sections_for_capability(
        DEEP_SOURCE_SECTIONS,
        capabilities,
    )
    cache_validation_available, cache_validation_unavailable = filter_sections_for_capability(
        CACHE_VALIDATION_SECTIONS,
        capabilities,
    )

    version_match = re.search(r"Version\s+([0-9.]+(?:\.[0-9]+)*)", version_output)
    payload = {
        "generated_at_utc": utc_timestamp(),
        "active_precision": active_precision,
        "kernel_name_base": NCU_KERNEL_NAME_BASE,
        "ncu_version": version_match.group(1) if version_match is not None else version_output.splitlines()[-1].strip(),
        "cuda_version": platform_metadata.get("cuda_version") or build_versions.get("cuda_version"),
        "driver_version": platform_metadata.get("driver_version"),
        "gpu_name": platform_metadata.get("gpu_name"),
        "gpu_arch": platform_metadata.get("gpu_arch"),
        "compute_capability": platform_metadata.get("compute_capability"),
        "tensorrt_version": build_versions.get("tensorrt_version"),
        "edge_llm_repo_root": build_versions.get("edge_llm_repo_root"),
        "edge_llm_git_commit": build_versions.get("edge_llm_git_commit"),
        "available_sections": capabilities["available_sections"],
        "available_sets": capabilities["available_sets"],
        "available_metrics": capabilities["available_metrics"],
        "deep_core_sections_requested": list(DEEP_CORE_SECTIONS),
        "deep_core_sections_available": deep_core_available,
        "deep_core_sections_unavailable": deep_core_unavailable,
        "deep_source_sections_requested": list(DEEP_SOURCE_SECTIONS),
        "deep_source_sections_available": deep_source_available,
        "deep_source_sections_unavailable": deep_source_unavailable,
        "cache_validation_sections_requested": list(CACHE_VALIDATION_SECTIONS),
        "cache_validation_sections_available": cache_validation_available,
        "cache_validation_sections_unavailable": cache_validation_unavailable,
        "metric_alias_resolution": resolve_metric_aliases(METRIC_ALIASES, capabilities),
        "platform_metadata_source": platform_metadata.get("platform_metadata_source"),
        "platform_metadata": platform_metadata,
    }
    write_json(output_path, payload, sort_keys=False)
    log(f"Saved NCU capability snapshot to {output_path}")
    print(json.dumps({"output_path": str(output_path)}, indent=2))
    return 0


def _phase_report_path(config: Dict[str, Any], phase: str, suffix: str) -> Path:
    return Path(config["artifacts"]["reports_dir"]) / f"{phase}{suffix}"


def _resolved_ncu_report_for_phase(phase_profile: Dict[str, Any], phase: str) -> Optional[Path]:
    if phase == "decode" and phase_profile.get("ncu_mode") == DECODE_STEADY_STATE_MODE:
        iteration_reports = decode_iteration_reports_from_phase_profile(phase_profile)
        representative = phase_profile.get("ncu_representative_iteration")
        if representative is not None and int(representative) in iteration_reports:
            return iteration_reports[int(representative)]
        if iteration_reports:
            return next(iter(sorted(iteration_reports.items())))[1]
        return None
    ncu_rep = phase_profile.get("ncu_rep")
    return Path(str(ncu_rep)).resolve() if ncu_rep else None


def _render_kv_section(title: str, pairs: Sequence[Tuple[str, Any]]) -> Tuple[List[str], List[str]]:
    txt = ["", f"{title}:"]
    md = ["", f"## {title}", ""]
    for label, value in pairs:
        txt.append(f"  {label}: {value}")
        md.append(f"- **{label}:** {value}")
    return txt, md


def _render_table_section(
    title: str,
    columns: Sequence[Tuple[str, str]],
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    txt: List[str] = ["", f"{title}:"]
    md: List[str] = ["", f"### {title}", ""]
    if not rows:
        txt.append("  (no data)")
        md.append("_(no data)_")
        return txt, md

    widths = []
    for key, header in columns:
        width = len(header)
        for row in rows:
            width = max(width, len(str(row.get(key, ""))))
        widths.append(width)
    txt.append("  " + "  ".join(header.ljust(width) for (_, header), width in zip(columns, widths)))
    txt.append("  " + "  ".join("-" * width for width in widths))
    for row in rows:
        txt.append(
            "  "
            + "  ".join(
                str(row.get(key, "")).ljust(width)
                for (key, _), width in zip(columns, widths)
            )
        )

    md.append("| " + " | ".join(header for _, header in columns) + " |")
    md.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        md.append("| " + " | ".join(str(row.get(key, "")) for key, _ in columns) + " |")
    return txt, md


def _phase_perf_pairs(
    phase: str,
    phase_summary: Optional[Dict[str, Any]],
    benchmark_summary: Optional[Dict[str, Any]],
) -> List[Tuple[str, Any]]:
    pairs: List[Tuple[str, Any]] = []
    if not isinstance(phase_summary, dict):
        pairs.append(("nsys_summary", "not generated yet (run script 07/09)"))
    else:
        nsys = phase_summary.get("nsys_activity_summary", {})
        gpu = nsys.get("gpu_activity", {})
        phase_capture = nsys.get("phase_capture", {})
        wall_ms = phase_capture.get("total_duration_ms")
        kernel_ms = gpu.get("total_kernel_gpu_time_ms")
        wall_eff = (
            f"{(kernel_ms / wall_ms) * 100:.2f}%"
            if isinstance(wall_ms, (int, float)) and wall_ms and isinstance(kernel_ms, (int, float))
            else "-"
        )
        pairs.extend(
            [
                ("phase_wall_ms", f"{wall_ms:.3f}" if isinstance(wall_ms, (int, float)) else "-"),
                ("kernel_gpu_time_ms", f"{kernel_ms:.3f}" if isinstance(kernel_ms, (int, float)) else "-"),
                ("kernel_launches", gpu.get("kernel_launch_count", "-")),
                ("memcpy_count", gpu.get("memcpy_count", "-")),
                ("wall_efficiency", wall_eff),
            ]
        )

    if not isinstance(benchmark_summary, dict):
        pairs.append(("tokens_per_second", "not benchmarked yet (run script 14)"))
        return pairs

    summary_block = benchmark_summary.get("summary", {})
    section_key = "prefill" if phase == "prefill" else "generation"
    section = summary_block.get(section_key, {})
    metrics = section.get("metrics", {}) if isinstance(section, dict) else {}
    tps = metrics.get("tokens_per_second", {}) if isinstance(metrics, dict) else {}
    ms_per_tok = metrics.get("average_time_per_token_ms", {}) if isinstance(metrics, dict) else {}

    if tps.get("count"):
        pairs.append(
            (
                "tokens_per_second (n=%d)" % int(tps["count"]),
                f"min={tps['min']:.2f}  p50={tps['median']:.2f}  p95={tps['p95']:.2f}  max={tps['max']:.2f}",
            )
        )
    if ms_per_tok.get("count"):
        pairs.append(
            (
                "ms_per_token",
                f"p50={ms_per_tok['median']:.4f}  stddev={ms_per_tok['stddev']:.4f}",
            )
        )
    return pairs


def _family_breakdown_rows(
    cache: Dict[str, Any],
    *,
    pct_key: str = "pct_of_phase",
) -> List[Dict[str, Any]]:
    summary = cache.get("summary", {})
    family_counts = summary.get("family_counts", {})
    family_time_ns = summary.get("family_time_ns", {})
    total_ns = sum(int(v or 0) for v in family_time_ns.values()) or 1
    rows: List[Dict[str, Any]] = []
    for family in NCU_FAMILIES:
        count = int(family_counts.get(family, 0))
        ns = int(family_time_ns.get(family, 0))
        if count == 0 and ns == 0:
            continue
        rows.append(
            {
                "family": family,
                "count": count,
                "total_ms": ns_to_ms_text(ns),
                pct_key: f"{(ns / total_ns) * 100:.2f}",
            }
        )
    rows.sort(key=lambda row: -float(row[pct_key]))
    return rows


def _top_kernel_rows(
    cache: Dict[str, Any],
    limit: int = 5,
    *,
    pct_key: str = "pct_of_phase",
) -> List[Dict[str, Any]]:
    kernels = cache.get("kernels", [])
    summary = cache.get("summary", {})
    total_ns = int(summary.get("total_gpu_time_ns") or 0) or 1
    rows: List[Dict[str, Any]] = []
    for kernel in kernels[:limit]:
        total_kernel_ns = int(kernel.get("total_duration_ns") or 0)
        rows.append(
            {
                "family": kernel.get("family", "-"),
                "count": kernel.get("count", "-"),
                "total_ms": ns_to_ms_text(total_kernel_ns),
                pct_key: f"{(total_kernel_ns / total_ns) * 100:.2f}",
                "kernel_name": truncate_text(str(kernel.get("kernel_name", "")), 80),
            }
        )
    return rows


def _utilization_hint(cache: Dict[str, Any]) -> Tuple[str, bool]:
    kernels = cache.get("kernels", [])
    summary = cache.get("summary", {})
    total_ns = int(summary.get("total_gpu_time_ns") or 0)
    if total_ns <= 0 or not kernels:
        return ("-", False)

    cumulative_ns = 0
    weighted_sm_num = 0.0
    weighted_sm_den = 0.0
    has_mem = False
    weighted_mem_num = 0.0
    weighted_mem_den = 0.0
    threshold = total_ns * 0.8
    for kernel in kernels:
        kernel_ns = int(kernel.get("total_duration_ns") or 0)
        if kernel_ns <= 0:
            continue
        cumulative_ns += kernel_ns
        sm = kernel.get("avg_sm_pct")
        if isinstance(sm, (int, float)):
            weighted_sm_num += float(sm) * kernel_ns
            weighted_sm_den += kernel_ns
        mem = ncu_cache_metric_value(kernel, "avg_mem_pct", "avg_dram_pct")
        if isinstance(mem, (int, float)):
            has_mem = True
            weighted_mem_num += float(mem) * kernel_ns
            weighted_mem_den += kernel_ns
        if cumulative_ns >= threshold:
            break

    sm_pct = (weighted_sm_num / weighted_sm_den) if weighted_sm_den else None
    mem_pct = (weighted_mem_num / weighted_mem_den) if has_mem and weighted_mem_den else None

    if sm_pct is None:
        return ("no SM utilization data", has_mem)

    if sm_pct >= 60:
        label = "high SM utilization (likely compute-bound)"
    elif sm_pct >= 30:
        label = "moderate SM utilization"
    else:
        label = "low SM utilization (likely memory- or launch-latency-bound)"

    if mem_pct is not None:
        return (f"sm={sm_pct:.2f}%  mem={mem_pct:.2f}%  -> {label}", has_mem)
    return (f"sm={sm_pct:.2f}%  -> {label}", has_mem)


def _steady_state_variance_pairs(steady_state: Dict[str, Any]) -> List[Tuple[str, Any]]:
    selection = steady_state.get("iteration_selection", {})
    timings = steady_state.get("iteration_total_gpu_time_ms", {})
    pairs: List[Tuple[str, Any]] = [
        ("sampled_iterations", ", ".join(str(v) for v in selection.get("iterations", [])) or "-"),
        ("representative_iteration", selection.get("representative_iteration", "-")),
    ]
    if timings.get("count"):
        mean = float(timings.get("mean") or 0.0)
        stddev = float(timings.get("stddev") or 0.0)
        cov = (stddev / mean * 100) if mean else 0.0
        pairs.extend(
            [
                (
                    "iter_total_gpu_time_ms",
                    f"min={timings['min']:.3f}  p50={timings['median']:.3f}  max={timings['max']:.3f}",
                ),
                ("coefficient_of_variation", f"{cov:.3f}%"),
            ]
        )
    return pairs


def report_config_command(args: argparse.Namespace) -> int:
    config = load_run_config()
    runtime = config.get("selected_runtime", {})
    host_export = config.get("host_export", {})
    engine_build = config.get("engine_build", {})
    profiles = config.get("profiles", {})

    txt: List[str] = ["TensorRT Edge-LLM Profiling Run Configuration"]
    md: List[str] = ["# TensorRT Edge-LLM Profiling Run Configuration", ""]

    header_pairs = [
        ("Backend", config.get("workflow_backend")),
        ("Workflow ID", config.get("workflow_id")),
        ("Requested model", config.get("requested_model_id", REQUESTED_MODEL_ID)),
        ("Export precision", config.get("export_precision", precision_display_name())),
        ("Edge-LLM repo", config.get("edge_llm", {}).get("repo_root", default_edge_llm_repo_root())),
    ]
    for label, value in header_pairs:
        txt.append(f"{label}: {value}")
        md.append(f"- **{label}:** {value}")

    if host_export:
        section_txt, section_md = _render_kv_section(
            "Host export",
            [
                ("bundle", host_export.get("bundle_path", "not packaged yet")),
                ("onnx_dir", host_export.get("onnx_dir", "not exported yet")),
                ("hf_assets_dir", host_export.get("hf_assets_dir", "not exported yet")),
            ],
        )
        txt.extend(section_txt)
        md.extend(section_md)

    if engine_build:
        build_cfg = engine_build.get("engine_build_config", {})
        section_txt, section_md = _render_kv_section(
            "Engine build",
            [
                ("engine_dir", engine_build.get("engine_dir")),
                ("llm_build", engine_build.get("llm_build_path")),
                ("maxBatchSize", build_cfg.get("maxBatchSize")),
                ("maxInputLen", build_cfg.get("maxInputLen")),
                ("maxKVCacheCapacity", build_cfg.get("maxKVCacheCapacity")),
                ("precision", build_cfg.get("precision")),
            ],
        )
        txt.extend(section_txt)
        md.extend(section_md)

    if runtime:
        section_txt, section_md = _render_kv_section(
            "Selected runtime",
            [
                ("engine_dir", runtime.get("engine_dir")),
                ("llm_inference", runtime.get("llm_inference_path")),
                ("actual_model_id", runtime.get("actual_model_id")),
            ],
        )
        txt.extend(section_txt)
        md.extend(section_md)

    txt.append("")
    txt.append("Phase workloads:")
    md.extend(["", "## Phase workloads", ""])
    for phase in ("prefill", "decode"):
        phase_payload = config["phase_workloads"].get(phase, {})
        txt.extend(
            [
                f"  {phase}:",
                f"    input_json: {phase_payload.get('input_json', 'not generated yet')}",
                f"    prompt_kind: {phase_payload.get('resolved_prompt_kind', phase_payload.get('prompt_kind'))}",
                f"    input_token_count: {phase_payload.get('input_token_count', 'unknown')}",
                f"    max_generate_length: {phase_payload.get('max_generate_length')}",
            ]
        )
        md.extend(
            [
                f"### {phase}",
                "",
                f"- **input_json:** {phase_payload.get('input_json', 'not generated yet')}",
                f"- **prompt_kind:** {phase_payload.get('resolved_prompt_kind', phase_payload.get('prompt_kind'))}",
                f"- **input_token_count:** {phase_payload.get('input_token_count', 'unknown')}",
                f"- **max_generate_length:** {phase_payload.get('max_generate_length')}",
                "",
            ]
        )

    mem_pct_caveat_emitted = False
    for phase in ("prefill", "decode"):
        phase_profile = profiles.get(phase, {})
        if not phase_profile:
            continue

        ncu_mode = phase_profile.get("ncu_mode", "-")
        artifact_pairs: List[Tuple[str, Any]] = [
            ("nsys_rep", phase_profile.get("nsys_rep", "-")),
            ("ncu_mode", ncu_mode),
        ]
        if phase == "decode" and ncu_mode == DECODE_STEADY_STATE_MODE:
            iteration_selection = phase_profile.get("ncu_iteration_selection", {})
            sampled_iterations = iteration_selection.get("iterations", [])
            artifact_pairs.extend(
                [
                    (
                        "ncu_representative_iteration",
                        phase_profile.get("ncu_representative_iteration", "-"),
                    ),
                    (
                        "ncu_sampled_iterations",
                        ", ".join(str(v) for v in sampled_iterations) if sampled_iterations else "-",
                    ),
                    (
                        "ncu_steady_state_summary_json",
                        phase_profile.get("ncu_steady_state_summary_json", "-"),
                    ),
                ]
            )
            iteration_reports = phase_profile.get("ncu_iteration_reports", {})
            if isinstance(iteration_reports, dict):
                for iteration_key in sorted(iteration_reports, key=lambda v: int(v)):
                    artifact_pairs.append(
                        (
                            f"ncu_iteration_report[{iteration_key}]",
                            iteration_reports.get(iteration_key, "-"),
                        )
                    )
        else:
            artifact_pairs.append(("ncu_rep", phase_profile.get("ncu_rep", "-")))
            artifact_pairs.append(("ncu_metadata_json", phase_profile.get("ncu_metadata_json", "-")))

        section_txt, section_md = _render_kv_section(
            f"{phase.title()} artifacts", artifact_pairs
        )
        txt.extend(section_txt)
        md.extend(section_md)

        phase_summary_path = _phase_report_path(config, phase, "_phase_summary.json")
        phase_summary = read_json(phase_summary_path) if phase_summary_path.exists() else None

        benchmark_summary_json_path = phase_profile.get("benchmark_summary_json")
        benchmark_summary: Optional[Dict[str, Any]] = None
        if benchmark_summary_json_path:
            bench_path = Path(str(benchmark_summary_json_path))
            if bench_path.exists():
                benchmark_summary = read_json(bench_path)

        perf_pairs = _phase_perf_pairs(phase, phase_summary, benchmark_summary)
        section_txt, section_md = _render_kv_section(
            f"{phase.title()} performance", perf_pairs
        )
        txt.extend(section_txt)
        md.extend(section_md)

        ncu_report_path = _resolved_ncu_report_for_phase(phase_profile, phase)
        cache: Optional[Dict[str, Any]] = None
        if ncu_report_path is not None and ncu_report_path.exists():
            cache = load_ncu_slice_cache(ncu_report_path)

        if cache is not None:
            family_title = f"{phase.title()} kernel-family breakdown"
            family_pct_key = "pct_of_phase"
            top_title = f"{phase.title()} top-5 hot kernels"
            top_pct_key = "pct_of_phase"
            representative_iteration = None
            if phase == "decode" and ncu_mode == DECODE_STEADY_STATE_MODE:
                representative_iteration = phase_profile.get("ncu_representative_iteration")
                if representative_iteration is not None:
                    family_title = (
                        "Decode representative steady-state kernel-family breakdown "
                        f"(iteration {representative_iteration})"
                    )
                    top_title = (
                        "Decode representative steady-state top-5 hot kernels "
                        f"(iteration {representative_iteration})"
                    )
                    family_pct_key = "pct_of_iteration"
                    top_pct_key = "pct_of_iteration"

            family_rows = _family_breakdown_rows(cache, pct_key=family_pct_key)
            section_txt, section_md = _render_table_section(
                family_title,
                (
                    ("family", "family"),
                    ("count", "count"),
                    ("total_ms", "total_ms"),
                    (family_pct_key, family_pct_key),
                ),
                family_rows,
            )
            txt.extend(section_txt)
            md.extend(section_md)

            top_rows = _top_kernel_rows(cache, limit=5, pct_key=top_pct_key)
            section_txt, section_md = _render_table_section(
                top_title,
                (
                    ("family", "family"),
                    ("count", "count"),
                    ("total_ms", "total_ms"),
                    (top_pct_key, top_pct_key),
                    ("kernel_name", "kernel_name"),
                ),
                top_rows,
            )
            txt.extend(section_txt)
            md.extend(section_md)

            hint_text, has_mem = _utilization_hint(cache)
            txt.extend(["", f"{phase.title()} utilization hint:", f"  {hint_text}"])
            md.extend(["", f"### {phase.title()} utilization hint", "", hint_text])
            if not has_mem and not mem_pct_caveat_emitted:
                caveat = "note: mem_pct unavailable in this capture; classification is SM-only."
                txt.append(f"  {caveat}")
                md.extend(["", f"_{caveat}_"])
                mem_pct_caveat_emitted = True

        if phase == "decode" and ncu_mode == DECODE_STEADY_STATE_MODE:
            steady_path = phase_profile.get("ncu_steady_state_summary_json")
            if steady_path and Path(str(steady_path)).exists():
                steady_state = read_json(Path(str(steady_path)))
                section_txt, section_md = _render_kv_section(
                    "Decode steady-state variance",
                    _steady_state_variance_pairs(steady_state),
                )
                txt.extend(section_txt)
                md.extend(section_md)

    report_text = "\n".join(txt) + "\n"
    report_md = "\n".join(md) + "\n"
    print(report_text, end="")

    txt_output_path: Optional[Path] = Path(args.output).resolve() if args.output else None
    md_output_path: Optional[Path]
    if args.markdown:
        md_output_path = Path(args.markdown).resolve()
    elif txt_output_path is not None:
        md_output_path = txt_output_path.with_suffix(".md")
    else:
        md_output_path = None

    if txt_output_path is not None:
        txt_output_path.write_text(report_text)
        config.setdefault("reports", {})
        config["reports"]["human_summary"] = str(txt_output_path)
    if md_output_path is not None:
        md_output_path.write_text(report_md)
        config.setdefault("reports", {})
        config["reports"]["human_summary_markdown"] = str(md_output_path)
    if txt_output_path is not None or md_output_path is not None:
        save_run_config(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    set_precision = subparsers.add_parser(
        "set-precision",
        help="Persist the active workflow precision and switch all generated outputs to its root-level artifact tree.",
    )
    set_precision.add_argument("--precision", choices=list(SUPPORTED_PRECISIONS), required=True)

    subparsers.add_parser(
        "host-preflight",
        help="Validate export prerequisites and gated model access on the current Linux machine.",
    )

    host_export = subparsers.add_parser(
        "host-export",
        help="Export Llama 3.1 8B Instruct to ONNX using the active workflow precision.",
    )
    host_export.add_argument(
        "--force",
        action="store_true",
        help="Clear the generated ONNX and tokenizer assets before exporting again.",
    )

    subparsers.add_parser(
        "host-package-export",
        help="Package the exported ONNX bundle and tokenizer assets into a tarball.",
    )

    target_preflight = subparsers.add_parser(
        "target-preflight",
        help="Validate the DGX Spark / Thor target environment and build the local Edge-LLM C++ runtime.",
    )
    target_preflight.add_argument("--repo-root", default=None)
    target_preflight.add_argument("--force-reconfigure", action="store_true")
    target_preflight.add_argument("--force-rebuild", action="store_true")
    target_preflight.add_argument("--jobs", type=int, default=None)

    target_fetch = subparsers.add_parser(
        "target-fetch-export",
        help="Fetch an exported ONNX bundle from an explicit local path or user@host:/abs/path source.",
    )
    target_fetch.add_argument("--source", default=None)
    target_fetch.add_argument("--force", action="store_true")

    build_engine = subparsers.add_parser(
        "build-engine",
        help="Build a TensorRT Edge-LLM engine on the Thor target from the imported ONNX bundle.",
    )
    build_engine.add_argument("--repo-root", default=None)
    build_engine.add_argument("--force", action="store_true")

    emit_inference_launch = subparsers.add_parser(
        "emit-inference-launch",
        help="Resolve the exact llm_inference command, cwd, and environment for a phase workload.",
    )
    emit_inference_launch.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    emit_inference_launch.add_argument("--input-file", default=None)
    emit_inference_launch.add_argument("--output-file", default=None)
    emit_inference_launch.add_argument("--output", default=None)
    emit_inference_launch.add_argument("--max-generate-length", type=int, default=None)
    emit_inference_launch.add_argument("--prompt", default=None)
    emit_inference_launch.add_argument("--warmup-runs", type=int, default=0)
    emit_inference_launch.add_argument("--runtime-profile-output", default=None)

    run_inference = subparsers.add_parser(
        "run-inference",
        help="Run llm_inference using the selected Edge-LLM engine and a generated phase workload.",
    )
    run_inference.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    run_inference.add_argument("--input-file", default=None)
    run_inference.add_argument("--output-file", default=None)
    run_inference.add_argument("--metadata-output", default=None)
    run_inference.add_argument("--max-generate-length", type=int, default=None)
    run_inference.add_argument("--prompt", default=None)
    run_inference.add_argument("--warmup-runs", type=int, default=0)
    run_inference.add_argument("--runtime-profile-output", default=None)

    refresh_runtime_metadata = subparsers.add_parser(
        "refresh-runtime-metadata",
        help="Rebuild a metadata JSON from existing output/runtime-profile artifacts without rerunning inference.",
    )
    refresh_runtime_metadata.add_argument("--metadata", required=True)
    refresh_runtime_metadata.add_argument("--phase", choices=["prefill", "decode"], default=None)
    refresh_runtime_metadata.add_argument("--runtime-profile", default=None)
    refresh_runtime_metadata.add_argument("--output-file", default=None)
    refresh_runtime_metadata.add_argument("--requested-max-generate-length", type=int, default=None)

    benchmark_phase = subparsers.add_parser(
        "benchmark-phase",
        help="Run repeated llm_inference measurements with native phase metrics.",
    )
    benchmark_phase.add_argument("--phase", choices=["prefill", "decode", "both"], default="decode")
    benchmark_phase.add_argument("--repeats", type=int, default=BENCHMARK_REPEATS_DEFAULT)
    benchmark_phase.add_argument("--warmup-runs", type=int, default=BENCHMARK_WARMUP_RUNS_DEFAULT)
    benchmark_phase.add_argument("--max-generate-length", type=int, default=None)
    benchmark_phase.add_argument("--prompt", default=None)

    summarize_nsys = subparsers.add_parser(
        "summarize-nsys",
        help="Export a .nsys-rep file to SQLite and attach workload-defined phase metadata.",
    )
    summarize_nsys.add_argument("--phase", choices=["prefill", "decode"], required=True)
    summarize_nsys.add_argument("--report", required=True)

    register_ncu = subparsers.add_parser(
        "register-ncu",
        help="Record an .ncu-rep path and summary in the active precision run config.",
    )
    register_ncu.add_argument("--phase", choices=["prefill", "decode"], required=True)
    register_ncu.add_argument("--report", required=True)
    register_ncu.add_argument("--metadata", default=None)
    register_ncu.add_argument("--collection-backend", required=True)
    register_ncu.add_argument("--replay-mode", required=True)
    register_ncu.add_argument("--collection-profile", required=True)
    register_ncu.add_argument("--requested-max-new-tokens", type=int, default=None)
    register_ncu.add_argument("--phase-filter", default=None)
    register_ncu.add_argument("--runtime-profile", default=None)

    register_decode_steady_state_ncu = subparsers.add_parser(
        "register-decode-steady-state-ncu",
        help="Record steady-state decode iteration .ncu-rep artifacts and a cross-iteration summary.",
    )
    register_decode_steady_state_ncu.add_argument("--selection-metadata", required=True)
    register_decode_steady_state_ncu.add_argument(
        "--iteration-report",
        action="append",
        default=[],
        help="ITERATION=PATH entry for a decode steady-state .ncu-rep file.",
    )
    register_decode_steady_state_ncu.add_argument(
        "--iteration-metadata",
        action="append",
        default=[],
        help="ITERATION=PATH entry for a decode steady-state run metadata JSON file.",
    )
    register_decode_steady_state_ncu.add_argument(
        "--iteration-runtime-profile",
        action="append",
        default=[],
        help="ITERATION=PATH entry for a decode steady-state runtime profile JSON file.",
    )
    register_decode_steady_state_ncu.add_argument("--summary-output", required=True)
    register_decode_steady_state_ncu.add_argument("--collection-backend", required=True)
    register_decode_steady_state_ncu.add_argument("--replay-mode", required=True)
    register_decode_steady_state_ncu.add_argument("--collection-profile", required=True)

    inspect_ncu = subparsers.add_parser(
        "inspect-ncu",
        help="Query an .ncu-rep report through a cache-backed CLI instead of the GUI.",
    )
    inspect_ncu.add_argument("--report", default=None)
    inspect_ncu.add_argument("--phase", choices=["prefill", "decode"], default=None)
    inspect_ncu.add_argument("--iteration", type=int, default=None)
    inspect_ncu.add_argument(
        "--variant",
        choices=["basic", "deep", "cachevalid"],
        default="basic",
        help="Which NCU capture variant to inspect (defaults to the Phase 1 basic-set capture).",
    )
    inspect_ncu.add_argument(
        "--view",
        choices=["summary", "kernels", "launches", "compare"],
        default="summary",
    )
    inspect_ncu.add_argument("--family", choices=["all", *NCU_FAMILIES], default="all")
    inspect_ncu.add_argument("--name-contains", default=None)
    inspect_ncu.add_argument(
        "--sort",
        choices=["total_ms", "avg_ms", "count", "sm_pct", "mem_pct", "dram_pct", "warps_pct", "id"],
        default="total_ms",
    )
    inspect_ncu.add_argument("--limit", type=int, default=10)
    inspect_ncu.add_argument("--refresh-cache", action="store_true")
    inspect_ncu.add_argument("--format", choices=["table", "json"], default="table")
    inspect_ncu.add_argument(
        "--compare-iteration",
        type=int,
        default=None,
        help="Decode iteration to compare against prefill (defaults to representative).",
    )

    build_slice_cache = subparsers.add_parser(
        "build-ncu-slice-cache",
        help="Build (or refresh) the .ncu-slice.json cache for a given .ncu-rep report and variant.",
    )
    build_slice_cache.add_argument("--report", required=True)
    build_slice_cache.add_argument(
        "--variant",
        choices=["basic", "deep", "cachevalid"],
        default="basic",
    )
    build_slice_cache.add_argument(
        "--capabilities",
        default=None,
        help="Optional path to an ncu_capabilities.json snapshot to drive metric/alias resolution.",
    )
    build_slice_cache.add_argument("--refresh", action="store_true")

    build_deep_response = subparsers.add_parser(
        "build-deep-response-file",
        help="Emit an NCU response file (--kernel-name regex + --section flags) for a deep capture.",
    )
    build_deep_response.add_argument(
        "--variant",
        choices=["deep", "cachevalid"],
        required=True,
    )
    build_deep_response.add_argument("--kernel-config", required=True)
    build_deep_response.add_argument("--capabilities", default=None)
    build_deep_response.add_argument("--output", required=True)
    build_deep_response.add_argument(
        "--source-only",
        action="store_true",
        help="Emit a response file scoped to the deep_source_kernels subset (SourceCounters pass).",
    )
    build_deep_response.add_argument(
        "--canonical-kernel",
        action="append",
        default=None,
        help="Optional canonical kernel name to target; may be repeated to build a focused response file.",
    )
    build_deep_response.add_argument(
        "--extra-metrics",
        default=None,
        help="Optional comma-separated list of additional metric ids to append to the response file.",
    )

    nvtx_smoke = subparsers.add_parser(
        "nvtx-smoke-test",
        help="Run a one-kernel NCU NVTX reachability smoke test before launching a deep capture.",
    )
    nvtx_smoke.add_argument("--nvtx-include", required=True)
    nvtx_smoke.add_argument("--kernel-name-regex", required=True)
    nvtx_smoke.add_argument("--smoke-report", required=True)
    nvtx_smoke.add_argument("--cwd", default=None)
    nvtx_smoke.add_argument(
        "--env-passthrough",
        action="store_true",
        help="Pass the current process environment through to the inference subprocess.",
    )
    nvtx_smoke.add_argument(
        "inference_command",
        nargs=argparse.REMAINDER,
        help="The inference launcher and its arguments (prefix with '--').",
    )

    register_deep_ncu = subparsers.add_parser(
        "register-deep-ncu",
        help="Register a deep or cache-validation NCU capture into the active precision run config.",
    )
    register_deep_ncu.add_argument("--phase", choices=["prefill", "decode"], required=True)
    register_deep_ncu.add_argument(
        "--variant",
        choices=["deep", "cachevalid"],
        required=True,
    )
    register_deep_ncu.add_argument("--report", required=True)
    register_deep_ncu.add_argument("--iteration", type=int, default=None)
    register_deep_ncu.add_argument("--sections-resolved", default=None)
    register_deep_ncu.add_argument("--sections-unavailable", default=None)
    register_deep_ncu.add_argument("--kernel-filter-regex", default=None)
    register_deep_ncu.add_argument("--replay-mode", default=None)
    register_deep_ncu.add_argument("--cache-control", default=None)
    register_deep_ncu.add_argument("--graph-profiling", default=None)
    register_deep_ncu.add_argument("--predicted-match-count", default=None)
    register_deep_ncu.add_argument("--actual-match-count", default=None)
    register_deep_ncu.add_argument(
        "--kernel-config",
        default=None,
        help="Optional path to the deep-kernel selection config used to build the response file.",
    )
    register_deep_ncu.add_argument(
        "--platform-json",
        default=None,
        help="Path to ncu_capabilities.json (or equivalent) for platform metadata.",
    )
    register_deep_ncu.add_argument("--response-file", default=None)
    register_deep_ncu.add_argument(
        "--replay-mode-used",
        default=None,
        help="The replay mode that NCU actually ran with (may differ if strict fell back).",
    )
    register_deep_ncu.add_argument(
        "--strict-failed-reason",
        default=None,
        help="Reason recorded when --replay-mode strict failed and balanced fallback was used.",
    )
    register_deep_ncu.add_argument(
        "--coverage-supplemental-report",
        action="append",
        default=None,
        help="Optional supplemental .ncu-rep whose captured kernels should be unioned into final coverage.",
    )

    ncu_preflight = subparsers.add_parser(
        "ncu-preflight",
        help="Snapshot local Nsight Compute capabilities and platform metadata for deep profiling.",
    )
    ncu_preflight.add_argument("--out", default=None)
    ncu_preflight.add_argument("--force", action="store_true")

    compare_precisions = subparsers.add_parser(
        "compare-precisions",
        help="Compare the existing Phase 1 basic-set NCU slice caches across precisions.",
    )
    compare_precisions.add_argument("--phase", choices=["prefill", "decode"], required=True)
    compare_precisions.add_argument("--decode-iter", type=int, default=None)
    compare_precisions.add_argument("--out", default=None)
    compare_precisions.add_argument(
        "--weights",
        default=None,
        help="Optional JSON object overriding selection-score weights.",
    )

    select_deep_kernels = subparsers.add_parser(
        "select-deep-kernels",
        help="Generate an editable per-precision deep-kernel selection config from Phase 1 artifacts.",
    )
    select_deep_kernels.add_argument("--phase", choices=["prefill", "decode"], required=True)
    select_deep_kernels.add_argument("--iteration", type=int, default=None)
    select_deep_kernels.add_argument("--top-n-per-family", type=int, default=2)
    select_deep_kernels.add_argument("--top-n-shift", type=int, default=5)
    select_deep_kernels.add_argument("--cache-validation-max-kernels", type=int, default=4)
    select_deep_kernels.add_argument("--source-counter-n", type=int, default=2)
    select_deep_kernels.add_argument("--max-kernels-per-run", type=int, default=64)
    select_deep_kernels.add_argument("--config-out", default=None)
    select_deep_kernels.add_argument("--force", action="store_true")

    report_config = subparsers.add_parser(
        "report-config",
        help="Print and optionally save a human-readable run summary.",
    )
    report_config.add_argument("--output", default=None)
    report_config.add_argument("--markdown", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_dirs(shared_only=True)
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "set-precision":
            return set_precision_command(args)
        if args.command == "host-preflight":
            return host_preflight_command(args)
        if args.command == "host-export":
            return host_export_command(args)
        if args.command == "host-package-export":
            return host_package_export_command(args)
        if args.command == "target-preflight":
            return target_preflight_command(args)
        if args.command == "target-fetch-export":
            return target_fetch_export_command(args)
        if args.command == "build-engine":
            return build_engine_command(args)
        if args.command == "emit-inference-launch":
            return emit_inference_launch_command(args)
        if args.command == "run-inference":
            return run_inference_command(args)
        if args.command == "refresh-runtime-metadata":
            return refresh_runtime_metadata_command(args)
        if args.command == "benchmark-phase":
            return benchmark_phase_command(args)
        if args.command == "summarize-nsys":
            return summarize_nsys_command(args)
        if args.command == "register-ncu":
            return register_ncu_command(args)
        if args.command == "register-decode-steady-state-ncu":
            return register_decode_steady_state_ncu_command(args)
        if args.command == "inspect-ncu":
            return inspect_ncu_command(args)
        if args.command == "build-ncu-slice-cache":
            return build_ncu_slice_cache_command(args)
        if args.command == "build-deep-response-file":
            return build_deep_response_file_command(args)
        if args.command == "nvtx-smoke-test":
            return nvtx_smoke_test_command(args)
        if args.command == "register-deep-ncu":
            return register_deep_ncu_command(args)
        if args.command == "ncu-preflight":
            return ncu_preflight_command(args)
        if args.command == "compare-precisions":
            return compare_precisions_command(args)
        if args.command == "select-deep-kernels":
            return select_deep_kernels_command(args)
        if args.command == "report-config":
            return report_config_command(args)
    except WorkflowError as exc:
        log(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        log(f"UNEXPECTED ERROR: {exc}")
        traceback.print_exc()
        return 1

    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
