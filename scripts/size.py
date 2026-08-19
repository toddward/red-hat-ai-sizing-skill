#!/usr/bin/env python3
"""Deterministic GPU sizing calculator for inference, tuning, embeddings, and cost.

Python 3.9+ and standard library only.  The implementation follows
research/02-sizing-math.md; references/sizing-formulas.md is the operator-facing
formula and caveat reference.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REFERENCES = os.path.join(ROOT, "references")
GPU_CATALOG_FILE = os.path.join(REFERENCES, "gpu-catalog.json")
MODEL_CATALOG_FILE = os.path.join(REFERENCES, "model-catalog.json")
COST_DEFAULTS_FILE = os.path.join(REFERENCES, "cost-defaults.json")
HF_LOOKUP = os.path.join(HERE, "hf_lookup.py")

GB = 1_000_000_000
GIB = 1 << 30

# Defaults from research/02-sizing-math.md section 3.3 unless noted.
DEFAULT_GPU_MEM_UTIL = 0.90
DEFAULT_DECODE_MBU = 0.50  # Round-1 review default; UNVERIFIED sensitivity 0.35-0.65.
DEFAULT_DECODE_MFU = 0.40  # UNVERIFIED planning default for the decode roofline.
DEFAULT_MIN_STEP_MS = 5.0  # A: UNVERIFIED scheduler/kernel-launch floor.
DEFAULT_PREFILL_MFU = 0.40  # UNVERIFIED planning default; sensitivity 0.25-0.60.
DEFAULT_TRAIN_MFU = 0.30  # Section 5.5 worked-example planning factor.
DEFAULT_CAPACITY_UTIL = 0.70  # Queueing target rho, section 3.3.
DEFAULT_HEADROOM = 0.20  # Required by implementation brief; explicit vs gpu-calc 1.20.
DEFAULT_REPLICAS_MIN = 2  # Implementation brief production-HA default.
DEFAULT_FRAMEWORK_OVERHEAD_GB = 0.0  # Section 2.1: profile it; 0 avoids double-counting u.
DEFAULT_MOE_ROUTING_OVERHEAD = 0.0  # No portable value in report; override after measurement.
DEFAULT_LORA_RANK = 16  # Section 5.4 worked examples.
DEFAULT_BURST_RESERVE = 1.30  # references/use-case-profiles.md concurrency equations.

# Section 3.1/3.3 says TP efficiency must be measured.  These are explicitly
# UNVERIFIED sensitivity defaults, ending at the report's 0.85 planning value.
DEFAULT_TP_EFFICIENCY = {1: 1.00, 2: 0.95, 4: 0.90, 8: 0.85}
PCIE_TP_EFFICIENCY = {1: 1.00, 2: 0.80, 4: 0.65, 8: 0.50}

# Round-3 observed safetensors fallbacks include scales and retained BF16
# layers (references/node-and-network.md §2).  Exact checkpoint bytes win.
WEIGHT_BYTES = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.05,
    "int8": 1.05,
    "int4": 0.56,
    "nvfp4": 0.58,
    "mxfp4": 0.56,
}
KV_BYTES = {"fp16": 2.0, "fp8": 1.0}

# Built-in fallback values are dense peaks.  Sources are included per row and
# repeated in references/sizing-formulas.md.  Vendor sparse figures were halved.
FALLBACK_GPUS: Dict[str, Dict[str, Any]] = {
    "H100-80GB": {
        "memory_gb": 80.0,
        "mem_bw_tbps": 3.35,
        "fp16_dense_tflops": 989.5,
        "fp8_dense_tflops": 1979.0,
        "fp4_dense_tflops": 0.0,
        "nvlink_gbps": 900.0,
        "form_factor": "SXM",
        "gpus_per_node_default": 8,
        "source": "https://www.nvidia.com/en-us/data-center/h100/",
    },
    "H200-141GB": {
        "memory_gb": 141.0,
        "mem_bw_tbps": 4.8,
        "fp16_dense_tflops": 989.5,
        "fp8_dense_tflops": 1979.0,
        "fp4_dense_tflops": 0.0,
        "nvlink_gbps": 900.0,
        "form_factor": "SXM",
        "gpus_per_node_default": 8,
        "source": "https://www.nvidia.com/en-us/data-center/h200/",
    },
    "L40S-48GB": {
        "memory_gb": 48.0,
        "mem_bw_tbps": 0.864,
        "fp16_dense_tflops": 362.05,
        "fp8_dense_tflops": 733.0,
        "fp4_dense_tflops": 0.0,
        "nvlink_gbps": 0.0,
        "form_factor": "PCIe",
        "gpus_per_node_default": 4,
        "source": "https://www.nvidia.com/en-us/data-center/l40s/",
    },
    "A100-80GB": {
        "memory_gb": 80.0,
        "mem_bw_tbps": 2.039,
        "fp16_dense_tflops": 312.0,
        "fp8_dense_tflops": 0.0,
        "fp4_dense_tflops": 0.0,
        "nvlink_gbps": 600.0,
        "form_factor": "SXM",
        "gpus_per_node_default": 8,
        "source": "https://www.nvidia.com/en-us/data-center/a100/",
    },
    "B200-180GB": {
        "memory_gb": 180.0,
        "mem_bw_tbps": 8.0,
        "fp16_dense_tflops": 2250.0,
        "fp8_dense_tflops": 4500.0,
        "fp4_dense_tflops": 9000.0,
        "nvlink_gbps": 1800.0,
        "form_factor": "SXM",
        "gpus_per_node_default": 8,
        "source": "https://www.nvidia.com/en-us/data-center/b200/",
    },
    "MI300X-192GB": {
        "memory_gb": 192.0,
        "mem_bw_tbps": 5.3,
        "fp16_dense_tflops": 1307.4,
        "fp8_dense_tflops": 2614.9,
        "fp4_dense_tflops": 0.0,
        "nvlink_gbps": 896.0,
        "form_factor": "OAM",
        "gpus_per_node_default": 8,
        "source": "https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html",
    },
}


# A: values copied from references/use-case-profiles.md.  Numeric aliases are
# deliberately explicit so an agent can discover valid names in --help.
USE_CASES: Dict[str, Dict[str, Any]] = {
    "internal-chatbot": dict(input_tokens=1000, output_tokens=250, context=16000,
                              prefix_hit=0.35, ttft_slo_s=2.0, tok_s_per_user=20.0,
                              active_fraction=0.10, requests_per_hour=4.0,
                              residence_s=12.0, calls_per_task=1.0, fanout=1.0),
    "rag": dict(input_tokens=6000, output_tokens=300, context=32000,
                prefix_hit=0.25, ttft_slo_s=3.0, tok_s_per_user=20.0,
                active_fraction=0.10, requests_per_hour=3.0,
                residence_s=18.0, calls_per_task=1.0, fanout=1.0),
    "customer-support": dict(input_tokens=1000, output_tokens=300, context=8000,
                             prefix_hit=0.55, ttft_slo_s=2.0, tok_s_per_user=20.0,
                             active_fraction=0.15, requests_per_hour=8.0,
                             residence_s=14.75, calls_per_task=1.0, fanout=1.0),
    "ide-fim": dict(input_tokens=1500, output_tokens=64, context=8000,
                    prefix_hit=0.50, ttft_slo_s=0.30, tok_s_per_user=50.0,
                    # A: UNVERIFIED — inline completion fires on typing pauses; 120/h (2/min, after
                    # debounce/cancellation) is a planning midpoint; observed products span ~30–300/h.
                    active_fraction=0.25, requests_per_hour=120.0,
                    residence_s=1.56, calls_per_task=1.0, fanout=1.0),
    "developer-chat": dict(input_tokens=6000, output_tokens=500, context=32000,
                           prefix_hit=0.40, ttft_slo_s=2.0, tok_s_per_user=25.0,
                           active_fraction=0.15, requests_per_hour=4.0,
                           residence_s=21.96, calls_per_task=1.0, fanout=1.0),
    "agentic-coding": dict(input_tokens=32000, output_tokens=1000, context=128000,
                           prefix_hit=0.775, ttft_slo_s=5.0, tok_s_per_user=15.0,
                           active_fraction=0.15, requests_per_hour=0.5,
                           residence_s=55.0, calls_per_task=30.0, fanout=2.0),
    "agentic-workflow": dict(input_tokens=16000, output_tokens=1000, context=128000,
                             prefix_hit=0.55, ttft_slo_s=5.0, tok_s_per_user=15.0,
                             active_fraction=0.10, requests_per_hour=1.0,
                             residence_s=30.0, calls_per_task=12.0, fanout=3.0),
    "summarization": dict(input_tokens=8000, output_tokens=500, context=64000,
                          prefix_hit=0.50, ttft_slo_s=15.0, tok_s_per_user=1000.0 / 150.0,
                          active_fraction=None, requests_per_hour=None,
                          residence_s=45.0, calls_per_task=1.0, fanout=1.0),
    "classification": dict(input_tokens=512, output_tokens=16, context=2000,
                           prefix_hit=0.90, ttft_slo_s=0.25, tok_s_per_user=None,
                           active_fraction=None, requests_per_hour=None,
                           residence_s=2.0, calls_per_task=1.0, fanout=1.0),
    "embeddings": dict(input_tokens=512, output_tokens=0, context=512,
                       prefix_hit=0.0, ttft_slo_s=0.10, tok_s_per_user=None,
                       active_fraction=0.10, requests_per_hour=10.0,
                       residence_s=0.10, calls_per_task=1.0, fanout=1.0),
    "image": dict(input_tokens=2000, output_tokens=200, context=16000,
                  prefix_hit=0.25, ttft_slo_s=5.0, tok_s_per_user=15.0,
                  active_fraction=0.05, requests_per_hour=2.0,
                  residence_s=10.0, calls_per_task=1.0, fanout=1.0),
    "speech": dict(input_tokens=100, output_tokens=100, context=200,
                   prefix_hit=0.0, ttft_slo_s=1.0, tok_s_per_user=None,
                   active_fraction=0.05, requests_per_hour=120.0,
                   residence_s=3.0, calls_per_task=1.0, fanout=1.0),
}

USE_CASE_ALIASES = {
    "chat": "internal-chatbot", "internal-chat": "internal-chatbot", "qa": "internal-chatbot",
    "rag-assistant": "rag", "rag-knowledge-assistant": "rag",
    "support": "customer-support", "customer-support-bot": "customer-support",
    "code-completion": "ide-fim", "inline-completion": "ide-fim", "fim": "ide-fim",
    "coding-chat": "developer-chat", "developer": "developer-chat",
    "agent": "agentic-workflow", "agentic": "agentic-workflow",
    "batch": "summarization", "summarisation": "summarization",
    "embedding-search": "embeddings", "embedding": "embeddings",
    "vision": "image", "short-speech": "speech",
}


class CalculatorError(Exception):
    """A user-actionable deterministic input error."""


@dataclass
class ModelSpec:
    name: str
    params_total_b: float
    params_active_b: float
    layers: int = 0
    attention_heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    full_layers: int = 0
    sliding_layers: int = 0
    sliding_window: int = 0
    mamba_layers: int = 0
    mla_rank: int = 0
    mla_rope: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    max_context: int = 0
    is_moe: bool = False
    num_experts: int = 0
    experts_per_token: int = 0
    native_precision: str = "bf16"
    kv_note: str = ""
    source: str = "manual"


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _integer(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise CalculatorError("file not found: %s" % path)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalculatorError("cannot read JSON %s: %s" % (path, exc))
    if not isinstance(data, dict):
        raise CalculatorError("JSON root must be an object: %s" % path)
    return data


def _native_precision(row: Dict[str, Any], arch: Dict[str, Any]) -> str:
    quant = arch.get("quantization") or row.get("quantization") or {}
    method = str(quant.get("method") or "").lower()
    bits = _number(quant.get("bits"), 0)
    if "mxfp4" in method:
        return "mxfp4"
    if "nvfp4" in method:
        return "nvfp4"
    if "fp8" in method:
        return "fp8"
    if "int8" in method or bits == 8:
        return "int8"
    if any(x in method for x in ("awq", "gptq", "int4", "4bit")) or (bits and bits <= 4):
        return "int4"
    dtype = str(arch.get("torch_dtype") or row.get("torch_dtype") or "").lower()
    if "bfloat16" in dtype or "bf16" in dtype:
        return "bf16"
    if "float16" in dtype or "fp16" in dtype:
        return "fp16"
    return "bf16"


def model_from_profile(row: Dict[str, Any], source: str = "profile") -> ModelSpec:
    """Convert hf_lookup inspect output or a catalog row to ModelSpec."""
    if "model" in row and isinstance(row.get("model"), dict):
        row = row["model"]
    arch = row.get("architecture") if isinstance(row.get("architecture"), dict) else row
    total = _number(row.get("params_total_B", row.get("params_B")), 0)
    documented = row.get("params_active_B_documented")
    active = _number(documented if documented is not None else row.get("params_active_B"), total)
    layers = _integer(arch.get("num_hidden_layers"), 0)
    full = _integer(arch.get("layers_full_attention"), layers)
    sliding = _integer(arch.get("layers_sliding_attention"), 0)
    mamba = _integer(arch.get("layers_mamba_or_linear"), 0)
    if full + sliding + mamba == 0 and layers:
        full = layers
    mla = arch.get("mla") or {}
    return ModelSpec(
        name=str(row.get("id") or row.get("name") or arch.get("model_type") or "profile-model"),
        params_total_b=total,
        params_active_b=active or total,
        layers=layers,
        attention_heads=_integer(arch.get("num_attention_heads"), 0),
        kv_heads=_integer(arch.get("num_key_value_heads"), 0),
        head_dim=_integer(arch.get("head_dim"), 0),
        full_layers=full,
        sliding_layers=sliding,
        sliding_window=_integer(arch.get("sliding_window"), 0),
        mamba_layers=mamba,
        mla_rank=_integer(mla.get("kv_lora_rank"), 0),
        mla_rope=_integer(mla.get("qk_rope_head_dim"), 0),
        hidden_size=_integer(arch.get("hidden_size"), 0),
        intermediate_size=_integer(arch.get("intermediate_size"), 0),
        max_context=_integer(arch.get("max_position_embeddings"), 0),
        is_moe=bool(arch.get("is_moe")),
        num_experts=_integer(arch.get("num_experts"), 0),
        experts_per_token=_integer(arch.get("experts_per_token"), 0),
        native_precision=_native_precision(row, arch),
        kv_note=str(arch.get("kv_note") or ""),
        source=source,
    )


def load_model_catalog() -> Dict[str, Dict[str, Any]]:
    try:
        data = _read_json(MODEL_CATALOG_FILE)
    except CalculatorError:
        return {}
    models = data.get("models", data)
    return models if isinstance(models, dict) else {}


def inspect_hf_model(model_id: str) -> Dict[str, Any]:
    command = [sys.executable, HF_LOOKUP, "inspect", model_id, "--format", "json"]
    try:
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, check=False)
    except OSError as exc:
        raise CalculatorError("cannot run hf_lookup.py: %s" % exc)
    if proc.returncode:
        detail = proc.stderr.strip() or "exit %d" % proc.returncode
        raise CalculatorError("Hugging Face lookup failed for %s: %s" % (model_id, detail))
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CalculatorError("hf_lookup.py returned invalid JSON: %s" % exc)
    if not isinstance(result, dict):
        raise CalculatorError("hf_lookup.py returned a non-object profile")
    return result


def resolve_model(args: argparse.Namespace, allow_architectureless: bool = False) -> ModelSpec:
    if getattr(args, "profile", None):
        spec = model_from_profile(_read_json(args.profile), "profile:%s" % args.profile)
    elif getattr(args, "model", None):
        catalog = load_model_catalog()
        if args.model in catalog:
            spec = model_from_profile(catalog[args.model], "references/model-catalog.json")
        else:
            spec = model_from_profile(inspect_hf_model(args.model), "scripts/hf_lookup.py")
    elif getattr(args, "params_b", None) is not None:
        layers = _integer(getattr(args, "layers", 0), 0)
        sliding = _integer(getattr(args, "sliding_layers", 0), 0)
        mamba = _integer(getattr(args, "mamba_layers", 0), 0)
        full_arg = getattr(args, "full_layers", None)
        full = _integer(full_arg, max(layers - sliding - mamba, 0))
        active = _number(getattr(args, "active_params_b", None), args.params_b)
        kv_heads = _integer(getattr(args, "kv_heads", 0), 0)
        head_dim = _integer(getattr(args, "head_dim", 0), 0)
        attn_heads = _integer(getattr(args, "attention_heads", 0), kv_heads)
        hidden = _integer(getattr(args, "hidden_size", 0), attn_heads * head_dim)
        spec = ModelSpec(
            name=getattr(args, "model_name", None) or "manual-%.3gB" % args.params_b,
            params_total_b=float(args.params_b), params_active_b=active,
            layers=layers, attention_heads=attn_heads, kv_heads=kv_heads,
            head_dim=head_dim, full_layers=full, sliding_layers=sliding,
            sliding_window=_integer(getattr(args, "sliding_window", 0), 0),
            mamba_layers=mamba, mla_rank=_integer(getattr(args, "mla_rank", 0), 0),
            mla_rope=_integer(getattr(args, "mla_rope", 0), 0),
            hidden_size=hidden,
            intermediate_size=_integer(getattr(args, "intermediate_size", 0), 0),
            max_context=_integer(getattr(args, "max_position_embeddings", 0), 0),
            is_moe=active < float(args.params_b), source="manual",
        )
    else:
        raise CalculatorError("choose one model source: --model, --profile, or --params-b")
    if spec.params_total_b <= 0:
        raise CalculatorError("model profile is missing a positive total parameter count")
    if not allow_architectureless:
        if spec.layers <= 0:
            raise CalculatorError("model profile is missing num_hidden_layers/--layers")
        if not (spec.mla_rank and spec.mla_rope) and (spec.kv_heads <= 0 or spec.head_dim <= 0):
            raise CalculatorError("model profile needs KV heads/head dimension or MLA dimensions")
    return spec


def load_gpu_catalog() -> Tuple[Dict[str, Dict[str, Any]], str, bool]:
    try:
        data = _read_json(GPU_CATALOG_FILE)
    except CalculatorError:
        return dict(FALLBACK_GPUS), "built-in fallback", True
    rows = data.get("gpus", data)
    if not isinstance(rows, dict) or not rows:
        return dict(FALLBACK_GPUS), "built-in fallback", True
    normalized: Dict[str, Dict[str, Any]] = {}
    for key, value in rows.items():
        if not isinstance(value, dict):
            continue
        row = dict(value)
        row.setdefault("gpus_per_node_default", 4 if any(x in key.upper() for x in ("L40S", "L4", "RTX")) else 8)
        row.setdefault("source", "references/gpu-catalog.json")
        normalized[str(key)] = row
    return normalized, "references/gpu-catalog.json", False


def get_gpu(key: str, catalog: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if key not in catalog:
        raise CalculatorError("unknown GPU %s; available: %s" % (key, ", ".join(sorted(catalog))))
    row = dict(catalog[key])
    for required in ("memory_gb", "mem_bw_tbps", "fp16_dense_tflops"):
        if _number(row.get(required), -1) < 0:
            raise CalculatorError("GPU %s is missing %s" % (key, required))
    row["key"] = key
    return row


def precision_bytes(precision: str, kv: bool = False) -> float:
    table = KV_BYTES if kv else WEIGHT_BYTES
    if precision not in table:
        raise CalculatorError("unsupported %s precision: %s" % ("KV" if kv else "weight", precision))
    return table[precision]


def kv_bytes_per_token(model: ModelSpec, kv_precision: str = "fp16") -> int:
    """Logical short-context KV bytes/token across all attention layers."""
    b = precision_bytes(kv_precision, kv=True)
    attention_layers = model.full_layers + model.sliding_layers
    if model.mla_rank and model.mla_rope:
        return int((model.mla_rank + model.mla_rope) * attention_layers * b)
    return int(2 * attention_layers * model.kv_heads * model.head_dim * b)


def kv_cache_bytes_for_context(model: ModelSpec, context: int, kv_precision: str = "fp16",
                               tp: int = 1, pp: int = 1, per_rank: bool = False) -> int:
    """KV bytes for one request; exact logical layer sum from report section 2."""
    if context < 0 or tp <= 0 or pp <= 0:
        raise CalculatorError("context, TP, and PP must be non-negative/positive")
    b = precision_bytes(kv_precision, kv=True)
    full_layers = int(math.ceil(float(model.full_layers) / pp)) if per_rank else model.full_layers
    sliding_layers = int(math.ceil(float(model.sliding_layers) / pp)) if per_rank else model.sliding_layers
    if model.mla_rank and model.mla_rope:
        # Current MLA latent is replicated over TP; pipeline parallelism partitions layers.
        return int((model.mla_rank + model.mla_rope) * b *
                   ((full_layers * context) +
                    (sliding_layers * min(context, model.sliding_window or context))))
    heads = max(1, int(math.ceil(float(model.kv_heads) / tp))) if per_rank else model.kv_heads
    retained = full_layers * context
    retained += sliding_layers * min(context, model.sliding_window or context)
    return int(2 * heads * model.head_dim * b * retained)


def kv_formula(model: ModelSpec, context: int, kv_precision: str, tp: int, pp: int) -> str:
    b = precision_bytes(kv_precision, kv=True)
    if model.mla_rank and model.mla_rope:
        base = "MLA: (%d+%d)*%.4g*(%d*%d" % (
            model.mla_rank, model.mla_rope, b, model.full_layers, context)
    else:
        base = "GQA/MHA/MQA: 2*%d*%d*%.4g*(%d*%d" % (
            model.kv_heads, model.head_dim, b, model.full_layers, context)
    if model.sliding_layers:
        base += "+%d*min(%d,%d)" % (model.sliding_layers, context, model.sliding_window or context)
    base += ")"
    if model.mamba_layers:
        base += "; + %d Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes)" % model.mamba_layers
    if tp > model.kv_heads and not (model.mla_rank and model.mla_rope):
        base += "; TP>%d replicates KV heads" % model.kv_heads
    if pp > 1:
        base += "; layers partitioned over PP=%d for rank-fit" % pp
    return base


def users_per_replica(kv_pool_bytes_per_rank: float, kv_bytes_per_request_per_rank: float) -> int:
    if kv_pool_bytes_per_rank <= 0 or kv_bytes_per_request_per_rank <= 0:
        return 0
    return max(0, int(math.floor(kv_pool_bytes_per_rank / kv_bytes_per_request_per_rank)))


def _tp_over_pcie(gpu: Dict[str, Any], tp: int) -> bool:
    if tp <= 1 or _number(gpu.get("nvlink_gbps"), 0) > 0:
        return False
    key = str(gpu.get("key", "")).upper()
    form = str(gpu.get("form_factor", "")).upper()
    vendor = str(gpu.get("vendor", "NVIDIA")).upper()
    named_pcie_only = any(name in key for name in (
        "L4-", "L40S", "RTX-PRO", "RTX PRO", "H100-PCIE",
    ))
    return named_pcie_only or (vendor == "NVIDIA" and "PCIE" in form)


def _tp_efficiency(tp: int, override: Optional[float], pcie: bool = False) -> float:
    if override is not None:
        return override
    if pcie:
        return PCIE_TP_EFFICIENCY.get(tp, PCIE_TP_EFFICIENCY[8])
    return DEFAULT_TP_EFFICIENCY.get(tp, DEFAULT_TP_EFFICIENCY[8])


def _gpu_compute_tflops(gpu: Dict[str, Any], precision: str) -> float:
    if precision in ("fp16", "bf16"):
        return _number(gpu.get("fp16_dense_tflops"), 0)
    if precision in ("int4", "nvfp4", "mxfp4") and _number(gpu.get("fp4_dense_tflops"), 0) > 0:
        return _number(gpu.get("fp4_dense_tflops"), 0)
    fp8 = _number(gpu.get("fp8_dense_tflops"), 0)
    return fp8 if fp8 > 0 else _number(gpu.get("fp16_dense_tflops"), 0)


def _max_true(limit: int, predicate: Any) -> int:
    if limit <= 0 or not predicate(1):
        return 0
    lo, hi = 1, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _workload(args: argparse.Namespace) -> Dict[str, Any]:
    name = getattr(args, "use_case", None)
    profile: Dict[str, Any] = {}
    canonical = None
    if name:
        canonical = USE_CASE_ALIASES.get(name, name)
        if canonical not in USE_CASES:
            raise CalculatorError("unknown use case %s; available: %s" % (name, ", ".join(sorted(USE_CASES))))
        profile = USE_CASES[canonical]
    input_tokens = getattr(args, "input_tokens", None)
    output_tokens = getattr(args, "output_tokens", None)
    input_tokens = int(input_tokens if input_tokens is not None else profile.get("input_tokens", 1000))
    output_tokens = int(output_tokens if output_tokens is not None else profile.get("output_tokens", 250))
    concurrent_arg = getattr(args, "concurrent", None)
    total_users = getattr(args, "total_users", None)
    items = getattr(args, "items", None)
    deadline_hours = getattr(args, "deadline_hours", None)
    residence_override = getattr(args, "residence_s", None)
    batch_requested = (concurrent_arg is None and total_users is None and
                       (items is not None or deadline_hours is not None or
                        residence_override is not None))
    context = getattr(args, "context", None)
    context_default_basis = "use-case or manual served-context default"
    if context is None and batch_requested:
        # Offline jobs need one item to fit, not the profile's interactive
        # long-context envelope.  Round to a deterministic 512-token engine tier.
        context = int(math.ceil((input_tokens + output_tokens) / 512.0) * 512)
        context_default_basis = "batch ISL+OSL rounded up to a 512-token tier"
    else:
        context = int(context if context is not None else
                      profile.get("context", input_tokens + output_tokens))
        if getattr(args, "context", None) is not None:
            context_default_basis = "explicit --context"
    if context < input_tokens + output_tokens:
        raise CalculatorError("--context must be at least --input-tokens + --output-tokens")
    prefix_hit = getattr(args, "prefix_hit", None)
    prefix_hit = float(prefix_hit if prefix_hit is not None else profile.get("prefix_hit", 0.0))
    if not 0 <= prefix_hit <= 1:
        raise CalculatorError("--prefix-hit must be between 0 and 1")
    ttft = getattr(args, "ttft_slo_s", None)
    ttft = float(ttft if ttft is not None else profile.get("ttft_slo_s")) if (ttft is not None or profile.get("ttft_slo_s") is not None) else None
    tpot = getattr(args, "tpot_slo_ms", None)
    user_tps = getattr(args, "tok_s_per_user", None)
    user_tps = float(user_tps if user_tps is not None else profile.get("tok_s_per_user")) if (user_tps is not None or profile.get("tok_s_per_user") is not None) else None
    if tpot is not None:
        tpot_tps = 1000.0 / float(tpot)
        user_tps = max(user_tps or 0.0, tpot_tps)
    note = None
    raw_concurrent = None
    batch_mode = False
    if concurrent_arg is not None:
        concurrent = int(concurrent_arg)
        ignored = []
        if total_users is not None:
            ignored.append("--total-users")
        if items is not None or deadline_hours is not None:
            ignored.append("--items/--deadline-hours")
        if ignored:
            note = "--concurrent wins; ignoring %s" % " and ".join(ignored)
            if not getattr(args, "_concurrency_precedence_noted", False):
                print("note: %s" % note, file=sys.stderr)
                setattr(args, "_concurrency_precedence_noted", True)
    elif total_users is not None:
        if not profile or profile.get("active_fraction") is None:
            raise CalculatorError("--total-users requires a use case with a population-to-concurrency default")
        raw_concurrent = (float(total_users) * profile["active_fraction"] * profile["requests_per_hour"] *
                          profile["calls_per_task"] * profile["fanout"] * profile["residence_s"] / 3600.0)
        concurrent = int(math.ceil(raw_concurrent * DEFAULT_BURST_RESERVE))
        note = ("A: derived with Little's law from total population and embedded use-case defaults; "
                "raw %.4f, then 1.30 burst reserve => %d. Replace with timestamped telemetry."
                % (raw_concurrent, concurrent))
    elif items is not None or deadline_hours is not None or residence_override is not None:
        if canonical not in ("summarization", "classification", "embeddings"):
            raise CalculatorError("--items/--deadline-hours requires use case summarization, classification, or embeddings")
        if items is None or deadline_hours is None:
            raise CalculatorError("batch sizing requires both --items N and --deadline-hours H")
        if items <= 0 or deadline_hours <= 0:
            raise CalculatorError("--items and --deadline-hours must be positive")
        residence = float(residence_override if residence_override is not None
                          else profile.get("residence_s") or 0.0)
        if residence <= 0:
            raise CalculatorError("batch sizing needs positive --residence-s or a profile residence default")
        raw_concurrent = float(items) / (float(deadline_hours) * 3600.0) * residence
        concurrent = max(1, int(math.ceil(raw_concurrent)))
        batch_mode = True
        note = ("informational only: items/(deadline_hours*3600)*residence_s = "
                "%.6g in-flight; fleet sizing uses throughput with no population burst reserve" %
                raw_concurrent)
    else:
        raise CalculatorError(
            "provide --concurrent N, --total-users N with --use-case, or "
            "--items N --deadline-hours H for a batch use case")
    if concurrent <= 0:
        raise CalculatorError("concurrency must be positive")
    if getattr(args, "batch", None) is not None and not batch_mode:
        raise CalculatorError("--batch requires --items and --deadline-hours")
    avg_context_arg = getattr(args, "avg_context", None)
    avg_context = float(avg_context_arg if avg_context_arg is not None
                        else input_tokens + output_tokens / 2.0)
    if avg_context <= 0 or avg_context > context:
        raise CalculatorError("--avg-context must be positive and no larger than --context")
    return {
        "use_case": canonical or "manual", "input_tokens": input_tokens,
        "output_tokens": output_tokens, "context": context, "prefix_hit": prefix_hit,
        "avg_context": avg_context,
        "ttft_slo_s": ttft, "tpot_slo_ms": float(tpot) if tpot is not None else None,
        "tok_s_per_user": user_tps, "concurrent": concurrent,
        "raw_concurrent": raw_concurrent, "concurrency_note": note,
        "items": items, "deadline_hours": deadline_hours,
        "batch_mode": batch_mode, "context_default_basis": context_default_basis,
        "residence_s": (float(residence_override) if residence_override is not None
                        else profile.get("residence_s")),
    }


def _validate_factors(args: argparse.Namespace) -> None:
    for name in ("gpu_mem_util", "decode_mbu", "decode_mfu", "prefill_mfu",
                 "training_mfu", "target_util"):
        value = getattr(args, name, None)
        if value is not None and not 0 < value <= 1:
            raise CalculatorError("--%s must be in (0,1]" % name.replace("_", "-"))
    if getattr(args, "headroom", 0) < 0:
        raise CalculatorError("--headroom cannot be negative")
    if getattr(args, "moe_routing_overhead", 0) < 0:
        raise CalculatorError("--moe-routing-overhead cannot be negative")
    if getattr(args, "min_step_ms", 0) < 0:
        raise CalculatorError("--min-step-ms cannot be negative")
    if getattr(args, "batch", None) is not None and args.batch <= 0:
        raise CalculatorError("--batch must be positive")


def _inference_point(model: ModelSpec, gpu: Dict[str, Any], workload: Dict[str, Any],
                     weight_precision: str, kv_precision: str, tp: int, pp: int,
                     args: argparse.Namespace,
                     decode_mbu_override: Optional[float] = None) -> Dict[str, Any]:
    _validate_factors(args)
    if tp not in (1, 2, 4, 8):
        raise CalculatorError("TP must be one of 1,2,4,8")
    gpu_mem_util = float(args.gpu_mem_util)
    framework_gb = float(args.framework_overhead_gb)
    weight_bytes = model.params_total_b * GB * precision_bytes(weight_precision)
    active_weight_bytes = model.params_active_b * GB * precision_bytes(weight_precision)
    ranks = tp * pp
    weight_per_rank = weight_bytes / ranks
    budget_per_rank = _number(gpu["memory_gb"]) * GB * gpu_mem_util
    framework_per_rank = framework_gb * GB
    kv_pool_per_rank = budget_per_rank - framework_per_rank - weight_per_rank
    kv_req_logical = kv_cache_bytes_for_context(model, workload["context"], kv_precision)
    kv_req_rank = kv_cache_bytes_for_context(model, workload["context"], kv_precision,
                                             tp=tp, pp=pp, per_rank=True)
    users_memory = users_per_replica(kv_pool_per_rank, kv_req_rank)
    physical_kv_per_replica = kv_req_rank * ranks
    avg_context = float(workload["avg_context"])
    kv_avg_logical = kv_cache_bytes_for_context(model, avg_context, kv_precision)
    kv_avg_rank = kv_cache_bytes_for_context(model, avg_context, kv_precision,
                                             tp=tp, pp=pp, per_rank=True)
    physical_kv_avg_replica = kv_avg_rank * ranks
    memory_fits_one = users_memory >= 1

    tp_over_pcie = _tp_over_pcie(gpu, tp)
    tp_eff = _tp_efficiency(tp, args.tp_efficiency, tp_over_pcie)
    tp_eff_basis = ("explicit --tp-efficiency override" if args.tp_efficiency is not None else
                    "A: UNVERIFIED PCIe-only TP planning efficiency" if tp_over_pcie else
                    "A: UNVERIFIED fast-interconnect TP planning efficiency")
    decode_mbu = float(decode_mbu_override if decode_mbu_override is not None else args.decode_mbu)
    decode_mfu = float(args.decode_mfu)
    prefill_mfu = float(args.prefill_mfu)
    target_util = float(args.target_util)
    moe_factor = 1.0 + (float(args.moe_routing_overhead) if model.is_moe else 0.0)
    aggregate_bw = _number(gpu["mem_bw_tbps"]) * 1e12 * ranks * decode_mbu * tp_eff
    peak = _gpu_compute_tflops(gpu, weight_precision)
    aggregate_decode_compute = peak * 1e12 * ranks * decode_mfu * tp_eff
    attention_layers = model.full_layers + model.sliding_layers
    min_step_s = float(args.min_step_ms) / 1000.0

    def decode_roofline_at(batch: int) -> Dict[str, Any]:
        if batch <= 0 or aggregate_bw <= 0 or aggregate_decode_compute <= 0:
            return {"step_s": math.inf, "memory_s": math.inf, "compute_s": math.inf,
                    "analytic_step_s": math.inf, "min_step_s": min_step_s,
                    "min_step_floor_binds": False, "bytes_step": 0.0,
                    "flops_step": 0.0, "binding": "unavailable"}
        if model.is_moe:
            # Conservative union upper bound from report section 3.1 when component
            # weight maps/routing traces are unavailable.
            weight_step = min(weight_bytes, active_weight_bytes * batch) * moe_factor
        else:
            weight_step = weight_bytes
        bytes_step = weight_step + physical_kv_avg_replica * batch
        dense_flops = 2.0 * model.params_active_b * GB * batch
        attention_flops = (2.0 * batch * avg_context * attention_layers *
                           model.attention_heads * model.head_dim * 2.0)
        flops_step = (dense_flops + attention_flops) * moe_factor
        memory_s = bytes_step / aggregate_bw
        compute_s = flops_step / aggregate_decode_compute
        analytic_step_s = max(memory_s, compute_s)
        step_s = max(analytic_step_s, min_step_s)
        floor_binds = min_step_s >= analytic_step_s
        return {
            "step_s": step_s, "memory_s": memory_s, "compute_s": compute_s,
            "analytic_step_s": analytic_step_s, "min_step_s": min_step_s,
            "min_step_floor_binds": floor_binds,
            "bytes_step": bytes_step, "flops_step": flops_step,
            "binding": ("min_step_floor" if floor_binds else
                        "memory" if memory_s >= compute_s else "compute"),
        }

    aggregate_compute = peak * 1e12 * ranks * prefill_mfu * tp_eff
    flops_per_prefill_token = 2.0 * model.params_active_b * GB * moe_factor
    prefill_tok_s = aggregate_compute / flops_per_prefill_token if flops_per_prefill_token > 0 else 0.0
    effective_input = workload["input_tokens"] * (1.0 - workload["prefix_hit"])
    ttft_one = effective_input / prefill_tok_s if prefill_tok_s > 0 else math.inf

    batch_size = None
    batch_size_basis = None
    batch_decode_tok_s = None
    batch_items_s = None
    batch_prefill_items_s_budget = None
    batch_decode_items_s_budget = None
    batch_prefill_service_s = None
    batch_decode_service_s = None
    batch_prefill_fraction = None
    batch_decode_fraction = None
    batch_binding = None
    if workload.get("batch_mode"):
        batch_cap = getattr(args, "batch", None)
        batch_size = min(users_memory, batch_cap) if batch_cap is not None else users_memory
        batch_size_basis = ("min(memory maximum, explicit --batch)" if batch_cap is not None
                            else "memory-maximum batch")
        if batch_size > 0:
            batch_roofline = decode_roofline_at(batch_size)
            batch_decode_tok_s = (batch_size / batch_roofline["step_s"]
                                  if batch_roofline["step_s"] > 0 else 0.0)
            batch_prefill_service_s = (workload["input_tokens"] / prefill_tok_s
                                       if prefill_tok_s > 0 else math.inf) \
                                      if workload["input_tokens"] else 0.0
            batch_decode_service_s = (workload["output_tokens"] / batch_decode_tok_s
                                      if batch_decode_tok_s > 0 else math.inf) \
                                     if workload["output_tokens"] else 0.0
            total_service_s = batch_prefill_service_s + batch_decode_service_s
            batch_items_s = (target_util / total_service_s
                             if total_service_s > 0 and math.isfinite(total_service_s) else 0.0)
            batch_prefill_items_s_budget = (target_util * prefill_tok_s / workload["input_tokens"]
                                            if workload["input_tokens"] else None)
            batch_decode_items_s_budget = (target_util * batch_decode_tok_s / workload["output_tokens"]
                                           if workload["output_tokens"] else None)
            batch_prefill_fraction = (batch_items_s * batch_prefill_service_s
                                      if math.isfinite(batch_prefill_service_s) else None)
            batch_decode_fraction = (batch_items_s * batch_decode_service_s
                                     if math.isfinite(batch_decode_service_s) else None)
            batch_binding = ("prefill" if batch_prefill_service_s >= batch_decode_service_s
                             else "decode")
        else:
            batch_binding = "memory"

    def operating_at(batch: int) -> Dict[str, Any]:
        """Coupled chunked-prefill/decode steady state for one active batch."""
        roofline = decode_roofline_at(batch)
        rho = 0.0
        # Damped fixed-point rounds avoid oscillation near saturation while keeping
        # the calculation deterministic.  rho = (batch/W)*prefill_service_time.
        for _ in range(16):
            coupled_step = roofline["step_s"] / max(1.0 - rho, 1e-9)
            per_user_tps = 1.0 / coupled_step if coupled_step > 0 else 0.0
            residence = (ttft_one + workload["output_tokens"] / per_user_tps
                         if per_user_tps > 0 else math.inf)
            arrival_rate = batch / residence if residence > 0 and math.isfinite(residence) else 0.0
            next_rho = arrival_rate * ttft_one if math.isfinite(ttft_one) else 1.0
            next_rho = max(0.0, min(next_rho, 0.999999999))
            updated = 0.5 * rho + 0.5 * next_rho
            if abs(updated - rho) < 1e-10:
                rho = updated
                break
            rho = updated
        coupled_step = roofline["step_s"] / max(1.0 - rho, 1e-9)
        per_user_tps = 1.0 / coupled_step if coupled_step > 0 else 0.0
        residence = (ttft_one + workload["output_tokens"] / per_user_tps
                     if per_user_tps > 0 else math.inf)
        arrival_rate = batch / residence if residence > 0 and math.isfinite(residence) else 0.0
        modeled_ttft = (ttft_one * (1.0 + rho / (2.0 * (1.0 - rho)))
                        if rho < 1.0 else math.inf)
        return {
            "batch": batch, "decode_tok_s": batch / coupled_step if coupled_step > 0 else 0.0,
            "per_user_tps": per_user_tps, "step_s": coupled_step,
            "base_step_s": roofline["step_s"], "memory_s": roofline["memory_s"],
            "compute_s": roofline["compute_s"], "bytes_step": roofline["bytes_step"],
            "analytic_roofline_step_s": roofline["analytic_step_s"],
            "min_step_s": roofline["min_step_s"],
            "min_step_floor_binds": roofline["min_step_floor_binds"],
            "flops_step": roofline["flops_step"], "roofline_binding": roofline["binding"],
            "prefill_busy_fraction": rho, "residence_s": residence,
            "arrival_rate_per_s": arrival_rate, "modeled_ttft_s": modeled_ttft,
        }

    required_tps = workload.get("tok_s_per_user")
    single = operating_at(1)
    slo_unattainable_reason = None
    if required_tps and single["per_user_tps"] < required_tps:
        # Replicas cannot improve a single-stream latency bound.  Keep producing a
        # memory/rate capacity plan, but explicitly exclude this unattainable SLO.
        users_decode = users_memory
        slo_unattainable_reason = (
            "single-stream decode %.6g tok/s is below requested %.6g tok/s; "
            "fleet capacity is reported without the decode-tps constraint"
            % (single["per_user_tps"], required_tps))
    elif required_tps:
        users_decode = _max_true(
            users_memory, lambda b: operating_at(b)["per_user_tps"] >= required_tps)
    else:
        users_decode = users_memory
    ttft_slo = workload.get("ttft_slo_s")
    def prefill_capacity_ok(batch: int) -> bool:
        op = operating_at(batch)
        return (op["prefill_busy_fraction"] <= target_util and
                (ttft_slo is None or op["modeled_ttft_s"] <= ttft_slo))
    users_prefill = _max_true(users_memory, prefill_capacity_ok)
    users_slo = min(users_memory, users_decode, users_prefill)
    batch_for_metrics = max(1, min(users_slo or users_memory or 1, workload["concurrent"]))
    operating = operating_at(batch_for_metrics)

    constraint_caps = {"memory": users_memory, "decode": users_decode, "prefill": users_prefill}
    binding = min(constraint_caps, key=lambda key: constraint_caps[key])
    overhead_gb = ((_number(gpu["memory_gb"]) * (1.0 - gpu_mem_util) + framework_gb) * ranks)
    return {
        "tp": tp, "pp": pp, "gpus_per_replica": ranks,
        "weight_precision": weight_precision, "kv_precision": kv_precision,
        "weights_gb": weight_bytes / GB, "weights_gib": weight_bytes / GIB,
        "weights_gb_per_rank": weight_per_rank / GB,
        "overhead_gb_per_replica": overhead_gb,
        "framework_overhead_gb_per_rank": framework_gb,
        "kv_bytes_per_token": kv_bytes_per_token(model, kv_precision),
        "kv_bytes_per_token_effective_at_context": (kv_req_logical / workload["context"] if workload["context"] else 0),
        "kv_formula": kv_formula(model, workload["context"], kv_precision, tp, pp),
        "kv_gb_per_request_logical": kv_req_logical / GB,
        "kv_gb_per_request_physical_replica": physical_kv_per_replica / GB,
        "kv_gb_per_request_per_rank": kv_req_rank / GB,
        "max_memory_context": workload["context"],
        "average_active_context": avg_context,
        "kv_gb_at_average_context_logical": kv_avg_logical / GB,
        "kv_gb_at_average_context_physical_replica": physical_kv_avg_replica / GB,
        "usable_kv_pool_gb_per_replica": max(0.0, kv_pool_per_rank * ranks / GB),
        "usable_kv_pool_gb_per_rank": max(0.0, kv_pool_per_rank / GB),
        "users_per_replica_memory": users_memory,
        "decode_tok_s_per_replica": operating["decode_tok_s"],
        "decode_tok_s_per_user_at_batch": operating["per_user_tps"],
        "decode_batch_for_metric": batch_for_metrics,
        "modeled_tpot_ms_at_batch": operating["step_s"] * 1000.0,
        "decode_base_roofline_step_s": operating["base_step_s"],
        "decode_analytic_roofline_step_s": operating["analytic_roofline_step_s"],
        "decode_memory_step_s": operating["memory_s"],
        "decode_compute_step_s": operating["compute_s"],
        "decode_min_step_ms": operating["min_step_s"] * 1000.0,
        "decode_min_step_basis": "A: UNVERIFIED scheduler/kernel-launch floor",
        "decode_min_step_floor_binds": operating["min_step_floor_binds"],
        "decode_roofline_binding": operating["roofline_binding"],
        "decode_bytes_per_step": operating["bytes_step"],
        "decode_flops_per_step": operating["flops_step"],
        "prefill_tok_s_per_replica": prefill_tok_s,
        "batch_mode": bool(workload.get("batch_mode")),
        "batch_size": batch_size,
        "batch_size_basis": batch_size_basis,
        "batch_memory_max": users_memory if workload.get("batch_mode") else None,
        "batch_decode_tok_s_per_replica": batch_decode_tok_s,
        "batch_prefill_tok_s_per_replica": prefill_tok_s if workload.get("batch_mode") else None,
        "batch_items_per_s_per_replica": batch_items_s,
        "batch_prefill_items_per_s_budget": batch_prefill_items_s_budget,
        "batch_decode_items_per_s_budget": batch_decode_items_s_budget,
        "batch_prefill_service_s_per_item": batch_prefill_service_s,
        "batch_decode_service_s_per_item": batch_decode_service_s,
        "batch_prefill_utilization_at_capacity": batch_prefill_fraction,
        "batch_decode_utilization_at_capacity": batch_decode_fraction,
        "batch_binding_resource": batch_binding,
        "modeled_ttft_s_one_request": ttft_one,
        "modeled_ttft_s_at_batch": operating["modeled_ttft_s"],
        "prefill_busy_fraction_at_batch": operating["prefill_busy_fraction"],
        "request_residence_s_at_batch": operating["residence_s"],
        "arrival_rate_per_s_at_batch": operating["arrival_rate_per_s"],
        "effective_prefill_tokens_after_prefix_hit": effective_input,
        "users_per_replica_decode_slo": users_decode,
        "users_per_replica_prefill_slo": users_prefill,
        "users_per_replica_slo": users_slo,
        "binding_constraint": binding,
        "memory_fits_one_request": memory_fits_one,
        "single_stream_tok_s_per_user": single["per_user_tps"],
        "single_stream_min_step_floor_binds": single["min_step_floor_binds"],
        "slo_unattainable_reason": slo_unattainable_reason,
        "tp_efficiency": tp_eff, "decode_mbu": decode_mbu,
        "tp_over_pcie": tp_over_pcie, "tp_efficiency_basis": tp_eff_basis,
        "decode_mfu": decode_mfu, "prefill_mfu": prefill_mfu,
        "target_util": target_util, "moe_routing_overhead": moe_factor - 1.0,
    }


def _inference_fleet(candidate: Dict[str, Any], plan_concurrent: int,
                     replicas_min: int, gpus_per_node: int,
                     ha_mode: str = "replica") -> Dict[str, Any]:
    cap_memory = candidate["users_per_replica_memory"]
    cap_decode = candidate["users_per_replica_decode_slo"]
    cap_prefill = candidate["users_per_replica_prefill_slo"]
    replicas_memory = int(math.ceil(float(plan_concurrent) / cap_memory)) if cap_memory else None
    replicas_decode = int(math.ceil(float(plan_concurrent) / cap_decode)) if cap_decode else None
    replicas_prefill = int(math.ceil(float(plan_concurrent) / cap_prefill)) if cap_prefill else None
    infeasible: List[str] = []
    if not cap_memory:
        infeasible.append("memory: one request does not fit")
    if not cap_prefill:
        infeasible.append("prefill: batch 1 misses target utilization or TTFT SLO")
    if infeasible:
        return {
            "replicas_memory": replicas_memory, "replicas_decode": replicas_decode,
            "replicas_prefill": replicas_prefill, "replicas": None, "gpus": None,
            "nodes": None, "binding": "infeasible", "final_batch": 0,
            "normal_replicas": None, "normal_gpus": None, "normal_nodes": None,
            "failure_capacity": None, "infeasible": infeasible,
        }
    availability_floor = int(replicas_min) if ha_mode == "replica" else 1
    needs = {
        "memory": replicas_memory or 0, "decode": replicas_decode or 0,
        "prefill": replicas_prefill or 0,
        "production_ha" if ha_mode == "replica" else "minimum_one": availability_floor,
    }
    normal_replicas = max(needs.values())
    normal_gpus = normal_replicas * candidate["gpus_per_replica"]
    normal_nodes = int(math.ceil(float(normal_gpus) / gpus_per_node))
    replicas = normal_replicas
    failure_capacity = None
    binding = max(needs, key=lambda key: needs[key])
    if ha_mode == "node":
        spare_replicas = max(1, gpus_per_node // candidate["gpus_per_replica"])
        replicas += spare_replicas
        binding = "node_ha"
        failure_capacity = {
            "replicas_with_one_node_down": normal_replicas,
            "gpus_with_one_node_down": normal_gpus,
            "nodes_with_one_node_down": normal_nodes,
            "planned_concurrent_supported": (
                normal_replicas * candidate["users_per_replica_slo"] >= plan_concurrent),
        }
    gpus_total = replicas * candidate["gpus_per_replica"]
    return {
        "replicas_memory": replicas_memory, "replicas_decode": replicas_decode,
        "replicas_prefill": replicas_prefill, "replicas": replicas,
        "gpus": gpus_total, "nodes": int(math.ceil(float(gpus_total) / gpus_per_node)),
        "binding": binding,
        "final_batch": int(math.ceil(float(plan_concurrent) / normal_replicas)),
        "normal_replicas": normal_replicas, "normal_gpus": normal_gpus,
        "normal_nodes": normal_nodes, "failure_capacity": failure_capacity,
        "infeasible": [],
    }


def _batch_fleet(candidate: Dict[str, Any], workload: Dict[str, Any],
                 headroom: float, replicas_min: int, gpus_per_node: int,
                 ha_mode: str) -> Dict[str, Any]:
    deadline_s = float(workload["deadline_hours"]) * 3600.0
    required_items_s = float(workload["items"]) / deadline_s
    planned_items_s = required_items_s * (1.0 + headroom)
    per_replica_items_s = candidate.get("batch_items_per_s_per_replica") or 0.0
    if not candidate["memory_fits_one_request"] or per_replica_items_s <= 0:
        return {
            "replicas_memory": None, "replicas_decode": None,
            "replicas_prefill": None, "replicas_throughput": None,
            "replicas": None, "gpus": None, "nodes": None,
            "binding": "memory" if not candidate["memory_fits_one_request"] else
                       candidate.get("batch_binding_resource") or "infeasible",
            "final_batch": 0, "normal_replicas": None, "normal_gpus": None,
            "normal_nodes": None, "failure_capacity": None,
            "required_items_per_s": required_items_s,
            "planned_items_per_s": planned_items_s,
            "required_prefill_tok_s": required_items_s * workload["input_tokens"],
            "required_decode_tok_s": required_items_s * workload["output_tokens"],
            "planned_prefill_tok_s": planned_items_s * workload["input_tokens"],
            "planned_decode_tok_s": planned_items_s * workload["output_tokens"],
            "achievable_items_per_s": 0.0, "achievable_prefill_tok_s": 0.0,
            "achievable_decode_tok_s": 0.0, "hours_to_finish": None,
            "infeasible": ["memory: one batch item does not fit" if not candidate["memory_fits_one_request"]
                           else "throughput: replica capacity unavailable"],
        }

    replicas_throughput = max(1, int(math.ceil(planned_items_s / per_replica_items_s)))
    availability_floor = int(replicas_min) if ha_mode == "replica" else 1
    normal_replicas = max(replicas_throughput, availability_floor)
    normal_gpus = normal_replicas * candidate["gpus_per_replica"]
    normal_nodes = int(math.ceil(float(normal_gpus) / gpus_per_node))
    replicas = normal_replicas
    failure_capacity = None
    if ha_mode == "node":
        spare_replicas = max(1, gpus_per_node // candidate["gpus_per_replica"])
        replicas += spare_replicas
        failure_capacity = {
            "replicas_with_one_node_down": normal_replicas,
            "gpus_with_one_node_down": normal_gpus,
            "nodes_with_one_node_down": normal_nodes,
            "planned_items_per_s_supported": (
                normal_replicas * per_replica_items_s >= planned_items_s),
        }
    gpus_total = replicas * candidate["gpus_per_replica"]
    achievable_items_s = replicas * per_replica_items_s
    return {
        "replicas_memory": None, "replicas_decode": None,
        "replicas_prefill": None, "replicas_throughput": replicas_throughput,
        "replicas": replicas, "gpus": gpus_total,
        "nodes": int(math.ceil(float(gpus_total) / gpus_per_node)),
        "binding": candidate.get("batch_binding_resource") or "throughput",
        "final_batch": candidate["batch_size"],
        "normal_replicas": normal_replicas, "normal_gpus": normal_gpus,
        "normal_nodes": normal_nodes, "failure_capacity": failure_capacity,
        "required_items_per_s": required_items_s,
        "planned_items_per_s": planned_items_s,
        "required_prefill_tok_s": required_items_s * workload["input_tokens"],
        "required_decode_tok_s": required_items_s * workload["output_tokens"],
        "planned_prefill_tok_s": planned_items_s * workload["input_tokens"],
        "planned_decode_tok_s": planned_items_s * workload["output_tokens"],
        "achievable_items_per_s": achievable_items_s,
        "achievable_prefill_tok_s": achievable_items_s * workload["input_tokens"],
        "achievable_decode_tok_s": achievable_items_s * workload["output_tokens"],
        "hours_to_finish": float(workload["items"]) / achievable_items_s / 3600.0,
        "infeasible": [],
    }


def _fleet_for_workload(candidate: Dict[str, Any], workload: Dict[str, Any],
                        plan_concurrent: int, args: argparse.Namespace,
                        gpus_per_node: int) -> Dict[str, Any]:
    if workload.get("batch_mode"):
        return _batch_fleet(candidate, workload, args.headroom, args.replicas_min,
                            gpus_per_node, args.ha_mode)
    return _inference_fleet(candidate, plan_concurrent, args.replicas_min,
                            gpus_per_node, args.ha_mode)


def choose_tp(model: ModelSpec, gpu: Dict[str, Any], workload: Dict[str, Any],
              weight_precision: str, kv_precision: str, pp: int,
              gpus_per_node: int, plan_concurrent: int,
              args: argparse.Namespace) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
    attempts: List[Dict[str, Any]] = []
    feasible: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    requested = str(args.tp)
    options = [int(requested)] if requested != "auto" else [1, 2, 4, 8]
    options = [x for x in options if x <= gpus_per_node]
    if not options:
        raise CalculatorError("no TP candidate fits the --gpus-per-node domain")
    for tp in options:
        point = _inference_point(model, gpu, workload, weight_precision, kv_precision, tp, pp, args)
        fleet = _fleet_for_workload(point, workload, plan_concurrent, args, gpus_per_node)
        attempts.append({
            "tp": tp, "fits_one_request": point["memory_fits_one_request"],
            "users_per_replica_memory": point["users_per_replica_memory"],
            "users_per_replica_slo": point["users_per_replica_slo"],
            "replicas": fleet["replicas"], "gpus": fleet["gpus"],
            "batch_size": point["batch_size"],
            "batch_items_per_s_per_replica": point["batch_items_per_s_per_replica"],
            "batch_hours_to_finish": fleet.get("hours_to_finish"),
            "tp_over_pcie": point["tp_over_pcie"],
            "tp_efficiency": point["tp_efficiency"],
            "weights_gb_per_rank": point["weights_gb_per_rank"],
            "usable_kv_pool_gb_per_rank": point["usable_kv_pool_gb_per_rank"],
        })
        if point["memory_fits_one_request"]:
            feasible.append((tp, point, fleet))
    if not feasible:
        raise CalculatorError("model plus one request does not fit any allowed TP within one node")
    if requested != "auto":
        chosen = feasible[0]
    else:
        # Prefer an SLO-feasible fleet, then minimize total GPUs; ties use lower TP.
        deployable = [item for item in feasible if item[2]["gpus"] is not None]
        candidates = deployable or feasible
        chosen = min(candidates, key=lambda item: (
            item[2]["gpus"] if item[2]["gpus"] is not None else math.inf, item[0]))
    return chosen[0], chosen[1], attempts


def _supports_fp8_kv(gpu: Dict[str, Any]) -> bool:
    key = str(gpu.get("key", "")).upper()
    return any(name in key for name in (
        "H100", "H200", "H20-", "L4-", "L40S", "RTX-PRO", "RTX PRO",
        "B200", "B300", "GB200", "GB300", "MI300", "MI325", "MI350", "MI355",
        "GAUDI3",
    ))


def _precision_compatibility_warnings(gpu: Dict[str, Any], precision: str) -> List[str]:
    key = str(gpu.get("key", "")).upper()
    blackwell = any(name in key for name in (
        "B200", "B300", "GB200", "GB300", "RTX-PRO-6000",
    ))
    warnings: List[str] = []
    if precision == "nvfp4" and not blackwell:
        warnings.append("NVFP4 is a Blackwell-only serving format; verify accelerator/backend compatibility")
    if precision == "int8" and blackwell:
        warnings.append("INT8 W8A8 is not supported on Blackwell by the referenced RHAII matrix; choose FP8/FP4")
    return ["%s: %s" % (gpu.get("key", "GPU"), warning) for warning in warnings]


def _recommended_vllm_args(workload: Dict[str, Any], tp: int, gpu_mem_util: float,
                           kv_precision: str, users_per_replica_slo: int,
                           gpu: Optional[Dict[str, Any]] = None,
                           add_sequence_headroom: bool = True) -> str:
    sequence_factor = 1.2 if add_sequence_headroom else 1.0
    max_num_seqs = max(1, int(math.ceil(users_per_replica_slo * sequence_factor)))
    values = [
        "--max-model-len %d" % workload["context"],
        "--tensor-parallel-size %d" % tp,
        "--gpu-memory-utilization %.6g" % gpu_mem_util,
    ]
    if kv_precision == "fp8":
        dtype = "fp8_inc" if gpu and "GAUDI" in str(gpu.get("key", "")).upper() else "fp8"
        values.append("--kv-cache-dtype %s" % dtype)
    values.extend(["--enable-prefix-caching", "--max-num-seqs %d" % max_num_seqs])
    return " ".join(values)


def calculate_inference(args: argparse.Namespace, model: ModelSpec, gpu: Dict[str, Any],
                        gpu_catalog_source: str) -> Dict[str, Any]:
    workload = _workload(args)
    args.ha_mode = args.ha_mode or ("none" if workload.get("batch_mode") else "replica")
    if model.max_context and workload["context"] > model.max_context:
        raise CalculatorError("served context %d exceeds model profile maximum %d" %
                              (workload["context"], model.max_context))
    weight_precision = args.weight_precision or model.native_precision
    kv_precision = args.kv_precision
    gpus_per_node = args.gpus_per_node or _integer(gpu.get("gpus_per_node_default"), 8)
    plan_concurrent = (workload["concurrent"] if workload.get("batch_mode") else
                       int(math.ceil(workload["concurrent"] * (1.0 + args.headroom))))
    tp, point, attempts = choose_tp(model, gpu, workload, weight_precision, kv_precision,
                                    args.pp, gpus_per_node, plan_concurrent, args)
    primary_fleet = _fleet_for_workload(
        point, workload, plan_concurrent, args, gpus_per_node)
    cap_memory = point["users_per_replica_memory"]
    cap_decode = point["users_per_replica_decode_slo"]
    cap_prefill = point["users_per_replica_prefill_slo"]
    sensitivity: Dict[str, Any] = {}
    for mbu in (0.35, 0.65):
        alternate = _inference_point(model, gpu, workload, weight_precision, kv_precision,
                                     tp, args.pp, args, decode_mbu_override=mbu)
        alternate_fleet = _fleet_for_workload(
            alternate, workload, plan_concurrent, args, gpus_per_node)
        sensitivity["decode_mbu_%.2f" % mbu] = {
            "decode_mbu": mbu,
            "users_per_replica": alternate["users_per_replica_slo"],
            "batch_items_per_s_per_replica": alternate["batch_items_per_s_per_replica"],
            "replicas": alternate_fleet["replicas"],
            "gpus": alternate_fleet["gpus"],
            "single_stream_tok_s_per_user": alternate["single_stream_tok_s_per_user"],
            "slo_unattainable_reason": alternate["slo_unattainable_reason"],
        }
    max_sequences = (point["batch_size"] if workload.get("batch_mode") else
                     point["users_per_replica_slo"])
    vllm_args = _recommended_vllm_args(
        workload, tp, args.gpu_mem_util, kv_precision, max_sequences, gpu,
        add_sequence_headroom=not workload.get("batch_mode"))
    kv_fp8_hint = None
    if kv_precision == "fp16" and _supports_fp8_kv(gpu):
        hint_tp, hint_point, _ = choose_tp(
            model, gpu, workload, weight_precision, "fp8", args.pp,
            gpus_per_node, plan_concurrent, args)
        hint_fleet = _fleet_for_workload(
            hint_point, workload, plan_concurrent, args, gpus_per_node)
        kv_fp8_hint = {
            "kv_precision": "fp8", "tp": hint_tp,
            "users_per_replica": hint_point["users_per_replica_slo"],
            "batch_items_per_s_per_replica": hint_point["batch_items_per_s_per_replica"],
            "hours_to_finish": hint_fleet.get("hours_to_finish"),
            "replicas": hint_fleet["replicas"], "gpus": hint_fleet["gpus"],
            "nodes": hint_fleet["nodes"],
            "vllm_arg": ("--kv-cache-dtype fp8_inc" if "GAUDI" in gpu["key"].upper()
                         else "--kv-cache-dtype fp8"),
        }
    slo_mark = point["slo_unattainable_reason"]
    point.update({
        "command": "inference", "model": model.name, "model_source": model.source,
        "gpu": gpu["key"], "gpu_catalog_source": gpu_catalog_source,
        "gpu_memory_gb": _number(gpu["memory_gb"]), "gpus_per_node": gpus_per_node,
        "workload": workload,
        "batch_mode": bool(workload.get("batch_mode")),
        "concurrent_before_headroom": (None if workload.get("batch_mode") else
                                       workload["concurrent"]),
        "headroom": args.headroom,
        "headroom_basis": ("batch throughput reserve; no 1.30 population burst" if
                           workload.get("batch_mode") else "interactive concurrency reserve"),
        "planned_concurrent": None if workload.get("batch_mode") else plan_concurrent,
        "replicas_memory": primary_fleet["replicas_memory"],
        "replicas_decode_slo": primary_fleet["replicas_decode"],
        "replicas_prefill_slo": primary_fleet["replicas_prefill"],
        "replicas_throughput": primary_fleet.get("replicas_throughput"),
        "replicas_min": args.replicas_min,
        "ha_mode": args.ha_mode,
        "replica_floor_effective": args.replicas_min if args.ha_mode == "replica" else 1,
        "normal_replicas": primary_fleet["normal_replicas"],
        "normal_gpus": primary_fleet["normal_gpus"],
        "normal_nodes": primary_fleet["normal_nodes"],
        "failure_capacity": primary_fleet["failure_capacity"],
        "replicas": primary_fleet["replicas"], "gpus": primary_fleet["gpus"],
        "nodes": primary_fleet["nodes"], "binding_constraint": primary_fleet["binding"],
        "concurrent_per_replica_final": primary_fleet["final_batch"],
        "required_items_per_s": primary_fleet.get("required_items_per_s"),
        "planned_items_per_s": primary_fleet.get("planned_items_per_s"),
        "required_prefill_tok_s": primary_fleet.get("required_prefill_tok_s"),
        "required_decode_tok_s": primary_fleet.get("required_decode_tok_s"),
        "planned_prefill_tok_s": primary_fleet.get("planned_prefill_tok_s"),
        "planned_decode_tok_s": primary_fleet.get("planned_decode_tok_s"),
        "achievable_items_per_s": primary_fleet.get("achievable_items_per_s"),
        "achievable_prefill_tok_s": primary_fleet.get("achievable_prefill_tok_s"),
        "achievable_decode_tok_s": primary_fleet.get("achievable_decode_tok_s"),
        "hours_to_finish": primary_fleet.get("hours_to_finish"),
        "status": ("infeasible" if primary_fleet["infeasible"] else
                   "analytic batch throughput planning estimate" if workload.get("batch_mode") else
                   "analytic planning estimate; decode SLO unattainable and excluded"
                   if slo_mark else "analytic planning estimate"),
        "slo_target_attainable": (None if workload.get("batch_mode") else not bool(slo_mark)),
        "infeasible_reasons": primary_fleet["infeasible"], "tp_attempts": attempts,
        "sensitivity": sensitivity,
        "recommended_vllm_args": vllm_args,
        "kv_fp8_hint": kv_fp8_hint,
        "compatibility_warnings": _precision_compatibility_warnings(gpu, weight_precision),
        "assumption_status": "UNVERIFIED throughput factors; benchmark before purchase",
    })
    if args.explain and workload.get("batch_mode"):
        point["explain"] = [
            "served batch context = %d tokens (%s)" %
            (workload["context"], workload["context_default_basis"]),
            "required items/s = %d/(%.6g*3600) = %.6g" %
            (workload["items"], workload["deadline_hours"],
             primary_fleet["required_items_per_s"]),
            "required prefill/decode = %.6g/%.6g tok/s before %.3f throughput headroom" %
            (primary_fleet["required_prefill_tok_s"],
             primary_fleet["required_decode_tok_s"], args.headroom),
            "batch %d uses %.6g prefill tok/s and %.6g decode tok/s raw replica capacity" %
            (point["batch_size"], point["batch_prefill_tok_s_per_replica"],
             point["batch_decode_tok_s_per_replica"]),
            "shared capacity = target_util %.3f/(prefill service %.6g + decode service %.6g) = %.6g items/s/replica" %
            (args.target_util, point["batch_prefill_service_s_per_item"],
             point["batch_decode_service_s_per_item"],
             point["batch_items_per_s_per_replica"]),
            "replicas = ceil(planned %.6g items/s / %.6g items/s/replica), then apply HA mode %s = %d" %
            (primary_fleet["planned_items_per_s"], point["batch_items_per_s_per_replica"],
             args.ha_mode, primary_fleet["replicas"]),
        ]
    elif args.explain:
        point["explain"] = [
            "weights = %.6gB params * %.6g bytes = %.6g GB" %
            (model.params_total_b, precision_bytes(weight_precision), point["weights_gb"]),
            point["kv_formula"] + " = %.6g GB logical/request" % point["kv_gb_per_request_logical"],
            "rank KV pool = %.6g*%.3f - %.6g weights - %.6g framework = %.6g GB" %
            (_number(gpu["memory_gb"]), args.gpu_mem_util, point["weights_gb_per_rank"],
             args.framework_overhead_gb, point["usable_kv_pool_gb_per_rank"]),
            "memory users/replica = floor(rank KV pool / rank KV request) = %d" % cap_memory,
            "max context %d sizes memory; average active context %.6g sizes decode KV reads" %
            (workload["context"], workload["avg_context"]),
            "decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=%.3f and MFU_decode=%.3f are UNVERIFIED planning defaults" %
            (args.decode_mbu, args.decode_mfu),
            "prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)",
            "steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=%.3f" % args.target_util,
            "chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)",
            "TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation",
            "prefix hit %.3f affects prefill compute only, not active KV memory" % workload["prefix_hit"],
            "planned concurrency = ceil(%d*(1+%.3f)) = %d" %
            (workload["concurrent"], args.headroom, plan_concurrent),
            "normal replicas = max(memory=%s, decode=%s, prefill=%s, replica floor=%d) = %s" %
            (primary_fleet["replicas_memory"], primary_fleet["replicas_decode"],
             primary_fleet["replicas_prefill"],
             args.replicas_min if args.ha_mode == "replica" else 1,
             primary_fleet["normal_replicas"]),
        ]
        if args.ha_mode == "node":
            point["explain"].append(
                "node HA adds one node's replica capacity: normal %d replicas/%d GPUs, deployed %d/%d" %
                (primary_fleet["normal_replicas"], primary_fleet["normal_gpus"],
                 primary_fleet["replicas"], primary_fleet["gpus"]))
        if str(args.tp) == "auto":
            point["explain"].append(
                "auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)")
        if point["decode_min_step_floor_binds"] or point["single_stream_min_step_floor_binds"]:
            point["explain"].append(
                "A: UNVERIFIED %.6g ms scheduler/kernel-launch floor binds the decode step" %
                args.min_step_ms)
        if slo_mark:
            point["explain"].append(slo_mark)
    return point


def calculate_fit(args: argparse.Namespace, model: ModelSpec, gpu: Dict[str, Any],
                  gpu_catalog_source: str) -> Dict[str, Any]:
    workload = _workload(args)
    weight_precision = args.weight_precision or model.native_precision
    gpn = args.gpus_per_node or _integer(gpu.get("gpus_per_node_default"), 8)
    options: List[Dict[str, Any]] = []
    for tp in (1, 2, 4, 8):
        if tp > min(args.gpus, gpn):
            continue
        point = _inference_point(model, gpu, workload, weight_precision, args.kv_precision,
                                 tp, args.pp, args)
        replicas_existing = args.gpus // (tp * args.pp)
        options.append({
            "tp": tp, "pp": args.pp, "fits": point["memory_fits_one_request"],
            "replicas_on_existing_gpus": replicas_existing,
            "max_concurrent_memory_per_replica": point["users_per_replica_memory"],
            "slo_breaks_above_concurrency_per_replica": point["users_per_replica_slo"],
            "max_concurrent_memory_total": point["users_per_replica_memory"] * replicas_existing,
            "max_concurrent_slo_total": point["users_per_replica_slo"] * replicas_existing,
            "single_stream_tok_s_per_user": point["single_stream_tok_s_per_user"],
            "slo_unattainable_reason": point["slo_unattainable_reason"],
            "modeled_ttft_s_at_slo_capacity": point["modeled_ttft_s_at_batch"],
            "saturates_first": point["binding_constraint"],
        })
    feasible = [x for x in options if x["fits"]]
    requested = str(args.tp)
    if requested == "auto":
        selected = feasible[0] if feasible else None
    else:
        selected = next((x for x in feasible if x["tp"] == int(requested)), None)
    if selected:
        saturation_reasons = {
            "memory": "KV memory capacity is the first limit as concurrency grows.",
            "decode": "Per-user decode throughput reaches its SLO limit before memory or prefill capacity.",
            "prefill": "Prefill utilization or TTFT reaches its limit before memory or decode capacity.",
        }
        saturation_reason = saturation_reasons.get(
            selected["saturates_first"], "The selected layout reaches its modeled SLO capacity first.")
        recommended_args = _recommended_vllm_args(
            workload, selected["tp"], args.gpu_mem_util, args.kv_precision,
            selected["slo_breaks_above_concurrency_per_replica"], gpu)
    else:
        saturation_reason = "No allowed TP layout fits one maximum-context request on the existing GPUs."
        recommended_args = None
    result: Dict[str, Any] = {
        "command": "fit", "model": model.name, "gpu": gpu["key"],
        "gpu_catalog_source": gpu_catalog_source, "existing_gpus": args.gpus,
        "gpus_per_node": gpn, "context": workload["context"],
        "max_memory_context": workload["context"],
        "average_active_context": workload["avg_context"],
        "feasible_tp_options": [x["tp"] for x in feasible], "tp_options": options,
        "selected": selected, "what_saturates_first": selected["saturates_first"] if selected else "memory fit",
        "what_saturates_first_reason": saturation_reason,
        "recommended_vllm_args": recommended_args,
        "compatibility_warnings": _precision_compatibility_warnings(gpu, weight_precision),
        "status": "fits" if selected else "does not fit",
    }
    if args.explain:
        result["explain"] = [
            "Each TP option is restricted to min(existing GPUs, GPUs/node).",
            "For each option, per-rank weights + one context-sized request must fit VRAM*gpu_mem_util.",
            "SLO break concurrency is min(memory, decode-SLO, prefill-SLO users/replica).",
        ]
    return result


def finetune_bytes_per_param(method: str = "full", optimizer: str = "adamw") -> float:
    """Persistent trainable state bytes/parameter for the selected trainable set.

    The implementation brief's required ~16 B full-FT test uses BF16 weights and
    gradients, FP32 master weights, and two FP32 Adam moments: 2+2+4+8=16.
    This is within the report's documented 16-18 B range; FP32 gradients are 18.
    """
    if method not in ("full", "lora", "qlora"):
        raise CalculatorError("unknown fine-tuning method: %s" % method)
    if optimizer == "adamw":
        return 16.0
    if optimizer == "adamw8bit":
        return 10.0  # UNVERIFIED planning payload: 2+2+4+2; measure metadata/paging.
    raise CalculatorError("unknown optimizer: %s" % optimizer)


def _adapter_params(model: ModelSpec, rank: int) -> Tuple[float, str]:
    h, inter, layers = model.hidden_size, model.intermediate_size, model.layers
    if h and inter and layers:
        q_out = model.attention_heads * model.head_dim if model.attention_heads and model.head_dim else h
        kv_out = model.kv_heads * model.head_dim if model.kv_heads and model.head_dim else h
        per_layer = rank * ((h + q_out) + 2 * (h + kv_out) + (q_out + h) + 3 * (h + inter))
        return float(per_layer * layers), "exact q/k/v/o + gate/up/down dimensions from profile"
    return model.params_total_b * GB * 0.005, "UNVERIFIED fallback: adapters=0.5% of base parameters"


def _activation_bytes(model: ModelSpec, seq_len: int, batch: int,
                      grad_checkpointing: bool,
                      flash_attention: bool = True) -> Tuple[float, str]:
    h = model.hidden_size or (model.attention_heads * model.head_dim) or (model.kv_heads * model.head_dim)
    heads = model.attention_heads or model.kv_heads
    if not (h and heads and model.layers):
        raise CalculatorError("fine-tuning activation math needs hidden size, attention heads, and layers")
    if grad_checkpointing:
        return float(2 * seq_len * batch * h * model.layers), "2*s*b*h*L checkpoint floor"
    if flash_attention:
        value = model.layers * seq_len * batch * h * 34
        return float(value), "FlashAttention linear-in-sequence no-checkpoint estimate: 34*L*s*b*h"
    value = model.layers * seq_len * batch * h * (34 + 5 * heads * seq_len / float(h))
    return float(value), "pre-FlashAttention no-checkpoint activation estimate"


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def calculate_finetune(args: argparse.Namespace, model: ModelSpec, gpu: Dict[str, Any],
                       gpu_catalog_source: str) -> Dict[str, Any]:
    _validate_factors(args)
    budget = _number(gpu["memory_gb"]) * GB * args.gpu_mem_util
    train_state_bpp = finetune_bytes_per_param(args.method, args.optimizer)
    adapter_params = 0.0
    adapter_basis = "not applicable"
    if args.method == "full":
        persistent = model.params_total_b * GB * train_state_bpp
        base_checkpoint = model.params_total_b * GB * 2.0
        trainable_params = model.params_total_b * GB
    else:
        adapter_params, adapter_basis = _adapter_params(model, args.lora_rank)
        if args.method == "qlora":
            base_checkpoint = model.params_total_b * GB * (4.127 / 8.0)
        else:
            precision = args.weight_precision or "bf16"
            base_checkpoint = model.params_total_b * GB * precision_bytes(precision)
        persistent = base_checkpoint + adapter_params * train_state_bpp
        trainable_params = adapter_params
    framework = args.framework_overhead_gb * GB

    def training_plan(checkpointing: bool) -> Dict[str, Any]:
        requested_activation, basis = _activation_bytes(
            model, args.seq_len, args.batch_per_gpu, checkpointing, args.flash_attention)
        effective_seq = args.seq_len
        activation = requested_activation
        adjustment = None
        if activation > budget:
            reason = (
                "activation %.6g GB > budget %.6g GB at micro-batch %d / seq %d — "
                "reduce seq-len, enable checkpointing, or use a larger-memory GPU"
                % (activation / GB, budget / GB, args.batch_per_gpu, args.seq_len))
            return {
                "enabled": checkpointing,
                "requested_activation_gb_per_gpu": requested_activation / GB,
                "activation_gb_per_gpu": activation / GB,
                "activation_basis": basis,
                "effective_seq_len_per_step": effective_seq,
                "sequence_adjustment_note": None,
                "minimum_gpus": None, "recommended_gpus": None,
                "memory_gb_per_gpu_at_minimum": None,
                "fits_single_gpu": False, "infeasible_reason": reason,
            }
        available_for_sharded = max(1.0, budget - activation - framework)
        minimum = max(1, int(math.ceil(persistent / available_for_sharded)))
        recommended = _next_power_of_two(minimum)
        if args.method == "full" and model.params_total_b > 13:
            recommended = max(2, recommended)
        per_gpu = persistent / minimum + activation + framework
        return {
            "enabled": checkpointing,
            "requested_activation_gb_per_gpu": requested_activation / GB,
            "activation_gb_per_gpu": activation / GB,
            "activation_basis": basis,
            "effective_seq_len_per_step": effective_seq,
            "sequence_adjustment_note": adjustment,
            "minimum_gpus": minimum, "recommended_gpus": recommended,
            "memory_gb_per_gpu_at_minimum": per_gpu / GB,
            "fits_single_gpu": (persistent + requested_activation + framework <= budget),
            "infeasible_reason": None,
        }

    with_checkpointing = training_plan(True)
    without_checkpointing = training_plan(False)
    selected = with_checkpointing if args.grad_checkpointing else without_checkpointing
    activation = selected["activation_gb_per_gpu"] * GB
    activation_basis = selected["activation_basis"]
    minimum = selected["minimum_gpus"]
    recommended = selected["recommended_gpus"]
    per_gpu = (selected["memory_gb_per_gpu_at_minimum"] * GB
               if selected["memory_gb_per_gpu_at_minimum"] is not None else None)
    peak = _number(gpu.get("fp16_dense_tflops"), 0)
    flops_multiplier = 6.0 if args.method == "full" else 4.0
    flops_per_token = flops_multiplier * model.params_total_b * GB
    tokens_s_per_gpu = peak * 1e12 * args.training_mfu / flops_per_token if flops_per_token else 0
    total_tokens = args.tokens * args.epochs
    wall_hours = (total_tokens / (tokens_s_per_gpu * recommended) / 3600.0
                  if tokens_s_per_gpu and recommended else None)
    checkpoint = (model.params_total_b * GB * 2.0 if args.method == "full" else adapter_params * 2.0)
    result: Dict[str, Any] = {
        "command": "finetune", "model": model.name, "model_source": model.source,
        "gpu": gpu["key"], "gpu_catalog_source": gpu_catalog_source,
        "method": args.method, "optimizer": args.optimizer,
        "compatibility_warnings": _precision_compatibility_warnings(
            gpu, args.weight_precision or model.native_precision),
        "state_bytes_per_trainable_param": train_state_bpp,
        "base_checkpoint_gb": base_checkpoint / GB,
        "adapter_params": int(adapter_params), "adapter_basis": adapter_basis,
        "trainable_params": int(trainable_params),
        "persistent_state_gb_total": persistent / GB,
        "activation_gb_per_gpu": activation / GB, "activation_basis": activation_basis,
        "activation_gb_per_gpu_with_grad_checkpointing": with_checkpointing["requested_activation_gb_per_gpu"],
        "activation_gb_per_gpu_without_grad_checkpointing": without_checkpointing["requested_activation_gb_per_gpu"],
        "grad_checkpointing": bool(args.grad_checkpointing),
        "grad_checkpointing_comparison": {
            "with": with_checkpointing, "without": without_checkpointing,
        },
        "flash_attention": bool(args.flash_attention),
        "requested_seq_len": args.seq_len,
        "effective_seq_len_per_step": selected["effective_seq_len_per_step"],
        "micro_batch": args.batch_per_gpu,
        "sequence_adjustment_note": selected["sequence_adjustment_note"],
        "gpu_memory_budget_gb": budget / GB,
        "minimum_gpus": minimum,
        "minimum_gpus_fsdp_zero3": minimum, "recommended_gpus": recommended,
        "memory_gb_per_gpu_at_minimum": per_gpu / GB if per_gpu is not None else None,
        "fits_single_gpu": selected["fits_single_gpu"],
        "infeasible_reason": selected["infeasible_reason"],
        "qlora_4bit_base_size_gb": base_checkpoint / GB if args.method == "qlora" else None,
        "training_mfu": args.training_mfu, "training_flops_per_token": flops_per_token,
        "estimated_tokens_s_per_gpu": tokens_s_per_gpu,
        "dataset_tokens_all_epochs": total_tokens, "estimated_wall_clock_hours": wall_hours,
        "checkpoint_size_gb": checkpoint / GB,
        "host_ram_note": "A: stage at least 2x base checkpoint plus dataloader/runtime; measure trainer peak.",
        "storage_note": "A: reserve base checkpoint plus at least three output/checkpoint generations.",
        "status": ("infeasible" if selected["infeasible_reason"] else
                   "analytic lower bound; activation/kernel/collective peaks require profiling"),
    }
    if args.explain:
        result["explain"] = [
            "persistent state = %.6g GB" % (persistent / GB),
            "activation = %s = %.6g GB/rank" % (activation_basis, activation / GB),
        ]
        if selected["infeasible_reason"]:
            result["explain"].append(selected["infeasible_reason"])
        else:
            result["explain"].extend([
                "min N solves persistent/N + activation + framework <= %.6g GB" % (budget / GB),
                "recommended GPUs = next power of two >= %d%s" %
                (minimum, "; full FT >13B also requires at least 2" if args.method == "full" and model.params_total_b > 13 else ""),
                "time = tokens*epochs/(N*per-GPU tokens/s); %gP FLOPs/token approximation" % flops_multiplier,
            ])
    return result


def calculate_embed(args: argparse.Namespace, model: ModelSpec, gpu: Dict[str, Any],
                    gpu_catalog_source: str) -> Dict[str, Any]:
    if args.avg_tokens <= 0:
        raise CalculatorError("--avg-tokens must be positive")
    # Report section 6: Granite 311M = 1,828 docs/s on one H100 at batch 1024,
    # seq 512.  Scaling by params, tokens, and dense FLOPs is UNVERIFIED.
    base_rate = 1828.0
    rate = base_rate * (0.311 / model.params_total_b) * (512.0 / args.avg_tokens)
    rate *= _number(gpu.get("fp16_dense_tflops"), 0) / 989.5
    ingestion_required = None
    ingestion_gpus = 0
    if args.chunks:
        if not args.deadline_hours:
            raise CalculatorError("--chunks requires --deadline-hours")
        ingestion_required = args.chunks / (args.deadline_hours * 3600.0)
        ingestion_gpus = int(math.ceil(ingestion_required / rate)) if rate else 0
    query_gpus = int(math.ceil(args.qps / rate)) if args.qps and rate else 0
    required_rate = max(ingestion_required or 0.0, args.qps or 0.0)
    cpu_verdict = ("CPU-only candidate; benchmark required" if required_rate <= 50.0
                   else "GPU recommended by analytic rate; benchmark CPU separately")
    result: Dict[str, Any] = {
        "command": "embed", "model": model.name, "params_b": model.params_total_b,
        "gpu": gpu["key"], "gpu_catalog_source": gpu_catalog_source,
        "avg_tokens": args.avg_tokens, "sequences_s_per_gpu": rate,
        "throughput_basis": ("UNVERIFIED scaling from Granite 311M: 1,828 docs/s on H100, "
                             "batch 1,024, sequence 512; scales inversely with params/tokens and by dense FLOPs"),
        "chunks": args.chunks, "deadline_hours": args.deadline_hours,
        "ingestion_required_sequences_s": ingestion_required,
        "gpus_for_ingestion_deadline": ingestion_gpus,
        "query_qps": args.qps, "gpus_for_query_qps": query_gpus,
        "gpus_required": max(ingestion_gpus, query_gpus),
        "cpu_only_verdict": cpu_verdict,
        "cpu_threshold_basis": "A: 50 seq/s screen, near the cited gte-large CPU benchmark; measure locally.",
    }
    if args.explain:
        result["explain"] = [
            "seq/s = 1828*(0.311/%.6g)*(512/%d)*(%.6g/989.5) = %.6g" %
            (model.params_total_b, args.avg_tokens, _number(gpu.get("fp16_dense_tflops"), 0), rate),
            "ingestion GPUs = ceil(chunks/(deadline*3600)/seq_s_per_gpu)",
            "query GPUs = ceil(qps/seq_s_per_gpu)",
        ]
    return result


def _load_cost_data() -> Optional[Dict[str, Any]]:
    try:
        return _read_json(COST_DEFAULTS_FILE)
    except CalculatorError:
        return None


def _power_estimate(gpu_key: str, gpus: int, onprem: Dict[str, Any],
                    gpu: Optional[Dict[str, Any]] = None) -> Tuple[float, str]:
    rows = onprem.get("node_power_w") or {}
    full_node = {
        "H100-80GB": ("dgx-h100-h200-8gpu", 8),
        "H200-141GB": ("dgx-h100-h200-8gpu", 8),
        "B200-180GB": ("dgx-b200-8gpu", 8),
        "B300-288GB": ("dgx-b300-8gpu", 8),
    }.get(gpu_key)
    if full_node:
        row_key, node_gpus = full_node
        row = rows.get(row_key) or {}
        if row.get("watts") is not None:
            watts = float(row["watts"]) * gpus / node_gpus
            return watts, "references/cost-defaults.json on_prem.node_power_w.%s" % row_key
    tdp_key = {
        "L40S-48GB": "l40s-tdp", "L4-24GB": "l4-tdp",
        "RTX-PRO-6000-96GB": "rtx-pro-6000-tdp", "MI300X-192GB": "mi300x-oam-tdp",
        "GB200": "gb200-tgp",
    }.get(gpu_key)
    tdp_row = (rows.get(tdp_key) or {}) if tdp_key else {}
    tdp = _number(tdp_row.get("watts"), 0)
    if not tdp and gpu:
        tdp = _number(gpu.get("tdp_w"), 0)
    if tdp:
        return (gpus * tdp * 1.30,
                "A: GPU TDP x GPUs x 1.30 host+fans overhead (references/node-and-network.md §1)")
    return 0.0, "node IT power unavailable; supply a measured or quoted value"


def calculate_cost(args: argparse.Namespace) -> Dict[str, Any]:
    data = _load_cost_data()
    if data is None:
        return {"command": "cost", "status": "cost data unavailable"}
    meta = data.get("_meta") or {}
    date = str(meta.get("retrieved") or "UNKNOWN")
    hours = args.hours_per_month if args.hours_per_month is not None else _number(meta.get("hours_per_month"), 730)
    cloud = (data.get("cloud_on_demand_per_gpu_hour") or {}).get(args.gpu, {})
    providers = [args.provider] if args.provider else sorted(cloud)
    discounts = data.get("reserved_discounts") or {}
    d1 = _number((discounts.get("1yr") or {}).get("typical_pct"), 30) / 100.0
    d3 = _number((discounts.get("3yr") or {}).get("typical_pct"), 50) / 100.0
    onprem = data.get("on_prem") or {}
    purchase = ((onprem.get("gpu_purchase_usd") or {}).get(args.gpu) or {})
    purchase_per_gpu = purchase.get("usd")
    purchase_source = "references/cost-defaults.json on_prem.gpu_purchase_usd"
    purchase_note = purchase.get("note") or "purchase price unavailable"
    if purchase_per_gpu is None:
        planning = onprem.get("planning_defaults_usd") or {}
        purchase_per_gpu = (planning.get("per_gpu") or {}).get(args.gpu)
        if purchase_per_gpu is not None:
            purchase_source = str(planning.get("source") or "on_prem.planning_defaults_usd")
            purchase_note = "%s; %s" % (planning.get("status") or "planning-default", purchase_source)
    capex = _number(purchase_per_gpu, 0) * args.gpus
    gpu_catalog, _, _ = load_gpu_catalog()
    gpu_row = dict(gpu_catalog.get(args.gpu) or {})
    gpu_row["key"] = args.gpu
    node_watts, power_source = _power_estimate(args.gpu, args.gpus, onprem, gpu_row)
    pue = _number(onprem.get("pue_default"), 1.54)
    electricity = _number(onprem.get("electricity_usd_per_kwh_default"), 0.0871)
    power_year = node_watts / 1000.0 * pue * 8760.0 * electricity
    tco_year = capex / args.years + power_year if capex else None
    rows: List[Dict[str, Any]] = []
    for provider in providers:
        entry = cloud.get(provider) or {}
        rate = entry.get("usd")
        if rate is None:
            continue
        rate = float(rate)
        od_month = args.gpus * rate * hours * args.utilization
        r1_month = args.gpus * rate * (1.0 - d1) * 730.0
        r3_month = args.gpus * rate * (1.0 - d3) * 730.0
        crossover = (tco_year / (args.gpus * 8760.0 * rate)) if tco_year and args.gpus else None
        rows.append({
            "provider": provider, "usd_per_gpu_hour": rate,
            "instance": entry.get("instance"), "region": entry.get("region"),
            "url": entry.get("url"), "on_demand_monthly_usd": od_month,
            "one_year_reserved_monthly_usd": r1_month,
            "three_year_reserved_monthly_usd": r3_month,
            "crossover_utilization": crossover,
        })
        if args.tok_s is not None:
            rows[-1]["usd_per_1m_tokens"] = (
                args.gpus * rate * 1e6 / (args.tok_s * 3600.0 * args.serve_util))
    api_cost_day = None
    self_host_cost_day = None
    payback_days = None
    payback_verdict = None
    api_price_row = None
    if args.api_price:
        api_price_row = (data.get("api_prices_per_1m_tokens") or {}).get(args.api_price)
        if not api_price_row:
            raise CalculatorError("unknown --api-price %s; available: %s" % (
                args.api_price, ", ".join(sorted(data.get("api_prices_per_1m_tokens") or {}))))
        if args.tokens_in_per_day is None or args.tokens_out_per_day is None:
            raise CalculatorError("--api-price requires --tokens-in-per-day and --tokens-out-per-day")
        api_cost_day = (args.tokens_in_per_day / 1e6 * _number(api_price_row.get("input"), 0) +
                        args.tokens_out_per_day / 1e6 * _number(api_price_row.get("output"), 0))
        if tco_year:
            self_host_cost_day = tco_year / 365.0
        elif rows:
            self_host_cost_day = args.gpus * rows[0]["usd_per_gpu_hour"] * 24.0
        if self_host_cost_day is not None:
            daily_savings = api_cost_day - self_host_cost_day
            if capex and daily_savings > 0:
                payback_days = capex / daily_savings
                payback_verdict = "self-hosting payback under the selected planning inputs"
            else:
                payback_verdict = "API cheaper or no positive capex payback under the selected inputs"
    result: Dict[str, Any] = {
        "command": "cost", "status": "indicative, %s" % date, "retrieved": date,
        "gpu": args.gpu, "gpus": args.gpus, "hours_per_month": hours,
        "on_demand_uptime_fraction": args.utilization, "cloud": rows,
        "reserved_discount_1yr": d1, "reserved_discount_3yr": d3,
        "on_prem_years": args.years, "on_prem_gpu_capex_usd": capex if capex else None,
        "on_prem_gpu_purchase_usd_each": purchase_per_gpu,
        "on_prem_gpu_purchase_source": purchase_source if purchase_per_gpu is not None else None,
        "node_it_power_w": node_watts if node_watts else None,
        "node_it_power_source": power_source,
        "on_prem_power_usd_per_year": power_year if node_watts else None,
        "on_prem_tco_usd_per_year": tco_year,
        "on_prem_monthly_usd": tco_year / 12.0 if tco_year else None,
        "on_prem_usd_per_gpu_hour_at_utilization": (
            tco_year / (args.gpus * 8760.0 * args.utilization)
            if tco_year and args.gpus and args.utilization else None),
        "on_prem_note": purchase_note +
                          "; excludes host not represented in GPU price, support, colo, ops, software.",
        "tok_s": args.tok_s, "serve_util": args.serve_util,
        "usd_per_1m_tokens": (rows[0].get("usd_per_1m_tokens")
                              if len(rows) == 1 and args.tok_s is not None else None),
        "on_prem_usd_per_1m_tokens": (
            (tco_year / 8760.0) * 1e6 / (args.tok_s * 3600.0 * args.serve_util)
            if tco_year and args.tok_s is not None else None),
        "api_price": args.api_price,
        "api_input_usd_per_1m": api_price_row.get("input") if api_price_row else None,
        "api_output_usd_per_1m": api_price_row.get("output") if api_price_row else None,
        "api_price_url": api_price_row.get("url") if api_price_row else None,
        "tokens_in_per_day": args.tokens_in_per_day,
        "tokens_out_per_day": args.tokens_out_per_day,
        "api_cost_per_day": api_cost_day, "self_host_cost_per_day": self_host_cost_day,
        "payback_days": payback_days, "payback_verdict": payback_verdict,
        "openshift_subscription": "quote field",
    }
    if args.provider and not rows:
        result["status_detail"] = "no priced row for provider %s" % args.provider
    if any((row["one_year_reserved_monthly_usd"] > row["on_demand_monthly_usd"] or
            row["three_year_reserved_monthly_usd"] > row["on_demand_monthly_usd"])
           for row in rows):
        result["reserved_cost_note"] = (
            "Reserved monthly can exceed on-demand monthly here because reserved capacity bills 24/7."
        )
    if args.explain:
        result["explain"] = [
            "OD monthly = GPUs*rate*hours_per_month*uptime_fraction.",
            "Reserved monthly = GPUs*OD_rate*(1-discount)*730; bills 24/7.",
            "On-prem annual = GPU capex/years + facility kW*8760*electricity; quote fields default zero.",
            "Crossover u = on-prem annual/(GPUs*8760*cloud rate).",
            "$ per 1M = system hourly cost*1e6/(tok_s*3600*serve_util).",
            "API/day = input_M*p_in + output_M*p_out; self-host/day = TCO_year/365 (else OD GPU rate*24).",
        ]
    return result


def calculate_host(args: argparse.Namespace, gpu: Dict[str, Any],
                   gpu_catalog_source: str) -> Dict[str, Any]:
    if args.gpus <= 0:
        raise CalculatorError("--gpus must be positive")
    if args.largest_model_gb is not None and args.largest_model_gb <= 0:
        raise CalculatorError("--largest-model-gb must be positive")
    catalog_gpn = _integer(gpu.get("gpus_per_node_default"), 8)
    minimum_nodes = int(math.ceil(float(args.gpus) / catalog_gpn))
    nodes = args.nodes if args.nodes is not None else minimum_nodes
    if nodes <= 0 or nodes < minimum_nodes:
        raise CalculatorError("--nodes must be positive and provide at least the catalog GPU slots")
    gpus_per_node = int(math.ceil(float(args.gpus) / nodes))
    multi_node = (args.multi_node == "yes" if args.multi_node is not None else nodes > 1)
    memory_gb = _number(gpu.get("memory_gb"), 0)

    ram_per_node = 2.0 * memory_gb * gpus_per_node
    cpu_floor_per_node = 6 * gpus_per_node
    cpu_target_low_per_node = 12 * gpus_per_node
    cpu_target_high_per_node = 16 * gpus_per_node
    artifact_floor_tb = (2.0 * args.largest_model_gb / 1000.0
                         if args.largest_model_gb is not None else 0.0)
    nvme_platform_floor_tb = 4.0 if gpus_per_node >= 8 else max(1.0, 4.0 * gpus_per_node / 8.0)
    nvme_platform_target_tb = 8.0 if gpus_per_node >= 8 else max(2.0, 8.0 * gpus_per_node / 8.0)
    nvme_min_per_node = max(artifact_floor_tb, nvme_platform_floor_tb)
    nvme_target_per_node = max(nvme_min_per_node, nvme_platform_target_tb)

    cost_data = _load_cost_data() or {}
    onprem = cost_data.get("on_prem") or {}
    power_per_node, power_basis = _power_estimate(
        gpu["key"], gpus_per_node, onprem, gpu)
    if multi_node:
        nics_per_node = gpus_per_node
        nic_speed = 400
        network_basis = (
            "references/node-and-network.md §3: multi-node TP/PP/P-D/training uses one 400 Gb/s RDMA NIC per GPU")
    else:
        nics_per_node = 2
        nic_speed = 100
        network_basis = (
            "references/node-and-network.md §3: single-node replicas need at least two 100 GbE front-end/storage links")

    return {
        "command": "host", "gpu": gpu["key"], "gpu_catalog_source": gpu_catalog_source,
        "gpus": args.gpus, "nodes": nodes, "gpus_per_node": gpus_per_node,
        "largest_model_gb": args.largest_model_gb,
        "multi_node": multi_node,
        "host_ram_gb": {
            "per_node_minimum": ram_per_node, "cluster_minimum": ram_per_node * nodes,
            "basis": "references/node-and-network.md §1: host RAM >=2x total GPU memory",
        },
        "cpu_physical_cores": {
            "per_node_floor": cpu_floor_per_node,
            "per_node_target_low": cpu_target_low_per_node,
            "per_node_target_high": cpu_target_high_per_node,
            "cluster_floor": cpu_floor_per_node * nodes,
            "cluster_target_low": cpu_target_low_per_node * nodes,
            "cluster_target_high": cpu_target_high_per_node * nodes,
            "basis": "references/node-and-network.md §1: floor 6 and target 12-16 physical cores/GPU",
        },
        "local_nvme_tb": {
            "per_node_minimum": nvme_min_per_node,
            "per_node_target": nvme_target_per_node,
            "cluster_minimum": nvme_min_per_node * nodes,
            "cluster_target": nvme_target_per_node * nodes,
            "basis": ("references/node-and-network.md §1: >=2x largest model artifact; "
                      "4-8 TB usable on an 8-GPU node"),
        },
        "network": {
            "nics_per_node": nics_per_node, "nics_cluster": nics_per_node * nodes,
            "gbps_per_nic": nic_speed, "rdma_required": multi_node,
            "basis": network_basis,
        },
        "node_it_power_w": {
            "per_node": power_per_node if power_per_node else None,
            "cluster": power_per_node * nodes if power_per_node else None,
            "basis": power_basis,
        },
    }


def calculate_gpus(args: argparse.Namespace, catalog: Dict[str, Dict[str, Any]],
                   catalog_source: str) -> Dict[str, Any]:
    rows = []
    for key in sorted(catalog):
        row = catalog[key]
        rows.append({
            "key": key, "memory_gb": row.get("memory_gb"),
            "mem_bw_tbps": row.get("mem_bw_tbps"),
            "fp16_dense_tflops": row.get("fp16_dense_tflops"),
            "fp8_dense_tflops": row.get("fp8_dense_tflops"),
            "fp4_dense_tflops": row.get("fp4_dense_tflops"),
            "nvlink_gbps": row.get("nvlink_gbps"), "form_factor": row.get("form_factor"),
            "source": row.get("source"),
        })
    result: Dict[str, Any] = {"command": "gpus", "catalog_source": catalog_source, "gpus": rows}
    if args.explain:
        result["explain"] = ["Dense compute peaks are used; sparse vendor peaks are not treated as dense."]
    return result


def _display_value(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if math.isinf(value):
            return "infinite"
        return "%.6g" % value
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _flatten(data: Any, prefix: str = "") -> Iterable[Tuple[str, Any]]:
    if isinstance(data, dict):
        for key, value in data.items():
            name = "%s.%s" % (prefix, key) if prefix else str(key)
            if isinstance(value, dict):
                yield from _flatten(value, name)
            elif isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
                for index, item in enumerate(value):
                    yield from _flatten(item, "%s[%d]" % (name, index))
            else:
                yield name, value
    else:
        yield prefix or "value", data


def _render_inference_md(result: Dict[str, Any]) -> str:
    rows = result.get("comparisons") if result.get("command") == "inference-comparison" else [result]
    if rows and all(row.get("batch_mode") for row in rows):
        lines = [
            "| GPU | TP | Batch | Required/achievable items/s | Required/achievable prefill tok/s | Required/achievable decode tok/s | Binding | Replicas | GPUs | Hours |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        for row in rows:
            values = [
                row.get("gpu"), row.get("tp"), row.get("batch_size"),
                "%.6g / %.6g" % (row.get("required_items_per_s", 0),
                                  row.get("achievable_items_per_s", 0)),
                "%.6g / %.6g" % (row.get("required_prefill_tok_s", 0),
                                  row.get("achievable_prefill_tok_s", 0)),
                "%.6g / %.6g" % (row.get("required_decode_tok_s", 0),
                                  row.get("achievable_decode_tok_s", 0)),
                row.get("binding_constraint"), row.get("replicas"), row.get("gpus"),
                row.get("hours_to_finish"),
            ]
            shown = [_display_value(value).replace("|", "\\|") for value in values]
            lines.append("| %s |" % " | ".join(shown))
    else:
        lines = [
            "| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            values = [
                row.get("gpu"), row.get("tp"), row.get("weights_gb"),
                row.get("kv_gb_per_request_physical_replica"),
                row.get("users_per_replica_memory"), row.get("users_per_replica_slo"),
                row.get("binding_constraint"), row.get("replicas"), row.get("gpus"),
                row.get("nodes"), row.get("decode_tok_s_per_user_at_batch"),
                row.get("modeled_ttft_s_at_batch"),
            ]
            shown = [_display_value(value).replace("|", "\\|") for value in values]
            lines.append("| %s |" % " | ".join(shown))
    explanations: List[str] = []
    for row in rows:
        for item in row.get("explain") or []:
            prefix = "%s: " % row.get("gpu") if len(rows) > 1 else ""
            explanations.append("- %s%s" % (prefix, str(item)))
    if explanations:
        lines.extend(["", "Explain:", ""] + explanations)
    return "\n".join(lines)


def render(result: Dict[str, Any], output_format: str) -> str:
    if output_format == "json":
        return json.dumps(result, indent=2, sort_keys=True)
    if output_format == "md":
        if result.get("command") in ("inference", "inference-comparison"):
            return _render_inference_md(result)
        lines = ["| Metric | Value |", "|---|---:|"]
        for key, value in _flatten(result):
            shown = _display_value(value).replace("|", "\\|").replace("\n", " ")
            lines.append("| `%s` | %s |" % (key, shown))
        return "\n".join(lines)
    lines = ["sizing calculator: %s" % result.get("command", "result")]
    for key, value in _flatten(result):
        lines.append("%s: %s" % (key, _display_value(value)))
    return "\n".join(lines)


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=("text", "json", "md"), default="text",
                        help="Output as readable text, deterministic JSON, or a Markdown table.")
    parser.add_argument("--explain", action="store_true",
                        help="Include equations with the selected values substituted.")


def _add_model_args(parser: argparse.ArgumentParser, architecture: bool = True) -> None:
    parser.add_argument("--model", help="Hugging Face id; use model catalog first, then hf_lookup.py.")
    parser.add_argument("--profile", help="Saved JSON output from `hf_lookup.py inspect`.")
    parser.add_argument("--params-b", type=float, help="Manual total parameters in billions.")
    parser.add_argument("--active-params-b", type=float, help="Manual active parameters/token in billions.")
    parser.add_argument("--model-name", help="Label for a manual model.")
    if architecture:
        parser.add_argument("--layers", type=int, help="Manual hidden-layer count.")
        parser.add_argument("--attention-heads", type=int, help="Manual query-head count.")
        parser.add_argument("--kv-heads", type=int, help="Manual KV-head count.")
        parser.add_argument("--head-dim", type=int, help="Manual attention head dimension.")
        parser.add_argument("--full-layers", type=int, help="Manual full-attention layer count.")
        parser.add_argument("--sliding-layers", type=int, default=0, help="Manual sliding-attention layer count.")
        parser.add_argument("--sliding-window", type=int, default=0, help="Sliding-window retained tokens.")
        parser.add_argument("--mamba-layers", type=int, default=0, help="Mamba/linear recurrent layers.")
        parser.add_argument("--mla-rank", type=int, default=0, help="MLA compressed KV LoRA rank.")
        parser.add_argument("--mla-rope", type=int, default=0, help="MLA RoPE key dimension.")
        parser.add_argument("--hidden-size", type=int, help="Hidden width; required for training activation math.")
        parser.add_argument("--intermediate-size", type=int, help="MLP width; used for exact LoRA count.")
        parser.add_argument("--max-position-embeddings", type=int, help="Manual model context limit.")


def _add_gpu_args(parser: argparse.ArgumentParser, compare: bool = False) -> None:
    parser.add_argument("--gpu", default="H100-80GB", help="GPU catalog key (default H100-80GB).")
    if compare:
        parser.add_argument("--compare-gpus", help="Comma-separated GPU keys for the same workload.")
    parser.add_argument("--gpus-per-node", type=int,
                        help="TP domain/node width; default comes from gpu-catalog.json for the selected GPU.")


def _add_precision_args(parser: argparse.ArgumentParser, include_kv: bool = True) -> None:
    parser.add_argument("--weight-precision", choices=tuple(WEIGHT_BYTES),
                        help="Physical weight payload; default model native quantization, else BF16.")
    if include_kv:
        parser.add_argument("--kv-precision", choices=tuple(KV_BYTES), default="fp16",
                            help="KV cache precision (default fp16).")


def _add_parallel_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tp", choices=("auto", "1", "2", "4", "8"), default="auto",
                        help="Tensor parallel degree; auto minimizes total fleet GPUs across one-request fits (tie: lower TP).")
    parser.add_argument("--pp", type=int, default=1, help="Pipeline parallel degree (default 1).")
    parser.add_argument("--replicas-min", type=int, default=DEFAULT_REPLICAS_MIN,
                        help="Production HA floor (default 2; set 1 for non-HA experiments).")
    parser.add_argument("--ha-mode", choices=("none", "replica", "node"), default=None,
                        help="HA policy: defaults to replica for interactive and none for batch workloads.")
    parser.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM,
                        help="Concurrency reserve added before replica rounding (default 0.20).")
    parser.add_argument("--gpu-mem-util", type=float, default=DEFAULT_GPU_MEM_UTIL,
                        help="Engine memory budget fraction (default 0.90).")


def _add_workload_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--use-case", help="Use-case defaults: %s." % ", ".join(sorted(USE_CASES)))
    parser.add_argument("--concurrent", type=int, help="Peak in-flight model requests.")
    parser.add_argument("--total-users", type=int,
                        help="Derive concurrency with embedded Little's-law use-case defaults.")
    parser.add_argument("--items", type=int,
                        help="Batch item count; use with --deadline-hours and a batch use case.")
    parser.add_argument("--deadline-hours", type=float,
                        help="Batch completion deadline used with --items.")
    parser.add_argument("--residence-s", type=float,
                        help="Batch item residence time override; profile defaults include summarization=45s, classification=2s.")
    parser.add_argument("--batch", type=int,
                        help="Cap the per-replica offline batch; default is the memory-maximum batch.")
    parser.add_argument("--input-tokens", type=int, help="Input tokens/model call.")
    parser.add_argument("--output-tokens", type=int, help="Generated tokens/model call.")
    parser.add_argument("--context", type=int, help="Maximum served resident context; must cover ISL+OSL.")
    parser.add_argument("--avg-context", type=float,
                        help="Average active context used for decode KV reads; default ISL+OSL/2.")
    parser.add_argument("--prefix-hit", type=float,
                        help="Expected prefill token-hit fraction 0..1; does not reduce active KV memory.")
    parser.add_argument("--ttft-slo-s", type=float, help="Time-to-first-token objective in seconds.")
    parser.add_argument("--tpot-slo-ms", type=float, help="Time-per-output-token objective in milliseconds.")
    parser.add_argument("--tok-s-per-user", type=float, help="Minimum decode tokens/s per active user.")


def _add_realism_args(parser: argparse.ArgumentParser, training: bool = False) -> None:
    parser.add_argument("--framework-overhead-gb", type=float, default=DEFAULT_FRAMEWORK_OVERHEAD_GB,
                        help="Profiled extra non-weight memory per rank; default 0 because gpu-mem-util reserves 10%%.")
    if training:
        parser.add_argument("--training-mfu", type=float, default=DEFAULT_TRAIN_MFU,
                            help="UNVERIFIED training MFU planning value (default 0.30).")
    else:
        parser.add_argument("--decode-mbu", type=float, default=DEFAULT_DECODE_MBU,
                            help="UNVERIFIED achieved HBM fraction (default 0.50; sensitivity 0.35/0.65).")
        parser.add_argument("--decode-mfu", type=float, default=DEFAULT_DECODE_MFU,
                            help="UNVERIFIED achieved dense decode FLOP fraction (default 0.40).")
        parser.add_argument("--min-step-ms", type=float, default=DEFAULT_MIN_STEP_MS,
                            help="A: UNVERIFIED scheduler/kernel-launch decode-step floor (default 5 ms).")
        parser.add_argument("--prefill-mfu", type=float, default=DEFAULT_PREFILL_MFU,
                            help="UNVERIFIED achieved dense FLOP fraction (default 0.40).")
        parser.add_argument("--target-util", type=float, default=DEFAULT_CAPACITY_UTIL,
                            help="Steady-state prefill busy-fraction ceiling (default 0.70).")
        parser.add_argument("--moe-routing-overhead", type=float, default=DEFAULT_MOE_ROUTING_OVERHEAD,
                            help="Extra MoE traffic/compute fraction; default 0, override from benchmark.")
        parser.add_argument("--tp-efficiency", type=float,
                            help="Override TP efficiency; defaults 1:1.00, 2:.95, 4:.90, 8:.85.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic AI GPU calculator. All analytic throughput values are UNVERIFIED until benchmarked.",
        epilog="Examples: size.py inference --model meta-llama/Llama-3.3-70B-Instruct --gpu H100-80GB --concurrent 60 --context 16384; size.py gpus --format md",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inference = sub.add_parser("inference", help="Size inference memory, SLO throughput, replicas, GPUs, and nodes.")
    _add_model_args(inference); _add_gpu_args(inference, compare=True); _add_precision_args(inference)
    _add_parallel_args(inference); _add_workload_args(inference); _add_realism_args(inference); _add_output_args(inference)

    fit = sub.add_parser("fit", help="Evaluate TP and SLO capacity on an existing GPU count.")
    _add_model_args(fit); _add_gpu_args(fit); _add_precision_args(fit)
    _add_parallel_args(fit); _add_workload_args(fit); _add_realism_args(fit); _add_output_args(fit)
    fit.add_argument("--gpus", type=int, required=True, help="Existing physical GPU count.")

    tune = sub.add_parser("finetune", help="Size full, LoRA, or QLoRA tuning with FSDP/ZeRO-3.")
    _add_model_args(tune); _add_gpu_args(tune); _add_precision_args(tune, include_kv=False)
    tune.add_argument("--gpu-mem-util", type=float, default=DEFAULT_GPU_MEM_UTIL)
    tune.add_argument("--method", choices=("full", "lora", "qlora"), required=True)
    tune.add_argument("--seq-len", type=int, default=4096)
    tune.add_argument("--batch-per-gpu", "--micro-batch", dest="batch_per_gpu",
                      type=int, default=1, help="Sequences per GPU micro-step (default 1).")
    checkpointing = tune.add_mutually_exclusive_group()
    checkpointing.add_argument("--grad-checkpointing", dest="grad_checkpointing",
                               action="store_true", help="Enable activation checkpointing (default).")
    checkpointing.add_argument("--no-grad-checkpointing", dest="grad_checkpointing",
                               action="store_false", help="Disable activation checkpointing.")
    tune.set_defaults(grad_checkpointing=True, flash_attention=True)
    tune.add_argument("--no-flash-attention", dest="flash_attention", action="store_false",
                      help="Use the legacy pre-FlashAttention sequence-squared activation formula.")
    tune.add_argument("--optimizer", choices=("adamw", "adamw8bit"), default="adamw")
    tune.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    tune.add_argument("--tokens", type=float, required=True, help="Dataset non-padding tokens per epoch.")
    tune.add_argument("--epochs", type=float, default=1.0)
    _add_realism_args(tune, training=True); _add_output_args(tune)

    embed = sub.add_parser("embed", help="Estimate embedding ingestion/query throughput and GPU count.")
    _add_model_args(embed, architecture=False); _add_gpu_args(embed); _add_output_args(embed)
    embed.add_argument("--chunks", type=int, default=0)
    embed.add_argument("--avg-tokens", type=int, default=512)
    embed.add_argument("--deadline-hours", type=float)
    embed.add_argument("--qps", type=float, default=0.0)

    cost = sub.add_parser("cost", help="Calculate dated indicative cloud and on-prem cost from cost-defaults.json.")
    cost.add_argument("--gpu", required=True); cost.add_argument("--gpus", type=int, required=True)
    cost.add_argument("--hours-per-month", type=float)
    cost.add_argument("--provider", help="Provider key; omit to show all priced providers.")
    cost.add_argument("--utilization", type=float, default=1.0, help="OD uptime and owned billed-work fraction.")
    cost.add_argument("--tok-s", type=float, help="Measured system tokens/s for $/1M-token output.")
    cost.add_argument("--serve-util", type=float, default=0.7,
                      help="Batching/service utilization used with --tok-s (default 0.7).")
    cost.add_argument("--api-price", help="Key from cost-defaults.json api_prices_per_1m_tokens.")
    cost.add_argument("--tokens-in-per-day", type=float)
    cost.add_argument("--tokens-out-per-day", type=float)
    cost.add_argument("--years", type=int, choices=(3, 5), default=5)
    _add_output_args(cost)

    host = sub.add_parser("host", help="Size host RAM, CPU, NVMe, NICs, and node IT power for a GPU fleet.")
    host.add_argument("--gpu", required=True, help="GPU catalog key.")
    host.add_argument("--gpus", type=int, required=True, help="Total physical GPUs.")
    host.add_argument("--nodes", type=int, help="Physical host count; default ceil(GPUs/catalog GPUs per node).")
    host.add_argument("--largest-model-gb", type=float,
                      help="Largest model artifact in decimal GB for the 2x local-cache floor.")
    host.add_argument("--multi-node", choices=("yes", "no"),
                      help="Whether the workload spans nodes; default yes when inferred nodes >1.")
    _add_output_args(host)

    gpus = sub.add_parser("gpus", help="List external or built-in GPU catalog rows and dense peaks.")
    _add_output_args(gpus)
    return parser


def _gpu_keys(args: argparse.Namespace) -> List[str]:
    compare = getattr(args, "compare_gpus", None)
    if not compare:
        return [args.gpu]
    keys = [x.strip() for x in compare.split(",") if x.strip()]
    if not keys:
        raise CalculatorError("--compare-gpus must contain at least one key")
    return keys


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "cost":
            if args.gpus <= 0 or not 0 < args.utilization <= 1:
                raise CalculatorError("--gpus must be positive and --utilization must be in (0,1]")
            if not 0 < args.serve_util <= 1 or (args.tok_s is not None and args.tok_s <= 0):
                raise CalculatorError("--serve-util must be in (0,1] and --tok-s must be positive")
            if ((args.tokens_in_per_day is not None or args.tokens_out_per_day is not None) and
                    not args.api_price):
                raise CalculatorError("daily token inputs require --api-price")
            if ((args.tokens_in_per_day is not None and args.tokens_in_per_day < 0) or
                    (args.tokens_out_per_day is not None and args.tokens_out_per_day < 0)):
                raise CalculatorError("daily token inputs cannot be negative")
            result = calculate_cost(args)
        else:
            catalog, catalog_source, fallback = load_gpu_catalog()
            if fallback:
                print("warning: references/gpu-catalog.json not found; using built-in fallback GPU table",
                      file=sys.stderr)
            if args.command == "gpus":
                result = calculate_gpus(args, catalog, catalog_source)
            elif args.command == "host":
                result = calculate_host(args, get_gpu(args.gpu, catalog), catalog_source)
            elif args.command == "embed":
                model = resolve_model(args, allow_architectureless=True)
                gpu = get_gpu(args.gpu, catalog)
                result = calculate_embed(args, model, gpu, catalog_source)
            else:
                model = resolve_model(args)
                if args.command == "inference":
                    results = [calculate_inference(args, model, get_gpu(key, catalog), catalog_source)
                               for key in _gpu_keys(args)]
                    result = results[0] if len(results) == 1 else {
                        "command": "inference-comparison", "model": model.name,
                        "comparisons": results,
                    }
                elif args.command == "fit":
                    if args.gpus <= 0:
                        raise CalculatorError("--gpus must be positive")
                    result = calculate_fit(args, model, get_gpu(args.gpu, catalog), catalog_source)
                elif args.command == "finetune":
                    if args.seq_len <= 0 or args.batch_per_gpu <= 0 or args.tokens <= 0 or args.epochs <= 0:
                        raise CalculatorError("sequence, batch, tokens, and epochs must be positive")
                    result = calculate_finetune(args, model, get_gpu(args.gpu, catalog), catalog_source)
                else:
                    raise CalculatorError("unknown command: %s" % args.command)
        warning_results = result.get("comparisons", [result])
        seen_warnings = set()
        for warning_result in warning_results:
            for warning in warning_result.get("compatibility_warnings") or []:
                if warning not in seen_warnings:
                    print("warning: %s" % warning, file=sys.stderr)
                    seen_warnings.add(warning)
        print(render(result, args.format))
        return 0
    except CalculatorError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
