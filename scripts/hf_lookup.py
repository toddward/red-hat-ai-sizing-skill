#!/usr/bin/env python3
"""
hf_lookup.py — Hugging Face model survey + inspection for the ai-use-case-hardware-mapper skill.

Stdlib only (urllib). Two sub-commands:

  survey   Search huggingface.co for candidate models and print a filterable table / JSON.
           Filters: --task, --search, --author, --license, --origin, --no-gated, --min-params,
           --max-params, --library, --sort, --limit.  Origin comes from references/org-origins.json
           (HF does not expose country of origin); unknown authors are reported as UNKNOWN, never guessed.

  inspect  Fetch one model's metadata + config.json and emit a normalised "model profile" JSON with the
           fields the sizing calculator (size.py) needs: total/active params, attention layout
           (full/sliding layers, kv heads, head_dim, MLA ranks), max context, dtype/quantisation,
           licence, gated flag, origin, MoE info, tool-calling hint.

Examples:
  python3 hf_lookup.py survey --task text-generation --search "coder" --origin US --no-gated --limit 20
  python3 hf_lookup.py survey --author RedHatAI --search "Llama-3.3-70B" --format json
  python3 hf_lookup.py inspect meta-llama/Llama-3.3-70B-Instruct
  python3 hf_lookup.py inspect openai/gpt-oss-120b --format json > profile.json

Auth: set HF_TOKEN (or pass --token) for gated/private repos and higher rate limits.
Exit codes: 0 ok, 2 bad args, 3 network/API error, 4 model not found / gated without token.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

HF_API = "https://huggingface.co/api"
HF_RAW = "https://huggingface.co"
HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINS_FILE = os.path.join(HERE, "..", "references", "org-origins.json")
UA = "ai-use-case-hardware-mapper/1.0 (hf_lookup.py)"


# ----------------------------------------------------------------------------- helpers
def _get(url: str, token: str | None = None, retries: int = 3) -> Any:
    """GET JSON (or text) with small retry/backoff. HTTP errors retain their status code."""
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read().decode("utf-8")
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return body
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                e.close()
                time.sleep(1.5 * (attempt + 1))
                last = e
                continue
            e.close()
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"request failed after retries: {url}: {last}")


def load_origins() -> dict[str, dict[str, str]]:
    try:
        with open(ORIGINS_FILE, encoding="utf-8") as f:
            return json.load(f).get("orgs", {})
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def origin_for(author: str | None, origins: dict[str, dict[str, str]]) -> str:
    if not author:
        return "UNKNOWN"
    author = str(author).strip().split("/", 1)[0]
    row = origins.get(author)
    if isinstance(row, dict):
        return row.get("country", "UNKNOWN")
    # case-insensitive fallback
    for k, v in origins.items():
        if isinstance(v, dict) and k.casefold() == author.casefold():
            return v.get("country", "UNKNOWN")
    return "UNKNOWN"


def license_from(meta: dict[str, Any]) -> str:
    card = meta.get("cardData") or {}
    if not isinstance(card, dict):
        card = {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = ",".join(str(item).strip() for item in lic if isinstance(item, str) and item.strip())
    elif isinstance(lic, str):
        lic = lic.strip()
    else:
        lic = None
    if lic and lic.casefold() == "other" and card.get("license_name"):
        lic = f"other:{card.get('license_name')}"
    if not lic:
        for t in meta.get("tags", []) or []:
            if isinstance(t, str) and t.casefold().startswith("license:"):
                candidate = t.split(":", 1)[1].strip()
                if candidate:
                    lic = candidate
                    break
    return lic or "UNKNOWN"


def params_from(meta: dict[str, Any]) -> float | None:
    """Total parameter count in billions, from safetensors metadata when present."""
    st = meta.get("safetensors") or {}
    total = st.get("total")
    if isinstance(total, (int, float)) and total > 0:
        return round(total / 1e9, 3)
    params = st.get("parameters") or {}
    if isinstance(params, dict) and params:
        s = sum(v for v in params.values() if isinstance(v, (int, float)))
        if s > 0:
            return round(s / 1e9, 3)
    return None


def gated_str(meta: dict[str, Any]) -> str:
    g = meta.get("gated")
    if g is True:
        return "yes"
    if g is False or g is None:
        return "no"
    if isinstance(g, str):
        value = g.strip()
        if value.casefold() in ("", "false", "no", "none"):
            return "no"
        if value.casefold() in ("true", "yes"):
            return "yes"
        return value
    return str(g)


def fmt_int(n: Any) -> str:
    try:
        n = int(n)
    except Exception:
        return "-"
    if n >= 1_000_000:
        return f"{n/1e6:.1f}M"
    if n >= 1_000:
        return f"{n/1e3:.0f}K"
    return str(n)


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("must be an integer") from e
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


# ----------------------------------------------------------------------------- survey
def cmd_survey(a: argparse.Namespace) -> int:
    origins = load_origins()
    q: dict[str, Any] = {"limit": min(max(a.limit * 3, a.limit), 500), "full": "true", "config": "false"}
    if a.search:
        q["search"] = a.search
    if a.author:
        q["author"] = a.author
    if a.task:
        q["pipeline_tag"] = a.task
    if a.library:
        q["library"] = a.library
    filters = []
    if a.license:
        for lic in a.license:
            filters.append(f"license:{lic}")
    if a.filter:
        filters.extend(a.filter)
    if filters:
        q["filter"] = ",".join(filters)
    q["sort"] = a.sort
    q["direction"] = "-1"
    url = f"{HF_API}/models?{urllib.parse.urlencode(q)}"
    try:
        rows = _get(url, a.token)
    except urllib.error.HTTPError as e:
        e.close()
        print(f"HF API error {e.code} for {url}", file=sys.stderr)
        return 3
    if not isinstance(rows, list):
        print("unexpected API response", file=sys.stderr)
        return 3

    out = []
    for m in rows:
        if not isinstance(m, dict):
            continue
        mid = m.get("id") or m.get("modelId")
        author = m.get("author") or (mid.split("/")[0] if mid and "/" in mid else None)
        origin = origin_for(author, origins)
        if a.origin and origin.upper() not in {o.upper() for o in a.origin}:
            continue
        if a.exclude_origin and origin.upper() in {o.upper() for o in a.exclude_origin}:
            continue
        g = gated_str(m)
        if a.no_gated and g != "no":
            continue
        p = params_from(m)
        if a.min_params is not None and (p is None or p < a.min_params):
            continue
        if a.max_params is not None and (p is None or p > a.max_params):
            continue
        if a.exclude_quantized and any(
            tok in (mid or "").lower() for tok in ("gguf", "awq", "gptq", "fp8", "int4", "int8", "w4a16", "w8a8", "nvfp4", "mxfp4", "bnb", "4bit", "8bit", "exl2")
        ):
            continue
        out.append(
            {
                "id": mid,
                "author": author,
                "origin": origin,
                "license": license_from(m),
                "gated": g,
                "params_B": p,
                "pipeline_tag": m.get("pipeline_tag"),
                "library": m.get("library_name"),
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "last_modified": (m.get("lastModified") or "")[:10],
                "tags": [t for t in (m.get("tags") or []) if isinstance(t, str) and not t.startswith(("license:", "region:", "arxiv:", "dataset:", "base_model:"))][:12],
            }
        )
        if len(out) >= a.limit:
            break

    if a.format == "json":
        print(json.dumps({"query_url": url, "count": len(out), "models": out}, indent=2))
        return 0

    print(f"# HF survey — {len(out)} model(s)  [{url}]")
    print(f"{'model id':58} {'origin':7} {'licence':24} {'gated':6} {'params':8} {'downloads':9} {'likes':6} {'updated':10}")
    for r in out:
        print(
            f"{(r['id'] or '')[:58]:58} {r['origin']:7} {str(r['license'])[:24]:24} {r['gated']:6} "
            f"{(str(r['params_B'])+'B') if r['params_B'] else '-':8} {fmt_int(r['downloads']):9} {fmt_int(r['likes']):6} {r['last_modified']:10}"
        )
    if not out:
        print("(no models matched — loosen filters, or the author is not in references/org-origins.json so origin filter excluded it)")
    return 0


# ----------------------------------------------------------------------------- inspect
def _pick_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """VLMs/multimodal models nest the LLM config under text_config (Llama 4, Gemma 4, Mistral 3, ...)."""
    for key in ("text_config", "language_config", "llm_config"):
        nested = cfg.get(key)
        if isinstance(nested, dict) and any(
            nested.get(field) is not None
            for field in ("num_hidden_layers", "n_layer", "num_layers", "layer_types", "layers_block_type", "hybrid_override_pattern")
        ):
            merged = dict(cfg)
            merged.update(nested)
            merged["_nested_from"] = key
            return merged
    return cfg


def _has_arch_config(cfg: Any) -> bool:
    if not isinstance(cfg, dict):
        return False
    c = _pick_text_config(cfg)
    return any(
        c.get(field) is not None
        for field in ("num_hidden_layers", "n_layer", "num_layers", "layer_types", "layers_block_type", "hybrid_override_pattern")
    )


def profile_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalise the architecture fields needed for KV-cache and weight math."""
    c = _pick_text_config(cfg)
    layers = c.get("num_hidden_layers") or c.get("n_layer") or c.get("num_layers")
    heads = c.get("num_attention_heads") or c.get("n_head")
    kv_heads = c.get("num_key_value_heads") or heads
    hidden = c.get("hidden_size") or c.get("n_embd")
    qk_head_dim = (c.get("qk_nope_head_dim") or 0) + (c.get("qk_rope_head_dim") or 0)
    head_dim = c.get("head_dim") or qk_head_dim or c.get("v_head_dim") or (int(hidden / heads) if hidden and heads else None)
    max_ctx = c.get("max_position_embeddings") or c.get("n_positions") or c.get("seq_length")
    sliding = c.get("sliding_window")
    layer_types = c.get("layer_types")  # gemma3 / gpt-oss / granite-4 hybrids: list per layer
    attention_type = None if heads is None else ("MHA" if kv_heads == heads else ("MQA" if kv_heads == 1 else "GQA"))

    n_full = n_sliding = n_attention = n_mamba = None
    if not isinstance(layer_types, list):
        layer_types = c.get("layers_block_type")  # Nemotron-H style: ["mamba","moe","attention",...]
    if isinstance(layer_types, list) and layer_types:
        # These fields are explicit per-block/per-layer layouts; their length is authoritative.
        layers = len(layer_types)
        lt = [str(t).lower() for t in layer_types]
        n_sliding = sum(1 for t in lt if "sliding" in t or "chunked" in t)
        n_mamba = sum(1 for t in lt if "mamba" in t or "linear" in t or "ssm" in t or t == "conv")
        n_attention = sum(1 for t in lt if "attention" in t and "linear" not in t)
        n_full = max(n_attention - n_sliding, 0)
    elif sliding and layers:
        # Mistral-style: all layers sliding; Gemma-2 style: every other layer. Use explicit pattern if present.
        pattern = c.get("sliding_window_pattern") or c.get("_sliding_window_pattern") or c.get("layer_switch")
        if c.get("use_sliding_window") is False:
            n_full, n_sliding = layers, 0
        elif isinstance(pattern, int) and not isinstance(pattern, bool) and pattern > 0:
            # HF's legacy hybrid configs make each pattern-th layer full attention.
            n_full = layers // pattern
            n_sliding = layers - n_full
        else:
            n_full, n_sliding = 0, layers
    # Nemotron-H style hybrid pattern string e.g. "M-M-M*-M-M-M-M*..." (M=mamba, *=attention, -=MLP)
    hop = c.get("hybrid_override_pattern")
    if isinstance(hop, str):
        if layers is None:
            layers = len(hop)
        n_attention = hop.count("*")
        n_mamba = hop.upper().count("M")
        n_full = n_attention
        n_sliding = 0
    # Jamba-style: attn_layer_period / attn_layer_offset
    if c.get("attn_layer_period") and layers:
        n_attention = len([i for i in range(layers) if i % c["attn_layer_period"] == c.get("attn_layer_offset", 0)])
        n_full, n_sliding = n_attention, 0
        n_mamba = layers - n_attention

    # MLA (DeepSeek V2/V3/R1, Kimi K2): compressed KV per token per layer = kv_lora_rank + qk_rope_head_dim
    mla = None
    if c.get("kv_lora_rank") is not None:
        mla = {"kv_lora_rank": c.get("kv_lora_rank"), "qk_rope_head_dim": c.get("qk_rope_head_dim")}

    # MoE
    n_experts = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts") or c.get("moe_num_experts")
    experts_per_tok = (
        c.get("num_experts_per_tok")
        or c.get("experts_per_token")
        or c.get("moe_topk")
        or c.get("num_experts_per_token")
        or c.get("top_k_experts")
    )
    is_moe = isinstance(n_experts, (int, float)) and not isinstance(n_experts, bool) and n_experts > 1

    dtype = c.get("torch_dtype") or c.get("dtype")
    qc = c.get("quantization_config") or c.get("quantization") or {}
    if not isinstance(qc, dict):
        qc = {}
    quant = None
    if qc:
        quant = {
            "method": qc.get("quant_method"),
            "bits": qc.get("bits") or qc.get("weight_bits") or (qc.get("config_groups") or {}).get("group_0", {}).get("weights", {}).get("num_bits"),
            "format": qc.get("format") or qc.get("fmt"),
            "kv_cache_scheme": qc.get("kv_cache_scheme"),
        }
        if qc.get("quant_method") == "mxfp4" or "mxfp4" in json.dumps(qc).lower():
            quant["method"] = "mxfp4"
            quant["bits"] = 4

    # MoE layer count: explicit "moe" entries in layers_block_type (Nemotron-H), else layers minus leading dense
    # layers (DeepSeek first_k_dense_replace), else every layer.
    n_moe_layers = None
    lbt = c.get("layers_block_type")
    if isinstance(lbt, list):
        n_moe_layers = sum(1 for t in lbt if "moe" in str(t).lower()) or None
    if n_moe_layers is None and layers:
        n_moe_layers = layers - int(c.get("first_k_dense_replace") or 0)

    kv_note = None
    mt = str(c.get("model_type") or cfg.get("model_type") or "")
    if c.get("compress_ratios") or c.get("index_topk") or mt in ("deepseek_v4",):
        kv_note = "exotic attention (compressed/sparse KV); the standard KV formula does NOT apply — use vendor memory guidance and mark as UNVERIFIED"
    elif mla:
        kv_note = "MLA: KV per token per layer = (kv_lora_rank + qk_rope_head_dim) * bytes, not 2*kv_heads*head_dim"
    elif n_mamba:
        kv_note = "hybrid Mamba/linear-attention model: only the attention layers hold KV cache; SSM state per sequence is small and roughly constant in context length"

    return {
        "kv_note": kv_note,
        "model_type": c.get("model_type") or cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "nested_text_config": c.get("_nested_from"),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "attention_type": "MLA" if mla else attention_type,
        "mla": mla,
        "layers_full_attention": n_full if n_full is not None else layers,
        "layers_sliding_attention": n_sliding or 0,
        "layers_mamba_or_linear": n_mamba or 0,
        "sliding_window": sliding,
        "max_position_embeddings": max_ctx,
        "rope_scaling": c.get("rope_scaling") or c.get("rope_parameters"),
        "vocab_size": c.get("vocab_size"),
        "intermediate_size": c.get("intermediate_size"),
        "moe_intermediate_size": c.get("moe_intermediate_size"),
        "moe_shared_expert_intermediate_size": c.get("moe_shared_expert_intermediate_size"),
        "moe_latent_size": c.get("moe_latent_size"),
        "num_shared_experts": c.get("n_shared_experts") or c.get("num_shared_experts"),
        "moe_layers": n_moe_layers,
        "ffn_factor": 2 if str(c.get("mlp_hidden_act") or c.get("hidden_act") or "").lower() in ("relu2", "relu", "gelu", "gelu_new", "squared_relu") else 3,
        "is_moe": is_moe,
        "num_experts": n_experts if is_moe else None,
        "experts_per_token": experts_per_tok if is_moe else None,
        "torch_dtype": dtype,
        "quantization": quant,
        "tie_word_embeddings": c.get("tie_word_embeddings"),
    }


def estimate_active_params(total_B: float | None, prof: dict[str, Any]) -> float | None:
    """Rough active-parameter ESTIMATE for MoE when the model card number is not available.
    Dense models: active == total. Prefer the model card's documented value (catalog field
    `params_active_B_documented`) whenever it exists — hybrid/latent MoE layouts make this approximate."""
    if total_B is None:
        return None
    if not prof.get("is_moe"):
        return total_B
    n = prof.get("num_experts")
    k = prof.get("experts_per_token")
    layers, hidden = prof.get("num_hidden_layers"), prof.get("hidden_size")
    inter = prof.get("moe_intermediate_size") or prof.get("intermediate_size")
    shared = prof.get("num_shared_experts") or 0
    if not (n and k and layers and hidden and inter) or k > n:
        return None
    moe_layers = prof.get("moe_layers") or layers
    # Expert input width: some hybrids project to a latent dim before the experts (Nemotron-H moe_latent_size).
    width = prof.get("moe_latent_size") or hidden
    # SwiGLU-style experts use 3 matrices; relu^2 / gelu style use 2.
    ffn_factor = prof.get("ffn_factor") or 3
    per_expert_layer = ffn_factor * width * inter / 1e9
    shared_inter = prof.get("moe_shared_expert_intermediate_size") or inter
    per_shared_layer = ffn_factor * hidden * shared_inter / 1e9
    routed_total = per_expert_layer * n * moe_layers
    non_expert = max(total_B - routed_total - per_shared_layer * shared * moe_layers, 0)
    est = non_expert + per_expert_layer * k * moe_layers + per_shared_layer * shared * moe_layers
    return round(min(est, total_B), 2)


def cmd_inspect(a: argparse.Namespace) -> int:
    origins = load_origins()
    mid = a.model_id
    try:
        meta = _get(f"{HF_API}/models/{mid}", a.token)
    except urllib.error.HTTPError as e:
        e.close()
        if e.code in (401, 403):
            print(f"{mid}: gated or private (HTTP {e.code}); set HF_TOKEN after accepting the licence on HF", file=sys.stderr)
            return 4
        if e.code == 404:
            print(f"{mid}: not found (HTTP 404)", file=sys.stderr)
            return 4
        print(f"HF API error {e.code} for {mid}", file=sys.stderr)
        return 3
    if not isinstance(meta, dict):
        print(f"unexpected API response for {mid}", file=sys.stderr)
        return 3

    cfg: dict[str, Any] = {}
    cfg_err = None
    cfg_source = f"{HF_RAW}/{mid}/resolve/main/config.json"
    fallback_reason = None
    try:
        raw = _get(cfg_source, a.token)
        if _has_arch_config(raw):
            cfg = raw
        else:
            fallback_reason = "returned no usable architecture config"
    except urllib.error.HTTPError as e:
        e.close()
        fallback_reason = f"HTTP {e.code}"

    if fallback_reason:
        cfg_err = f"config.json {fallback_reason} (gated? set HF_TOKEN after accepting the licence)"
        api_cfg = meta.get("config")
        if _has_arch_config(api_cfg):
            cfg = api_cfg
            cfg_source = f"{HF_API}/models/{mid}#config"
        # Fallback: un-gated community mirrors re-upload identical configs. Architecture numbers only —
        # licence/gating/origin still come from the ORIGINAL repo metadata above.
        if not a.no_mirror:
            name = mid.split("/", 1)[-1]
            for mirror_org in ("unsloth",):
                try:
                    mirror_url = f"{HF_RAW}/{mirror_org}/{name}/resolve/main/config.json"
                    raw = _get(mirror_url, a.token)
                    if _has_arch_config(raw):
                        cfg = raw
                        cfg_source = mirror_url
                        cfg_err = f"original config.json {fallback_reason}; architecture read from mirror {mirror_org}/{name} — verify against the original once you have a token"
                        break
                except urllib.error.HTTPError as mirror_error:
                    mirror_error.close()
                    continue
                except RuntimeError:
                    continue

    # tool-calling hint: chat template mentions tools
    tools_hint = None
    if a.check_tools:
        tmpl = None
        for src in (f"{HF_RAW}/{mid}/resolve/main/chat_template.jinja", f"{HF_RAW}/{mid}/resolve/main/tokenizer_config.json"):
            try:
                got = _get(src, a.token)
            except Exception:
                continue
            if isinstance(got, str) and got.strip():
                tmpl = got
            elif isinstance(got, dict) and got.get("chat_template"):
                tmpl = got["chat_template"] if isinstance(got["chat_template"], str) else json.dumps(got["chat_template"])
            if tmpl:
                break
        tools_hint = (bool("tools" in tmpl or "tool_call" in tmpl) if tmpl else None)

    author = meta.get("author") or mid.split("/")[0]
    prof = profile_from_config(cfg) if cfg else {}
    total_B = params_from(meta)
    card = meta.get("cardData") or {}
    if not isinstance(card, dict):
        card = {}
    result = {
        "id": mid,
        "author": author,
        "origin": origin_for(author, origins),
        "license": license_from(meta),
        "license_name": card.get("license_name"),
        "license_link": card.get("license_link"),
        "gated": gated_str(meta),
        "pipeline_tag": meta.get("pipeline_tag"),
        "library": meta.get("library_name"),
        "base_model": card.get("base_model"),
        "downloads": meta.get("downloads"),
        "likes": meta.get("likes"),
        "last_modified": (meta.get("lastModified") or "")[:10],
        "params_total_B": total_B,
        "params_active_B": estimate_active_params(total_B, prof) if prof else total_B,
        "safetensors_dtypes": list(((meta.get("safetensors") or {}).get("parameters") or {}).keys()),
        "supports_tools_hint": tools_hint,
        "config_error": cfg_err,
        "architecture": prof,
        "urls": {
            "model_card": f"{HF_RAW}/{mid}",
            "api": f"{HF_API}/models/{mid}",
            "config": f"{HF_RAW}/{mid}/resolve/main/config.json",
            "config_used": cfg_source,
        },
    }
    if a.format == "json":
        print(json.dumps(result, indent=2))
        return 0

    # human-readable
    ar = result["architecture"] or {}
    print(f"# {mid}")
    print(f"author: {author}   origin: {result['origin']}   licence: {result['license']}   gated: {result['gated']}   updated: {result['last_modified']}")
    act_label = "active" if not (result["architecture"] or {}).get("is_moe") else "active≈ESTIMATE (prefer model-card value)"
    print(f"params: total {result['params_total_B']} B, {act_label} {result['params_active_B']} B   dtypes: {result['safetensors_dtypes']}   tools-in-chat-template: {tools_hint}")
    if ar:
        print(
            f"arch: {ar.get('model_type')}  layers={ar.get('num_hidden_layers')} heads={ar.get('num_attention_heads')} kv_heads={ar.get('num_key_value_heads')} "
            f"head_dim={ar.get('head_dim')} hidden={ar.get('hidden_size')}  attn={ar.get('attention_type')}"
        )
        print(
            f"      full-attn layers={ar.get('layers_full_attention')} sliding layers={ar.get('layers_sliding_attention')} (window={ar.get('sliding_window')}) "
            f"mamba/linear layers={ar.get('layers_mamba_or_linear')}  max_ctx={ar.get('max_position_embeddings')}"
        )
        if ar.get("is_moe"):
            print(f"      MoE: {ar.get('num_experts')} experts, {ar.get('experts_per_token')} per token")
        if ar.get("mla"):
            print(f"      MLA: {ar.get('mla')}")
        print(f"      dtype={ar.get('torch_dtype')} quant={ar.get('quantization')}")
        if ar.get("kv_note"):
            print(f"      NOTE: {ar['kv_note']}")
    if cfg_err:
        print(f"note: {cfg_err}")
    return 0


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF access token (default: $HF_TOKEN)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("survey", help="search HF for candidate models")
    s.add_argument("--search", help="free-text search (matches model id)")
    s.add_argument("--author", help="HF org/user, e.g. meta-llama, RedHatAI")
    s.add_argument("--task", help="pipeline tag, e.g. text-generation, feature-extraction, sentence-similarity, text-ranking, image-text-to-text")
    s.add_argument("--library", help="e.g. transformers, vllm, sentence-transformers")
    s.add_argument("--license", action="append", help="SPDX-ish licence tag filter (repeatable), e.g. apache-2.0, mit, llama3.3")
    s.add_argument("--filter", action="append", help="raw HF tag filter (repeatable), e.g. text-generation-inference, conversational")
    s.add_argument("--origin", action="append", help="keep only these origin country codes (repeatable), e.g. --origin US")
    s.add_argument("--exclude-origin", action="append", help="drop these origin country codes (repeatable), e.g. --exclude-origin CN")
    s.add_argument("--no-gated", action="store_true", help="drop gated models")
    s.add_argument("--exclude-quantized", action="store_true", help="drop repos whose id looks like a quantised/GGUF re-upload")
    s.add_argument("--min-params", type=float, help="billions")
    s.add_argument("--max-params", type=float, help="billions")
    s.add_argument("--sort", default="downloads", choices=["downloads", "likes", "trendingScore", "lastModified", "createdAt"])
    s.add_argument("--limit", type=positive_int, default=20)
    s.add_argument("--format", default="table", choices=["table", "json"])
    s.set_defaults(func=cmd_survey)

    i = sub.add_parser("inspect", help="fetch one model's normalised profile")
    i.add_argument("model_id")
    i.add_argument("--check-tools", action="store_true", help="also fetch the chat template and flag tool-calling support")
    i.add_argument("--no-mirror", action="store_true", help="do not read config.json from an un-gated mirror when the original is gated")
    i.add_argument("--format", default="text", choices=["text", "json"])
    i.set_defaults(func=cmd_inspect)

    a = p.parse_args(argv)
    try:
        return a.func(a)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
