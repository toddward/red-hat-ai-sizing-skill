# Model selection: live hf.co survey + curated catalog → shortlist with a "why"

Goal: pick the smallest model that passes the use case's capability gate **and** the engagement's
constraints (origin, licence, gated, context, tool calling, fits the hardware). Always do a **live**
survey — the curated catalog (`model-catalog.md/.json`) is a fallback and a sanity check, not the answer.

## 1. Tools

```bash
SKILL=<path to this skill>               # the directory containing SKILL.md
python3 $SKILL/scripts/hf_lookup.py survey  [filters]          # candidate list from the HF API
python3 $SKILL/scripts/hf_lookup.py inspect <hf-id> --check-tools [--format json]   # one model's profile
```

`survey` filters (combine freely): `--task` (HF pipeline tag), `--search` (substring of id),
`--author` (org), `--license apache-2.0|mit|llama4|gemma…` (repeatable), `--origin US` /
`--exclude-origin CN` (repeatable; uses `references/org-origins.json`), `--no-gated`,
`--exclude-quantized` (drop GGUF/AWQ/FP8 re-uploads when you want originals), `--min-params/--max-params`
(billions), `--sort downloads|likes|trendingScore|lastModified`, `--limit`, `--format json`.

`inspect` returns: origin, licence (+`license_name`/link), gated (`no|auto|manual`), total params
(safetensors), estimated active params (MoE), `architecture{}` (layers, kv heads, head_dim, full vs
sliding vs mamba/linear layers, sliding window, MLA ranks, MoE experts, max_position_embeddings,
dtype, quantisation, `kv_note`), and `supports_tools_hint` (chat template mentions tools). Gated
configs are read from an un-gated mirror when no `HF_TOKEN` is set — the output says so; licence and
gating still come from the original repo.

## 2. Survey recipes (run 2–4 of these, then merge)

| Use case | Recipe |
|---|---|
| Chat / Q&A, RAG generator | `survey --task text-generation --filter conversational --sort trendingScore --limit 40` plus `--search instruct` ; add `--search granite`, `--search gemma`, `--search llama`, `--search gpt-oss`, `--search qwen3`, `--search mistral` |
| IDE completion (FIM) | `--search coder`, `--search devstral`, `--search granite-4` (FIM-capable), `--search starcoder`; prefer ≤8B dense for latency |
| Coding chat / agentic coding | `--search coder`, `--search devstral`, `--search gpt-oss`, `--search nemotron`; require `supports_tools_hint` and ≥128K context |
| Agentic workflows / MCP | as above plus `--search instruct --min-params 20`; require tool calling; check `kv_note` for exotic attention |
| Summarisation / extraction | `--task text-generation --max-params 35`; long context ≥128K; structured output |
| Embeddings | `--task sentence-similarity` or `--task feature-extraction`, `--search embedding`, `--search bge`, `--search e5`, `--search granite-embedding`, `--search qwen3-embedding` |
| Reranker | `--task text-ranking` or `--search reranker` |
| Vision | `--task image-text-to-text` |
| Speech | `--task automatic-speech-recognition` (`--search whisper`, `--search granite-speech`) |
| Fine-tuning base | `--search base` or the instruct model's base; prefer Apache/MIT/OpenMDW; check no "derivative naming"/MAU clauses |
| RedHatAI quantised variants | `survey --author RedHatAI --search <model-name>` → FP8-dynamic / INT4 (w4a16) / NVFP4 ids |

Always also `survey --author RedHatAI --search <finalist>` to find a Red Hat-quantised variant (they
ship with `llm-compressor` recipes and are what RHOAI/RHAIS validate against).

## 3. Apply constraints (in this order — cheapest filters first)

| Constraint | How |
|---|---|
| Origin (US-only, no-CN, EU-only) | `--origin` / `--exclude-origin`; then **confirm** each finalist's origin in `model-catalog.md` §"HQ map". UNKNOWN origin → do not shortlist silently; say so and ask. "Origin" = HQ of the developing org unless the customer defines it otherwise (training data / governing law are different questions — state that). |
| Licence | `--license …` for SPDX tags; community licences (Llama, Gemma ToU, Nemotron OML, Qwen-Max, Kimi) are `other`/named — read `model-catalog.md` "practical restriction" column (MAU caps, UI attribution, derivative naming, EU multimodal clause, NC = not commercial). Apache/MIT/OpenMDW-only → filter hard. |
| Gated | `--no-gated`; if the user allows one-time org acceptance, gated `manual` is OK but note the HF token must live in the cluster's model-pull secret / mirror. |
| Context | `architecture.max_position_embeddings` ≥ required ISL+OSL ceiling (RoPE-scaled "1M" contexts cost KV — size at the context you will actually serve with `--max-model-len`). |
| Tool calling | `--check-tools` → `supports_tools_hint=true`; still validate with the use case's tool-schema count. |
| Fits hardware | run `size.py fit` / `inference` on each finalist at the required precision; drop what needs more GPUs than the envelope. |
| Multilingual | model card languages; for RAG also the embedder's languages. |

## 4. Inspect finalists and write the "why"

For each finalist (3–5 per role): `inspect <id> --check-tools --format json > <engagement>/models/<name>.json`
and keep the JSON — `size.py --profile` consumes it. Then write a **why-this-model blurb** (2–4
sentences) that states: capability fit for the use case (cite a benchmark *name* only if you have a
source), origin + licence verdict for this engagement, size/precision and the hardware it lands on,
and the main trade-off vs the runner-up. Reuse the catalog's verbatim rationale when it exists,
adapting only the engagement-specific parts. Never quote scores you cannot source.

Also name the **runner-up** and the **cheaper-if-quality-allows** option. Picks are *recommendations
to evaluate*, not guarantees — the report's validation plan must include a task-specific eval.

## 5. Failure modes

- Catalog-only picks (no live survey) → stale models. Run the survey; the landscape moves monthly.
- Trusting `tags`/name for origin → wrong. Use the org map + confirm.
- Treating "Apache" as the only commercial-OK licence → too narrow; treating "open weights" as licence-free → wrong.
- Quantised re-uploads from community quantisers: origin follows the **base model**, not the uploader.
- VLM configs nest the LLM under `text_config` — `inspect` handles it; hand-read configs often miss it.
- `params_active_B` from `inspect` is an estimate for MoE; prefer the model card's documented number (catalog JSON field `params_active_B_documented`).
