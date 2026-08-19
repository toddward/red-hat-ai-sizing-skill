# Model catalog (Aug 2026)

Use this table plus `scripts/hf_lookup.py` (survey/inspect). Origin is **not** on HF — map `author` via `references/org-origins.json`. `region:us` is storage, not HQ. Params: vendor card first; `params_total_B` is HF safetensors (packed FP4/MXFP4 can disagree). `max ctx` is `config.json` `max_position_embeddings` (text nest). Tools: `yes` = inspect `--check-tools` true; `card` = first-party card only; `no`/`—` = false or N/A.

## Catalog

### General chat / instruct

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3.8-27B` | Qwen/CN | Apache-2.0 · commercial OK | no | 27.8B / dense | hybrid linear+GQA | BF16 | 262144 | yes | default chat+VLM |
| `Qwen/Qwen3.8-2.4T-A95B` | Qwen/CN | qwen3.8-max · MaaS>$50M/12mo extra licence; UI name >100M MAU or >$20M/mo | no | 2.4T / 95B | MoE hybrid | BF16 | 262144 | yes | frontier; not Apache |
| `Qwen/Qwen3.6-35B-A3B` | Qwen/CN | Apache-2.0 · commercial OK | no | 35B / 3B | MoE hybrid | BF16 | 262144 | yes | batch / mid MoE+VLM |
| `Qwen/Qwen3.5-397B-A17B` | Qwen/CN | Apache-2.0 · commercial OK | no | 397B / 17B | MoE hybrid | BF16 | 262144 | yes | large Apache MoE+VLM |
| `Qwen/Qwen3-8B` | Qwen/CN | Apache-2.0 · commercial OK | no | 8.19B / dense | dense GQA | BF16 | 40960 | yes | FT base / small chat |
| `google/gemma-4-31B-it` | Google/US | Apache-2.0 · commercial OK | no | 30.7B / dense | hybrid SWA+GQA | BF16 | 262144 | yes | US chat+VLM |
| `google/gemma-4-26B-A4B-it` | Google/US | Apache-2.0 · commercial OK | no | 25.2B / 3.8B | MoE hybrid SWA | BF16 | 262144 | yes | US mid MoE (card 3.8B act) |
| `meta-llama/Llama-3.3-70B-Instruct` | Meta/US | Llama 3.3 · MAU≤700M; Built with Llama + AUP | manual | 70.6B / dense | dense GQA | BF16 | 131072 | UNVERIFIED | US 70B text; RHAIS 3.0 |
| `ibm-granite/granite-4.1-8b` | IBM/US | Apache-2.0 · commercial OK | no | 8.79B / dense | dense GQA | BF16 | 131072 | yes | RAG / FIM / US 8B |
| `openai/gpt-oss-120b` | OpenAI/US | Apache-2.0 · comply with law | no | 117B / 5.1B | MoE hybrid SWA | MXFP4 | 131072 | yes | US agent; 1×80GB |
| `mistralai/Mistral-Small-4-119B-2603` | Mistral/FR | Apache-2.0 · commercial OK | no | 119B / 6.5B | MoE MLA | FP8 | 1048576 | yes | EU generalist; card 256k |

### Coding

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-Coder-Next` | Qwen/CN | Apache-2.0 · commercial OK | no | 80B / 3B | MoE hybrid | BF16 | 262144 | yes | coding chat/agent |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | Mistral/FR | Apache-2.0 · commercial OK | no | 24.0B / dense | dense GQA+VLM | FP8 | 393216 | yes | 24B coding VLM |

### Agentic

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4-Flash-0731` | DeepSeek/CN | MIT · commercial OK | no | 284B / 13B | MoE CSA/HCA | FP4+FP8 | 1048576 | card | default agent/MCP |
| `zai-org/GLM-5.2` | Z.ai/CN | MIT · no regional limits | no | 753B ST / act **UNVERIFIED** | MoE MLA/DSA | BF16 | 1048576 | yes | long-horizon code/reason |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | NVIDIA/US | Nemotron Open · commercial + NOTICE | no | 120B / 12B | hybrid Mamba+MoE | BF16 | 262144 | yes | US agent; card 1M override |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | NVIDIA/US | OpenMDW-1.1 · keep notices (not SPDX Apache) | no | 30B / 3B | hybrid Mamba+MoE | BF16 | 262144 | yes | US 3B-act coder/FT |
| `moonshotai/Kimi-K3` | Moonshot/CN | kimi-k3 · MaaS>$20M/12mo extra deal; UI name >100M MAU | no | 2.8T / 104B | MoE KDA/MLA | MXFP4 | 1048576 | card | 1M multimodal agent |

### Reasoning

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `deepseek-ai/DeepSeek-R1` | DeepSeek/CN | MIT · commercial OK | no | 671B / 37B | MoE MLA | FP8 | 163840 | yes | CoT / math |
| `deepseek-ai/DeepSeek-V4-Pro` | DeepSeek/CN | MIT · commercial OK | no | 1.6T / 49B | MoE CSA/HCA | FP4+FP8 | 1048576 | card | knowledge-heavy 1M; confirm `-0813` |

### Vision-language

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | Google/US | Apache-2.0 · commercial OK | no | 11.95B / dense | hybrid any-to-any | BF16 | 262144 | yes | US text/image/audio |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | Meta/US | Llama 4 · MAU≤700M; EU multimodal ban | manual | 109B / 17B | MoE GQA chunked | BF16 | 10485760 | UNVERIFIED | 10M RoPE VLM; RHAIS 3.0 |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | Mistral/FR | Apache-2.0 · commercial OK | no | 24.0B / dense | dense GQA+VLM | BF16 | 131072 | UNVERIFIED | RHAIS 3.0 24B VLM |

Qwen3.8-27B, Gemma 4 31B/26B, Small 4, Kimi K3, Scout are also VLMs (see other groups).

### Embeddings

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-Embedding-8B` | Qwen/CN | Apache-2.0 · commercial OK | no | 7.57B / dense | GQA embed | BF16 | 40960 | — | default embed; card 32k / MTEB 70.58 (2025-06-05) |
| `BAAI/bge-m3` | BAAI/CN | MIT · commercial OK | no | **UNVERIFIED** (ST null) | XLM-R enc | FP32 | 8194 | — | mature bi-encoder |
| `ibm-granite/granite-embedding-small-english-r2` | IBM/US | Apache-2.0 · commercial OK | no | 47.7M / dense | ModernBERT | BF16 | 8192 | — | US English-only |

### Rerankers

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-Reranker-4B` | Qwen/CN | Apache-2.0 · commercial OK | no | 4.02B / dense | GQA rerank | BF16 | 40960 | no | pair with Qwen3-Embedding |

### Speech

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `openai/whisper-large-v3` | OpenAI/US | Apache-2.0 · commercial OK | no | 1.54B / dense | AED Whisper | FP16 | dec 448 | — | default ASR |
| `ibm-granite/granite-speech-4.1-2b` | IBM/US | Apache-2.0 · commercial OK | no | 2.31B / dense | Granite+ASR | BF16 | 4096 | no | US Granite ASR |

### Small / edge

| HF id | org/HQ | licence + restriction | gated | tot/act | arch | prec | max ctx | tools | best-for |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-E4B-it` | Google/US | Apache-2.0 · commercial OK | no | 4.5B eff / 8B PLE | hybrid any-to-any | BF16 | 131072 | yes | edge multimodal |
| `openai/gpt-oss-20b` | OpenAI/US | Apache-2.0 · comply with law | no | 21B / 3.6B | MoE hybrid SWA | MXFP4 | 131072 | yes | local IDE; ~16GB |
| `microsoft/Phi-4-mini-instruct` | Microsoft/US | MIT · commercial OK | no | 3.84B / dense | dense GQA | BF16 | 131072 | yes | US MIT 3.8B |
| `meta-llama/Llama-3.2-3B-Instruct` | Meta/US | Llama 3.2 · MAU≤700M | manual | 3.21B / dense | dense GQA | BF16 | 131072 | UNVERIFIED | gated US 3B |
| `meta-llama/Llama-3.1-8B-Instruct` | Meta/US | Llama 3.1 · MAU≤700M | manual | 8.03B / dense | dense GQA | BF16 | 131072 | UNVERIFIED | RHAIS 3.0 8B |
| `microsoft/phi-4` | Microsoft/US | MIT · commercial OK | no | 14.7B / dense | dense GQA | BF16 | 16384 | no | RHAIS 3.0 15B |
| `allenai/Olmo-3-1125-32B` | AllenAI/US | Apache-2.0 · commercial OK | no | 32.2B / dense | hybrid SWA+GQA | BF16 | 65536 | UNVERIFIED | US open-data **base** |

## Use-case → recommended models

Reuse the quoted paragraphs verbatim in reports. Scores are vendor-card only.

### Chat / Q&A
- **Primary — `Qwen/Qwen3.8-27B`:** Pick Qwen/Qwen3.8-27B as the default general instruct and vision model. It is Apache-2.0, ungated, 27.8B dense with hybrid linear+full attention and a 262k native window (YaRN to 1M on the card), and it was the Aug 2026 Hub-trending 30B-class checkpoint. The vendor card reports 61.7 SWE-bench Pro and 73.0 Terminal Bench 2.1 (Terminus) versus other open 30B-class models; serve the official FP8 or RedHatAI NVFP4/INT4 siblings on one GPU.
- **US-origin — `google/gemma-4-31B-it`:** Pick google/gemma-4-31B-it when the user requires US origin for general chat or vision. It is Apache-2.0, ungated, 30.7B dense hybrid SWA+full with a 256k window (config 262144), and multimodal. RedHatAI publishes FP8-dynamic, FP8-block, and NVFP4 variants.
- **Apache/MIT — `Qwen/Qwen3.8-27B`:** same paragraph as primary (already Apache-2.0).

### RAG assistant
- **Primary — `ibm-granite/granite-4.1-8b` + `Qwen/Qwen3-Embedding-8B` + `Qwen/Qwen3-Reranker-4B`:** Pick ibm-granite/granite-4.1-8b as the RAG generator and FIM/IDE completion model. It is Apache-2.0, US-origin, ungated, 8.8B dense GQA with 131k context, and the card lists RAG, extraction, function-calling, FIM, and multilingual dialog as intended uses. Pair with ibm-granite/granite-embedding-small-english-r2 when the embedder must also be US-origin.
- **Embedder why (`Qwen/Qwen3-Embedding-8B`):** Pick Qwen/Qwen3-Embedding-8B as the default embedder. It is Apache-2.0, instruction-aware, MRL dims 32–4096, 100+ languages, and the card claims MTEB multilingual 70.58 as of 2025-06-05 (2026 rank UNVERIFIED). Config max_pos 40960; card says 32k — use 32k as the product window.
- **US-origin — `ibm-granite/granite-4.1-8b` + `ibm-granite/granite-embedding-small-english-r2`:** same Granite generator paragraph; embedder: Pick ibm-granite/granite-embedding-small-english-r2 as the US-origin Apache English embedder (47.7M, ModernBERT, 8k). Use when origin=US or the embedder must share a small CPU/GPU with the generator. Not a multilingual MTEB competitor to Qwen3-Embedding-8B.
- **Apache/MIT:** same as primary (all three ids are Apache-2.0).

### IDE completion / FIM
- **Primary / US-origin / Apache/MIT — `ibm-granite/granite-4.1-8b`:** same Granite paragraph as RAG (card lists FIM). Fallback US local: `openai/gpt-oss-20b`.

### Coding chat
- **Primary / Apache/MIT — `Qwen/Qwen3-Coder-Next`:** Pick Qwen/Qwen3-Coder-Next for coding chat and agentic coding. It is Apache-2.0, ungated, 80B/3B hybrid MoE, 256k context, non-thinking, and ships a qwen3_coder tool-call parser for vLLM/SGLang (inspect tools hint=true). RedHatAI/Qwen3-Coder-Next-NVFP4 is in the March 2026 validated collection. The card’s SWE-bench Pro figure is an image, not a typed score — do not invent the percentage.
- **US-origin — `openai/gpt-oss-120b`:** Pick openai/gpt-oss-120b as the US Apache agent/chat model that fits one 80GB GPU. The card states 117B/5.1B, native MXFP4, Harmony format, and built-in function calling plus browser/Python tools. Chat-template probe reports tools=true. Not RHAIS-3.0-table validated; RedHatAI copies and eagle3 speculators exist.

### Agentic coding
- **Primary / Apache/MIT — `deepseek-ai/DeepSeek-V4-Flash-0731`:** Pick deepseek-ai/DeepSeek-V4-Flash-0731 as the default agent/MCP model when you can run a 284B/13B MoE. It is MIT, ungated, 1M context, FP4+FP8 mixed, and DeepSeek’s card has it above the V4-Pro preview on Terminal Bench 2.1 (82.7 vs 72.1), DeepSWE (54.4 vs 12.8), and Toolathlon-Verified (70.3 vs 55.9) under their harness. Inspect tools hint is null (no public chat_template); treat tool calling as card-documented, not template-proven.
- **US-origin — `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`:** Pick nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 as the US-origin agent/MCP model. The card states 120B/12B, hybrid Mamba-2+MoE+attention, tool use / RAG as target workloads, and vendor SWE-Bench OpenHands 60.47. Licence is not Apache/MIT. BF16 and FP8/NVFP4 siblings are in the May 2026 Red Hat validated collection.
- **Single-node Apache fallback:** `Qwen/Qwen3-Coder-Next` (same Coder-Next paragraph).

### Agentic workflows / MCP
- **Primary / Apache/MIT — `deepseek-ai/DeepSeek-V4-Flash-0731`:** same Flash paragraph as agentic coding.
- **US-origin — `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`:** same Super paragraph. Lighter US: `openai/gpt-oss-120b` (same gpt-oss paragraph).

### Summarisation / batch extraction
- **Primary / Apache/MIT — `Qwen/Qwen3.6-35B-A3B`:** Pick Qwen/Qwen3.6-35B-A3B for batch summarisation and extraction. It is Apache-2.0, ungated, 35B/3B MoE with hybrid linear+full attention, 262k native context (YaRN toward 1M on the card), and multimodal. RedHatAI/Qwen3.6-35B-A3B-NVFP4 is the high-download FP4 serving path.
- **US-origin — `google/gemma-4-26B-A4B-it`:** Pick google/gemma-4-26B-A4B-it as the US/Apache mid-size MoE for batch work. The card states 25.2B total / 3.8B active (the A4B id is marketing); hybrid SWA 1024 + full attention; 256k context. RedHatAI FP8-dynamic and NVFP4 exist.

### Embeddings + reranking
- **Primary / Apache/MIT — `Qwen/Qwen3-Embedding-8B` + `Qwen/Qwen3-Reranker-4B`:** same Embedding-8B paragraph; reranker: Pick Qwen/Qwen3-Reranker-4B as the matching ranker for Qwen3-Embedding (pipeline_tag=text-ranking, Apache-2.0, 4.0B). Inspect tools hint=false (expected). 0.6B/8B siblings exist if memory is tight.
- **US-origin — `ibm-granite/granite-embedding-small-english-r2`:** same Granite-embedding paragraph. No US catalog model matches Qwen3-Embedding-8B’s multilingual MTEB claim.

### Fine-tuning base
- **Primary / Apache/MIT — `Qwen/Qwen3-8B`:** Pick Qwen/Qwen3-8B as the default fine-tune base. It is Apache-2.0, ungated, dense GQA (36/32/8/128), and the highest-download Qwen3 dense instruct on the Hub. Use this instead of a gated Llama or a multi-hundred-B MoE when the job is SFT/DPO.
- **US-origin — `allenai/Olmo-3-1125-32B`:** Pick allenai/Olmo-3-1125-32B as the US Apache 32B fine-tune base when you need open training lineage. Dense hybrid SWA+full, config 65536 (fails a ≥128k filter). This is a base checkpoint, not instruct. Inspect tools hint is null.
- **US instruct 8B:** `ibm-granite/granite-4.1-8b` (same Granite paragraph) or gated `meta-llama/Llama-3.1-8B-Instruct`.

### Vision
- **Primary / Apache/MIT — `Qwen/Qwen3.8-27B`:** same Qwen3.8-27B paragraph.
- **US-origin — `google/gemma-4-31B-it`:** same Gemma 31B paragraph. Long-doc US VLM: `meta-llama/Llama-4-Scout-17B-16E-Instruct` (gated, Llama 4, EU multimodal ban).

## Filtering guidance

| Constraint | Use |
|---|---|
| US-origin only | catalog origin / `org-origins.json` / `hf_lookup.py survey --origin US`. Allow google, meta-llama, openai, nvidia, ibm-granite, microsoft, allenai. Deny Qwen, deepseek-ai, moonshotai, zai-org, BAAI. mistralai=FR. `RedHatAI/*` inherits **upstream** origin. |
| Apache/MIT only | inspect `license` ∈ {apache-2.0, mit} **and** no overriding `license_name`. Fail Llama 3/4, qwen3.8-max, kimi-k3, nvidia-nemotron-open-model-license. OpenMDW-1.1 fails strict SPDX. Always open `LICENSE` when licence is `other`. |
| no gated | inspect `gated` must be `no`. Llama 3.x/4 are `manual`. |
| fits 1×H100 @ FP8 | `params_total_B`×1 GiB + KV from `architecture`. Comfortable ≲60–70B FP8 weights. Yes: Qwen3.8-27B, Gemma 4 31/26/12/E4B, Qwen3.6-35B, Granite 8B, Phi-4, gpt-oss-20b, gpt-oss-120b (native MXFP4), Lightning 30B, Llama-3.1-8B, Small 3.1, Devstral FP8. Tight: Llama-3.3-70B FP8. No at FP8: Scout 109B, Small 4 119B, Flash 284B, Pro/Kimi/GLM/2.4T/397B. |
| context ≥ N | `architecture.max_position_embeddings` (text nest). Prefer config over card (Small 4 card 256k vs config 1M; Super card 1M vs config 256k). Qwen3-8B=40k fails 128k. Whisper decoder=448. |
| tool calling | `supports_tools_hint` from `--check-tools`. If null, only claim tools when the card says so (`card` in table). `conversational` tag is not enough. |
| multilingual | card languages + embedder family (Qwen3-Embedding 100+; Granite embed English-only). Not an HF country field. |

## RedHatAI / validated models

Naming on `RedHatAI/{Base}`: no suffix = BF16 baseline; `-FP8-dynamic` / `-FP8-block` / `-FP8`; `-NVFP4` / `-NVFP4-FP8`; `-quantized.w4a16` / `-quantized.w8a8`; `-INT4`; `-MXFP4xFP8_*`; `-speculator.{eagle3,dflash,dspark}` = draft, not a base. Programme: monthly HF collections + RHAIS 3.0 table (HF / RHEL-AI OCI / RHOAI ModelCar). Third-party weights are **not** Red Hat–supported or indemnified.

**RHAIS 3.0 table (also ModelCar = RHOAI path):** Llama-4-Scout, Llama-3.3-70B, Llama-3.1-8B, Mistral-Small-3.1-24B, phi-4. **May 2026 collection:** Nemotron-3-Super BF16/FP8/NVFP4, Qwen3.5-397B-A17B-FP8-dynamic, Mistral-Small-4-119B. **March 2026:** Qwen3-Coder-Next-NVFP4, Devstral-Small-2-24B, Phi-4-mini-FP8-dynamic. JSON `validated=rhais` on those upstream ids. AMD on 3.0: FP8 W8A8 and GGUF only.

Quant siblings for other catalog rows (Qwen3.8, Gemma 4, gpt-oss, Granite 4.1, Lightning, Kimi, GLM, Flash, Whisper, bge-m3) exist on `RedHatAI/` but are **not** in those validated lists — see `redhatai_variants` in `model-catalog.json`.

## Sources

- Inspect live 2026-08-19: `python3 scripts/hf_lookup.py inspect <id> --format json --check-tools`
- Report: `research/03-model-landscape.md`
- Hub API / gated / rate limits: https://huggingface.co/docs/hub/en/api · https://huggingface.co/docs/hub/en/models-gated · https://huggingface.co/docs/hub/en/rate-limits
- Red Hat: https://huggingface.co/RedHatAI · https://www.redhat.com/en/products/ai/validated-models · https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.0/html/validated_models/red_hat_ai_validated_models · https://huggingface.co/collections/RedHatAI/red-hat-ai-validated-models-may-2026 · https://huggingface.co/collections/RedHatAI/red-hat-ai-validated-models-march-2026
- Licences: Qwen3.8-Max, Kimi K3, Llama 4 Community, Llama 3.3 Community, OpenMDW-1.1, NVIDIA Nemotron Open Model, Gemma 4 Apache 2.0, gpt-oss USAGE_POLICY (URLs on each model card / `sources` in JSON)
