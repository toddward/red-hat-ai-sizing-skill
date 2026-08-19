# Catalog adversarial spot-check

Date: 2026-08-19. Scope: 8 rows of `references/model-catalog.md`. Live fetches: `GET https://huggingface.co/api/models/{id}`, `LICENSE` / `license_link`, `config.json` (Meta gated → unsloth + RedHatAI mirrors), model-card README, chat_template.jinja (tools). Catalog files were **not** edited.

**Rows:** Llama-4-Scout; Gemma-4-31B-it; Qwen3.8-27B; DeepSeek-V4-Flash-0731; Nemotron-3-Super; Granite-4.1-8b; Qwen3-Embedding-8B; **least sure = GLM-5.2** (catalog already flags active params UNVERIFIED).

Verdicts: **VERIFIED** = live source matches the cell. **WRONG** = live source contradicts the cell (correct value + URL). **UNVERIFIABLE** = no live source for that cell. Rounding of vendor-card totals vs safetensors packing is noted, not counted WRONG when the catalog intro says “vendor card first”.

---

## 1. `meta-llama/Llama-4-Scout-17B-16E-Instruct`

Sources: API [src: https://huggingface.co/api/models/meta-llama/Llama-4-Scout-17B-16E-Instruct, retrieved 2026-08-19]; config from `unsloth/Llama-4-Scout-17B-16E-Instruct` (original resolve **401**); same numbers on `RedHatAI/Llama-4-Scout-17B-16E-Instruct/resolve/main/config.json`; licence/AUP from RedHatAI copies [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/raw/main/LICENSE, retrieved 2026-08-19]; [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/raw/main/USE_POLICY.md, retrieved 2026-08-19]; README param table [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/raw/main/README.md, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | Meta/US | VERIFIED | Licence: Meta Platforms, Inc. / Meta Platforms Ireland Limited (EEA). Skill map US. |
| licence + restriction | Llama 4 · MAU≤700M; EU multimodal ban | VERIFIED | Community §2: 700M MAU. AUP: multimodal rights **not** granted to EU-domiciled persons/companies (end users of a product exempt). Also “Built with Llama” (not in the short phrase; not a contradiction). Original LICENSE URL 401 without token. |
| gated | manual | VERIFIED | API `gated: "manual"` |
| tot/act | 109B / 17B | VERIFIED | Card table 109B total / 17B activated. ST 108.641793536B BF16. |
| arch | MoE GQA chunked | VERIFIED | `num_local_experts=16`, `num_experts_per_tok=1`, GQA 40/8/128, `attention_chunk_size=8192`. Unsloth == RedHatAI text_config. |
| prec | BF16 | VERIFIED | ST `BF16`; config `torch_dtype=bfloat16` |
| max ctx | 10485760 | VERIFIED | `text_config.max_position_embeddings=10485760` |
| tools | UNVERIFIED | VERIFIED (as flagged) | Original jinja 401; no live template. Catalog correctly did not claim `yes`. |
| origin HQ | Meta/US | VERIFIED | As above. |
| best-for RHAIS 3.0 | 10M RoPE VLM; RHAIS 3.0 | VERIFIED | RHAIS 3.0 table lists Llama-4-Scout-17B-16E-Instruct INT4/FP8 + ModelCar [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.0/html/validated_models/red_hat_ai_validated_models, retrieved 2026-08-19] |

---

## 2. `google/gemma-4-31B-it`

Sources: API; `config.json`; README; jinja; licence via `license_link` (no `LICENSE` file — **404**). [src: https://huggingface.co/api/models/google/gemma-4-31B-it, retrieved 2026-08-19]; [src: https://huggingface.co/google/gemma-4-31B-it/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19]; [src: https://ai.google.dev/gemma/docs/gemma_4_license, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | Google/US | VERIFIED | Card authors: Google DeepMind. `org-origins.json` maps `google`→US. |
| licence + restriction | Apache-2.0 · commercial OK | VERIFIED | `cardData.license=apache-2.0`; card HTML “License: Apache 2.0”; licence page is Apache 2.0. No `LICENSE` blob in the repo. |
| gated | no | VERIFIED | API `gated: false` |
| tot/act | 30.7B / dense | VERIFIED | Card table: 31B Dense **Total Parameters 30.7B**. ST 31.273088876B (card also lists ~550M vision encoder → 30.7+0.55≈ST). No MoE in config (`num_experts` absent). |
| arch | hybrid SWA+GQA | VERIFIED | 60 layers: 50 `sliding_attention` + 10 `full_attention`; `sliding_window=1024`; GQA 32/16/256. |
| prec | BF16 | VERIFIED | ST BF16; `dtype=bfloat16` |
| max ctx | 262144 | VERIFIED | config 262144. Card says 256K (same 2^18 window). |
| tools | yes | VERIFIED | `chat_template.jinja` contains `tools` / `tool_call` (18683 B). |
| origin HQ | Google/US | VERIFIED | As above. |

---

## 3. `Qwen/Qwen3.8-27B`

Sources: API; Apache `LICENSE`; config; README; jinja. [src: https://huggingface.co/api/models/Qwen/Qwen3.8-27B, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/LICENSE, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/README.md, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | Qwen/CN | VERIFIED | Author `Qwen`; `org-origins.json` CN. |
| licence + restriction | Apache-2.0 · commercial OK | VERIFIED | File is Apache 2.0; `cardData.license=apache-2.0`. |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 27.8B / dense | VERIFIED | ST 27.781427952B BF16. No MoE fields. 27.8B is ST rounded. |
| arch | hybrid linear+GQA | VERIFIED | 64 layers: 48 `linear_attention` + 16 `full_attention`; `full_attention_interval=4`; GQA 24/4/256. |
| prec | BF16 | VERIFIED | ST BF16; `dtype=bfloat16` |
| max ctx | 262144 | VERIFIED | `text_config.max_position_embeddings=262144`. Card: 262,144 native, YaRN to 1,000,000. |
| tools | yes | VERIFIED | jinja contains tools (8952 B). |
| origin HQ | Qwen/CN | VERIFIED | As above. |

---

## 4. `deepseek-ai/DeepSeek-V4-Flash-0731`

Sources: API; MIT LICENSE; config; this README (no param table); family param table on Pro README; no `chat_template.jinja` (404). [src: https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash-0731, retrieved 2026-08-19]; [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/main/LICENSE, retrieved 2026-08-19]; [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/README.md, retrieved 2026-08-19]; HQ [src: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | DeepSeek/CN | VERIFIED | Hangzhou DeepSeek Artificial Intelligence Co., Ltd. |
| licence + restriction | MIT · commercial OK | VERIFIED | MIT License file; `cardData.license=mit`. |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 284B / 13B | VERIFIED (family card, not this README) | V4-Pro README table: Flash 284B / 13B, 1M, FP4+FP8 Mixed. **This repo’s README does not restate 284/13.** ST 304.180418494B (I8+FP8 pack). Catalog follows vendor table, not ST. |
| arch | MoE CSA/HCA | VERIFIED (family prose) / config unnamed | Config: `deepseek_v4`, 256 routed, 6/tok, `num_key_value_heads=1`, `sliding_window=128`, `expert_dtype=fp4`. Strings “CSA/HCA” are on the V4-Pro intro, not in `config.json`. |
| prec | FP4+FP8 | VERIFIED | `expert_dtype=fp4`; `quantization_config.quant_method=fp8` e4m3. Family table: FP4+FP8 Mixed. |
| max ctx | 1048576 | VERIFIED | config 1048576; tokenizer `model_max_length` 1048576. |
| tools | card | VERIFIED (as flagged) | No jinja (404); tokenizer_config has no `chat_template`. README is agent-benchmark tables, not a tools API. Catalog correctly did not claim inspect `yes`. |
| origin HQ | DeepSeek/CN | VERIFIED | Hangzhou. |

---

## 5. `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`

Sources: API; no `LICENSE` in repo (404); `license_link`; config; README; jinja. [src: https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16, retrieved 2026-08-19]; [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/raw/main/README.md, retrieved 2026-08-19]; [src: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | NVIDIA/US | VERIFIED | NVIDIA Corporation licence; `org-origins.json` US. |
| licence + restriction | Nemotron Open · commercial + NOTICE | VERIFIED | `license_name=nvidia-nemotron-open-model-license`. NVIDIA page: “Works are commercially usable” + redistribute with NOTICE “Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License.” |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 120B / 12B | VERIFIED | Card: “120B (12B active)” twice. ST 123.611012096B (BF16+tiny F32). |
| arch | hybrid Mamba+MoE | VERIFIED | `model_type=nemotron_h`; pattern 88 chars, 40 `M`, 8 `*`; 512 routed / 22 per tok. |
| prec | BF16 | VERIFIED | This id is BF16 ST. Card also says the family was trained with NVFP4 — that is training, not this checkpoint. |
| max ctx | 262144 | VERIFIED | config 262144. Card: default 256k, up to 1M via engine flags. |
| tools | yes | VERIFIED | jinja contains tools (10771 B). Card: post-train includes tool calling. |
| origin HQ | NVIDIA/US | VERIFIED | As above. |

---

## 6. `ibm-granite/granite-4.1-8b`

Sources: API; no `LICENSE` file (404); README Apache 2.0 link; config; jinja. [src: https://huggingface.co/api/models/ibm-granite/granite-4.1-8b, retrieved 2026-08-19]; [src: https://huggingface.co/ibm-granite/granite-4.1-8b/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/ibm-granite/granite-4.1-8b/raw/main/README.md, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | IBM/US | VERIFIED | “Granite Team, IBM”; `org-origins.json` US. |
| licence + restriction | Apache-2.0 · commercial OK | VERIFIED | `cardData.license=apache-2.0`; README “License: Apache 2.0”. No LICENSE blob. |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 8.79B / dense | VERIFIED | ST 8.791592960B BF16. Dense GQA (no experts). Card loosely says “8B parameter”. |
| arch | dense GQA | VERIFIED | 40 / 32 / 8; `head_dim` derived 128; README: GQA. |
| prec | BF16 | VERIFIED | ST BF16; `torch_dtype=bfloat16` |
| max ctx | 131072 | VERIFIED | `max_position_embeddings=131072` |
| tools | yes | VERIFIED | jinja tools; README function-calling section. |
| origin HQ | IBM/US | VERIFIED | As above. |

---

## 7. `Qwen/Qwen3-Embedding-8B`

Sources: API; Apache LICENSE; config; README; no jinja (404). [src: https://huggingface.co/api/models/Qwen/Qwen3-Embedding-8B, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/raw/main/LICENSE, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/raw/main/README.md, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | Qwen/CN | VERIFIED | Author `Qwen`. |
| licence + restriction | Apache-2.0 · commercial OK | VERIFIED | Apache 2.0 file + `cardData.license=apache-2.0`. |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 7.57B / dense | VERIFIED | ST 7.567295488B BF16. Dense GQA 36/32/8/128. |
| arch | GQA embed | VERIFIED | `pipeline_tag=feature-extraction`; `Qwen3ForCausalLM` backbone. |
| prec | BF16 | VERIFIED | ST BF16 |
| max ctx | 40960 | VERIFIED | config 40960. Card **32k** (catalog best-for already notes this). |
| tools | — | VERIFIED | Not a chat model; no jinja. |
| origin HQ | Qwen/CN | VERIFIED | As above. |

---

## 8. `zai-org/GLM-5.2` (least sure)

Sources: API; MIT LICENSE; config; README. [src: https://huggingface.co/api/models/zai-org/GLM-5.2, retrieved 2026-08-19]; [src: https://huggingface.co/zai-org/GLM-5.2/raw/main/LICENSE, retrieved 2026-08-19]; [src: https://huggingface.co/zai-org/GLM-5.2/resolve/main/config.json, retrieved 2026-08-19]; [src: https://huggingface.co/zai-org/GLM-5.2/raw/main/README.md, retrieved 2026-08-19].

| Cell | Catalog | Verdict | Live |
|---|---|---|---|
| org/HQ | Z.ai/CN | VERIFIED | MIT copyright “Zhipu AI”; `org-origins.json` `zai-org`→CN. Street HQ not on the model card. |
| licence + restriction | MIT · no regional limits | VERIFIED | MIT file. README: “MIT open-source license — no regional limits”. |
| gated | no | VERIFIED | `gated: false` |
| tot/act | 753B ST / act **UNVERIFIED** | VERIFIED (flag still correct) | ST 753.329940480B. README still has **no** total/active table. Catalog’s UNVERIFIED on active is still right. |
| arch | MoE MLA/DSA | VERIFIED | `glm_moe_dsa`; 256 routed / 8 per tok; `kv_lora_rank=512`, `q_lora_rank=2048`. |
| prec | BF16 | VERIFIED | ST BF16 (+tiny F32); `dtype=bfloat16` |
| max ctx | 1048576 | VERIFIED | config 1048576; README “solid 1M-token context”. |
| tools | yes | VERIFIED | jinja contains tools (5076 B). |
| origin HQ | Z.ai/CN | VERIFIED | Org map + Zhipu copyright. |

**WRONG cells in these 8 rows: none.** Disagreements are ST packing vs vendor card (Flash 304B ST vs 284B card; Gemma 31.27B ST vs 30.7B card; Super 123.6B ST vs 120B card) and CSA/HCA as family prose rather than config keys.

---

## 5 why-blurb factual claims

### A. Chat primary — `Qwen/Qwen3.8-27B`

| Claim | Verdict | Live |
|---|---|---|
| Apache-2.0, ungated | VERIFIED | LICENSE Apache 2.0; `gated: false` |
| 27.8B dense, hybrid linear+full, 262k native | VERIFIED | ST 27.78B; layer_types 48 linear / 16 full; max_pos 262144 |
| YaRN to 1M on the card | VERIFIED | README: native 262,144; YaRN examples `--max-model-len 1000000` |
| Hub-trending 30B-class (Aug 2026) | VERIFIED | `GET /api/models?sort=trendingScore&direction=-1&limit=5` → `Qwen/Qwen3.8-27B` score 10733, first [src: https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=5, retrieved 2026-08-19] |
| Vendor 61.7 SWE-bench Pro | VERIFIED | README table first numeric cell for SWE-bench Pro = **61.7** (Claude Code harness footnote) |
| Vendor 73.0 Terminal Bench 2.1 (Terminus) | VERIFIED | README “Terminal Bench 2.1 (Terminus)” = **73.0** |
| Official FP8 sibling | VERIFIED | `Qwen/Qwen3.8-27B-FP8` API 200 [src: https://huggingface.co/api/models/Qwen/Qwen3.8-27B-FP8, retrieved 2026-08-19] |
| RedHatAI NVFP4 / INT4 siblings | VERIFIED | `RedHatAI/Qwen3.8-27B-NVFP4` 200; `RedHatAI/Qwen3.8-27B-INT4` 200. Baseline `RedHatAI/Qwen3.8-27B` 200. **`RedHatAI/Qwen3.8-27B-FP8` API 401** — blurb does **not** name that id. |

### B. US chat — `google/gemma-4-31B-it`

| Claim | Verdict | Live |
|---|---|---|
| Apache-2.0, ungated, US | VERIFIED | card + licence page; `gated: false` |
| 30.7B dense hybrid SWA+full | VERIFIED | Card 30.7B; 50 SWA + 10 full |
| 256k window (config 262144) | VERIFIED | Card 256K; config 262144 |
| multimodal | VERIFIED | `pipeline_tag=image-text-to-text`; card text+image |
| RedHatAI FP8-dynamic, FP8-block, NVFP4 | VERIFIED | all three API 200: `RedHatAI/gemma-4-31B-it-FP8-dynamic`, `-FP8-block`, `-NVFP4` |

### C. Agentic — `deepseek-ai/DeepSeek-V4-Flash-0731`

| Claim | Verdict | Live |
|---|---|---|
| MIT, ungated | VERIFIED | LICENSE MIT; `gated: false` |
| 284B/13B MoE | VERIFIED | Family table on V4-Pro README. **Not restated on the 0731 README.** |
| 1M context | VERIFIED | config 1048576 |
| FP4+FP8 mixed | VERIFIED | `expert_dtype=fp4` + fp8 quant_config; family table “FP4 + FP8 Mixed” |
| Terminal Bench 2.1 82.7 vs Pro preview 72.1 | VERIFIED | 0731 README table |
| DeepSWE 54.4 vs 12.8 | VERIFIED | same table |
| Toolathlon-Verified 70.3 vs 55.9 | VERIFIED | same table |
| inspect tools hint null | VERIFIED | jinja 404; no chat_template in tokenizer_config |

### D. US agent — `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`

| Claim | Verdict | Live |
|---|---|---|
| 120B/12B | VERIFIED | card |
| hybrid Mamba-2+MoE+attention | VERIFIED | README + `hybrid_override_pattern` |
| tool use / RAG target | VERIFIED | README intended use: “AI Agent systems, chatbots, RAG systems”; post-train “tool calling” |
| SWE-Bench OpenHands 60.47 | VERIFIED | README table “SWE-Bench (OpenHands) \| 60.47” |
| licence not Apache/MIT | VERIFIED | `license_name=nvidia-nemotron-open-model-license` |
| BF16 + FP8 + NVFP4 in May 2026 validated collection | VERIFIED | collection items include `RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-{BF16,FP8,NVFP4}` [src: https://huggingface.co/api/collections/RedHatAI/red-hat-ai-validated-models-may-2026, retrieved 2026-08-19]; those three API 200 |

### E. Embedder — `Qwen/Qwen3-Embedding-8B`

| Claim | Verdict | Live |
|---|---|---|
| Apache-2.0 | VERIFIED | LICENSE + cardData |
| instruction-aware, MRL 32–4096, 100+ languages | VERIFIED | README highlights + “Embedding Dimension: Up to 4096… 32 to 4096”; “100+ Languages” |
| MTEB multilingual 70.58 as of 2025-06-05 | VERIFIED | README: “No.1 … (as of June 5, 2025, score **70.58**)”. Footnote also says compared scores pulled 24 May 2025. 2026 rank still UNVERIFIED (catalog already says so). |
| config max_pos 40960; card 32k | VERIFIED | config 40960; README “Context Length: 32k” |
| RedHatAI/Qwen3-Embedding-8B exists | VERIFIED | API 200 |

Granite RAG/FIM/function-calling/extraction/multilingual dialog (used in the RAG blurb, not one of the five named above) also match the README Capabilities list [src: https://huggingface.co/ibm-granite/granite-4.1-8b/raw/main/README.md, retrieved 2026-08-19]. `RedHatAI/granite-4.1-8b` and `-fp8` API 200. Granite 4.1 is **not** on the RHAIS 3.0 table (that table still lists granite-3.1) — the catalog does not claim it is.

---

## Confidence & gaps

**Solid:** gated flags, SPDX/MIT/Apache files or cardData, config max_pos, GQA/MoE/hybrid layer splits, tools-in-jinja, RedHatAI ids that returned 200, Flash agent scores, Qwen 61.7/73.0, Gemma 30.7B/256K, Super 120B/12B and 60.47, Embedding MTEB 70.58 dated June 2025, Scout 109B/17B + 700M MAU + EU AUP, RHAIS 3.0 Scout row, May 2026 Super trio.

**Nuance, not counted WRONG:** vendor-card totals vs safetensors (Flash 284 vs 304; Gemma 30.7 vs 31.27; Super 120 vs 123.6; Scout 109 vs 108.64). CSA/HCA is V4-Pro prose, not a config key. Gemma/Granite/Nemotron have no `LICENSE` blob (404); licence is card YAML + `license_link`. Meta original LICENSE/config/README/jinja are 401.

**Still UNVERIFIABLE:** GLM-5.2 **active** parameter count (README still silent). Scout tool-calling without a token. 2026 MTEB rank for Qwen3-Embedding-8B. `RedHatAI/Qwen3.8-27B-FP8` (401) — unused by the catalog.

**WRONG in these 8 rows + 5 blurbs: 0.**
