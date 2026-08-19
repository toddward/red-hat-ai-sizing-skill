# Brief 03 — Open-weight model landscape, licences, origin, and the Hugging Face lookup procedure

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/03-model-landscape.md

## Goal
The skill must (a) dynamically survey huggingface.co for models that fit a use case and the user's
constraints (licence, country of origin, gated or not, size, context length), and (b) ship a curated
fallback catalog with the architecture fields needed for KV-cache math. Produce both the catalog and
the exact lookup procedure.

## Deliverables
1. **Curated model catalog** (table) of the open-weight models that matter in Aug 2026 for: general
   chat/instruct, coding (completion/FIM and chat), agentic/tool-use, reasoning, long-context, vision-
   language, embeddings, rerankers, speech (short), small/edge. For each: HF model id, developer org,
   **country of origin** (where the developing organisation is headquartered — e.g. US: Meta, OpenAI
   gpt-oss, Google Gemma, Microsoft Phi, NVIDIA Nemotron, IBM Granite, Allen AI OLMo; FR: Mistral;
   CN: Qwen, DeepSeek, Moonshot Kimi, Zhipu GLM, MiniMax, Baidu ERNIE, Tencent Hunyuan, ByteDance;
   CA: Cohere; IL: AI21; KR: LG Exaone, Upstage; etc.), licence (SPDX id or the named licence — Apache-2.0,
   MIT, Llama 3/4 Community License, Gemma Terms of Use, RAIL variants, Qwen licence variants, NVIDIA
   Open Model License, etc.) and its practical restrictions (commercial use OK? attribution? MAU caps?
   use-policy? redistribution of derivatives?), gated (needs HF acceptance)?, total params, active params
   (MoE), architecture type (dense / MoE / hybrid), num_hidden_layers, num_key_value_heads,
   num_attention_heads, head_dim, hidden_size, max context length, attention specifics (GQA/MLA/sliding
   window/hybrid), native precision of release (BF16/FP8/MXFP4), and whether an official or RedHatAI
   quantised variant exists on HF (FP8 / INT4 / w4a16 etc. — give the model ids). Pull the architecture
   numbers from each model's actual config.json on HF and cite the URL. Prioritise correctness of the
   top ~30 models over covering 100.
2. **Use-case → model recommendations** with a one-paragraph "why this model" rationale each (this
   text will be reused verbatim by the skill), for: chatbot/Q&A, RAG assistant, AI-assisted development
   (IDE completion vs chat/agent coding), agentic workflows, summarisation/batch extraction,
   embeddings+reranking, and fine-tuning base models. Give a "US-origin only" alternative for each,
   and note where a permissive-licence requirement (Apache/MIT) changes the pick. Cite benchmarks
   (e.g. SWE-bench, LiveCodeBench, Aider polyglot, BFCL/tau-bench for tool use, MMLU-Pro, GPQA,
   Arena/LMArena, MTEB) with URLs and dates; do not quote scores you cannot source.
3. **Hugging Face lookup procedure** (exact, tested): the REST endpoints and query parameters to
   (a) search models by task/pipeline_tag, author, library, licence, sort by downloads/likes/trending
   (`GET https://huggingface.co/api/models?...`), (b) fetch a model's metadata incl. cardData.license,
   gated, tags, safetensors parameter counts (`GET https://huggingface.co/api/models/{id}`),
   (c) fetch raw config.json (`https://huggingface.co/{id}/resolve/main/config.json`), (d) handle
   gated/private models with a token, rate limits, and models whose config is nested (e.g. text_config
   in VLMs). Actually run these against a few models and paste the relevant JSON fields you got.
   Also document what HF does NOT tell you (country of origin, real restrictions) and how to derive it
   (org→country map, reading LICENSE file, `license_name`/`license_link` in cardData).
4. **Red Hat AI relevance**: the RedHatAI org on HF (what it publishes, naming scheme for quantised
   models, validation/"Red Hat AI validated models" programme if you can find it), and which catalog
   models ship as RHOAI/RHEL AI supported or validated.
5. **Filtering guidance**: how the skill should apply constraints like "US-origin only", "no gated",
   "Apache/MIT only", "must fit on 1×H100 at FP8", "needs ≥128K context", "needs tool calling" — with
   which HF fields or catalog columns to use for each.
