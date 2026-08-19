# Open-weight model landscape, licences, origin, and Hugging Face lookup

Snapshot date: 2026-08-19. Architecture numbers are from each model's `config.json` unless noted. Parameter counts prefer the vendor model card when it states total/active; Hugging Face `safetensors.total` is listed separately because packed FP4/MXFP4/FP8 tensors inflate or deflate that integer. HF Hub `region:us` is a storage-region tag, not country of origin.

KV-cache planning uses the architecture table. Default GQA/MHA bytes per token (one sequence position, one layer of K and V):

`2 * num_kv_heads * head_dim * dtype_bytes`

then multiply by the number of **full-attention** layers (not sliding-window / linear / Mamba layers). MLA and hybrid models need the per-family formulas in §1.4.

---

## 1. Curated model catalog

Priority is correctness of the models that matter for vLLM / RHOAI sizing in Aug 2026, not an exhaustive zoo. IDs were confirmed live on the Hub on 2026-08-19.

### 1.1 Identity, origin, licence, size

| HF id | Org / HQ | Licence | Practical restrictions | Gated | Total / active params | Arch | Native precision | Use |
|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3.8-27B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK; attribution of Apache notice. No MAU cap. | no | 27.78B (HF ST) / dense | hybrid linear+full (dense) | BF16 | chat + VLM |
| `Qwen/Qwen3.8-2.4T-A95B` | Qwen / Alibaba, CN | `other` / `qwen3.8-max` | Commercial OK below thresholds. If product >100M MAU **or** >US$20M monthly revenue: display model name on UI. If MaaS / AI Work Assistant revenue >US$50M in any 12 months: **separate licence from Qwen** (internal-only use exempt). | no | 2.4T / 95B (card) | MoE hybrid | BF16 | frontier chat/agent |
| `Qwen/Qwen3.6-35B-A3B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 35B / 3B (card); HF ST 35.95B | MoE hybrid | BF16 | mid MoE + VLM |
| `Qwen/Qwen3.5-397B-A17B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 397B / 17B (id); HF ST 403.4B (incl. vision) | MoE hybrid | BF16 | large MoE + VLM |
| `Qwen/Qwen3-8B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 8.19B (HF ST) / dense | dense GQA | BF16 | small chat / FT |
| `Qwen/Qwen3-Coder-Next` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 80B / 3B (card); HF ST 79.67B | MoE hybrid (qwen3_next) | BF16 | coding agent |
| `google/gemma-4-31B-it` | Google DeepMind, US | Apache-2.0 | Commercial OK (Gemma 4 uses Apache 2.0, not the older Gemma ToU). | no | 30.7B text (card); HF ST 31.27B | dense hybrid SWA+full | BF16 | chat + VLM |
| `google/gemma-4-26B-A4B-it` | Google DeepMind, US | Apache-2.0 | Commercial OK. | no | 25.2B / 3.8B (card; id says A4B) | MoE hybrid SWA+full | BF16 | mid MoE + VLM |
| `google/gemma-4-12B-it` | Google DeepMind, US | Apache-2.0 | Commercial OK. | no | 11.95B (card); HF ST 11.96B | dense hybrid, any-to-any | BF16 | VLM + audio |
| `google/gemma-4-E4B-it` | Google DeepMind, US | Apache-2.0 | Commercial OK. | no | 4.5B effective / 8B w/ embeddings (card); HF ST 8.00B | dense hybrid + PLE | BF16 | edge any-to-any |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | Meta, US | Llama 4 Community (`license_name=llama4`) | Commercial OK if licensee MAU ≤700M on release date. Redistribute with licence + “Built with Llama” + Notice. Derivatives that are models must be named starting with “Llama”. **AUP: multimodal rights not granted to EU-domiciled persons/companies** (end users of a third-party product exempt). Acceptable Use Policy binds use. | **manual** | 108.64B (HF ST) / ~17B (16E, top-1) | MoE + chunked attn | BF16 | long-ctx VLM |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | Meta, US | Llama 4 Community | Same as Scout (700M MAU, branding, AUP, EU multimodal ban). | **manual** | 401.58B (HF ST) / ~17B (128E, top-1) | MoE + chunked attn | BF16 | large VLM |
| `meta-llama/Llama-3.3-70B-Instruct` | Meta, US | Llama 3.3 Community | Commercial OK if MAU ≤700M. “Built with Llama” + Notice. AUP. Text-only (no Llama 4 EU multimodal clause). | **manual** | 70.55B (HF ST) / dense | dense GQA | BF16 | chat |
| `meta-llama/Llama-3.1-8B-Instruct` | Meta, US | Llama 3.1 Community | Same family pattern: 700M MAU, branding, AUP. | **manual** | 8.03B (HF ST) / dense | dense GQA | BF16 | small chat / FT |
| `meta-llama/Llama-3.2-3B-Instruct` | Meta, US | Llama 3.2 Community | 700M MAU, branding, AUP. Llama 3.2 AUP has an EU multimodal clause; **this 3B checkpoint is text-only**. | **manual** | 3.21B (HF ST) / dense | dense GQA | BF16 | edge |
| `deepseek-ai/DeepSeek-V4-Pro` | Hangzhou DeepSeek, CN | MIT | Commercial OK; MIT notice. Preview card; later `DeepSeek-V4-Pro-0813` exists. | no | 1.6T / 49B (card). HF ST 1.599T (I8+FP8 mix) | MoE + CSA/HCA | FP4 experts + FP8 mixed | frontier / 1M ctx |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | Hangzhou DeepSeek, CN | MIT | Commercial OK. Official Flash (supersedes preview). | no | 284B / 13B (card). HF ST 304.2B (packed) | MoE + CSA/HCA + DSpark | FP4+FP8 mixed | agentic / 1M ctx |
| `deepseek-ai/DeepSeek-R1` | Hangzhou DeepSeek, CN | MIT | Commercial OK. Native checkpoint is FP8. | no | 671B / 37B (card family). HF ST 684.5B | MoE MLA | FP8 (e4m3 block) | reasoning |
| `moonshotai/Kimi-K3` | Moonshot AI, Beijing, CN | `other` / `kimi-k3` | Commercial OK below thresholds. MaaS revenue >US$20M / 12 months → separate Moonshot agreement. Product >100M MAU or >US$20M monthly revenue → display “Kimi K3” on UI. Internal use and official/certified partners exempt from those two clauses. | no | 2.8T / 104B (card). HF ST 2.780T (U8+BF16) | MoE + KDA/MLA | MXFP4 experts | long-ctx VLM agent |
| `zai-org/GLM-5.2` | Z.ai (Zhipu), Beijing, CN | MIT | Commercial OK. Card: “no regional limits”. | no | 753.3B (HF ST) / active **UNVERIFIED** (card does not state) | MoE + DSA/MLA | BF16 | reasoning / coding |
| `mistralai/Mistral-Small-4-119B-2603` | Mistral, Paris, FR | Apache-2.0 | Commercial OK. Released weights are already FP8. | no | 119B / 6.5B (card). HF ST 119.40B | MoE + MLA | FP8 (static) | chat / agent / VLM |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | Mistral, Paris, FR | Apache-2.0 | Commercial OK. In RHAIS 3.0 validated table. | no | 24.01B (HF ST) / dense | dense GQA + vision | BF16 | chat + VLM |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | Mistral, Paris, FR | Apache-2.0 | Commercial OK. Released weights FP8. | no | 24.01B (HF ST) / dense | dense + vision | FP8 | coding |
| `openai/gpt-oss-120b` | OpenAI, US | Apache-2.0 + USAGE_POLICY | Commercial OK (Apache). USAGE_POLICY: comply with applicable law. Harmony chat format required. | no | 117B / 5.1B (card). HF ST 116.83B | MoE hybrid SWA+full | MXFP4 experts | chat / agent / 1×H100 |
| `openai/gpt-oss-20b` | OpenAI, US | Apache-2.0 + USAGE_POLICY | Same as 120b. Card: fits in 16 GB. | no | 21B / 3.6B (card). HF ST 21.51B | MoE hybrid SWA+full | MXFP4 experts | edge / local |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | NVIDIA, US | NVIDIA Nemotron Open Model License | Card + licence: commercially usable; redistribute with licence + NOTICE “Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License.” Trustworthy-AI / AUP-style use limits in NVIDIA terms. Not Apache/MIT. | no | 120B / 12B (card). HF ST 123.61B | hybrid Mamba-2 + MoE + attn | BF16 | agent / RAG |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | NVIDIA, US | OpenMDW-1.1 | Permissive: use/mod/distribute; keep licence + notices; patent/copyright-litigation termination. No MAU cap. Card: BF16 is for customization; NVFP4 is the inference SKU. | no | 30B / 3B (card). HF ST 31.58B | hybrid Mamba-2 + MoE + attn | BF16 | agent / FT base |
| `ibm-granite/granite-4.1-8b` | IBM, US | Apache-2.0 | Commercial OK. Tool calling + FIM claimed on card. | no | 8.79B (HF ST) / dense | dense GQA | BF16 | chat / RAG / FT |
| `microsoft/phi-4` | Microsoft, US | MIT | Commercial OK. | no | 14.66B (HF ST) / dense | dense GQA | BF16 | small chat |
| `microsoft/Phi-4-mini-instruct` | Microsoft, US | MIT | Commercial OK. | no | 3.84B (HF ST) / dense | dense GQA | BF16 | edge |
| `allenai/Olmo-3-1125-32B` | Allen Institute for AI, US | Apache-2.0 | Commercial OK. Base (not instruct) checkpoint. | no | 32.23B (HF ST) / dense | dense hybrid SWA+full | BF16 | FT / open-data |
| `CohereLabs/command-a-plus-05-2026-bf16` | Cohere, CA | Apache-2.0 | Commercial OK (this SKU; older Command R is CC-BY-NC-4.0 — do not confuse). | no | 218.75B (HF ST) / MoE; active **UNVERIFIED** | MoE hybrid SWA+full + vision | BF16 | chat + VLM |
| `LGAI-EXAONE/EXAONE-4.5-33B` | LG AI Research, KR | `other` / `exaone` (NC 1.2) | **Research/education only.** Commercial use of model, derivatives, **or output** prohibited without a separate LG licence. Competing-model training banned. Modified models must be named starting with “EXAONE”. | no | 34.35B (HF ST) / dense | dense hybrid SWA+full + vision | BF16 | do not ship commercially |
| `Qwen/Qwen3-Embedding-8B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 7.57B (HF ST) | dense GQA (embed) | BF16 | embeddings |
| `Qwen/Qwen3-Reranker-4B` | Qwen / Alibaba, CN | Apache-2.0 | Commercial OK. | no | 4.02B (HF ST) | dense GQA (rerank) | BF16 | rerank |
| `BAAI/bge-m3` | BAAI, CN | MIT | Commercial OK. | no | encoder; ST field null | XLM-R | FP32 | embeddings |
| `ibm-granite/granite-embedding-small-english-r2` | IBM, US | Apache-2.0 | Commercial OK. | no | 47.7M (HF ST) | ModernBERT | BF16 | embeddings |
| `openai/whisper-large-v3` | OpenAI, US | Apache-2.0 | Commercial OK. | no | 1.54B (HF ST) | encoder-decoder | FP16 | ASR |
| `ibm-granite/granite-speech-4.1-2b` | IBM, US | Apache-2.0 | Commercial OK. | no | 2.31B (HF ST) | Granite + speech encoder | BF16 | ASR |

**Sources (identity / licence / params / HQ)**

- Hub metadata (`gated`, `cardData.license`, `safetensors.total`, tags): `GET https://huggingface.co/api/models/{id}` for each id above, retrieved 2026-08-19.
- Apache-2.0 / MIT / `license_name` as published on those API responses and model cards, retrieved 2026-08-19.
- Qwen3.8-27B Apache-2.0, BF16 27.78B: [src: https://huggingface.co/Qwen/Qwen3.8-27B, retrieved 2026-08-19]
- Qwen3.8-2.4T-A95B 2.4T/95B, native 262144 ctx: [src: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/raw/main/README.md, retrieved 2026-08-19]
- Qwen3.8-Max licence text (MAU / MaaS thresholds): [src: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/raw/main/LICENSE, retrieved 2026-08-19]
- Qwen3.6-35B-A3B 35B/3B, 8 routed + 1 shared: [src: https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/README.md, retrieved 2026-08-19]
- Qwen3-Coder-Next 80B/3B, 256k, tool-call parser: [src: https://huggingface.co/Qwen/Qwen3-Coder-Next/raw/main/README.md, retrieved 2026-08-19]
- Gemma 4 sizes, 256K/128K ctx, Apache 2.0: [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19]; licence page title Apache 2.0 [src: https://ai.google.dev/gemma/docs/gemma_4_license, retrieved 2026-08-19]
- Llama 4 Community (700M MAU, Built with Llama): [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/raw/main/LICENSE, retrieved 2026-08-19] (original Meta repo is gated; see §3)
- Llama 4 EU multimodal AUP: [src: https://developer.meta.com/ai/faq/, retrieved 2026-08-19]; [src: https://www.llama.com/llama4/use-policy/, retrieved 2026-08-19]
- Llama 3.3 Community 700M MAU: [src: https://huggingface.co/RedHatAI/Llama-3.3-70B-Instruct/raw/main/LICENSE, retrieved 2026-08-19]
- DeepSeek-V4-Pro 1.6T/49B, 1M ctx, FP4+FP8 mixed: [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/README.md, retrieved 2026-08-19]
- DeepSeek-V4-Flash-0731 official, MIT, agent scores: [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/main/README.md, retrieved 2026-08-19]
- DeepSeek legal entity Hangzhou: [src: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html, retrieved 2026-08-19]
- Kimi K3 2.8T/104B, 1M ctx: [src: https://huggingface.co/moonshotai/Kimi-K3/raw/main/README.md, retrieved 2026-08-19]
- Kimi K3 licence: [src: https://huggingface.co/moonshotai/Kimi-K3/raw/main/LICENSE, retrieved 2026-08-19]
- Moonshot HQ Beijing: [src: https://www.moonshot.ai/about, retrieved 2026-08-19]
- GLM-5.2 MIT, 1M ctx, vendor benches: [src: https://huggingface.co/zai-org/GLM-5.2/raw/main/README.md, retrieved 2026-08-19]
- Z.ai / Zhipu HQ Beijing: [src: https://www.reuters.com/world/asia-pacific/after-anthropic-shutdown-chinas-zai-closes-frontier-gap-it-plans-dual-listing-2026-06-25/, retrieved 2026-08-19]
- Mistral Small 4 119B/6.5B, 256k card, Apache-2.0, FP8: [src: https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/raw/main/README.md, retrieved 2026-08-19]
- Mistral registered office Paris: [src: https://mistral.ai/legal/, retrieved 2026-08-19]
- gpt-oss-120b 117B/5.1B, 20b 21B/3.6B, Apache-2.0, MXFP4, 1×80GB: [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/README.md, retrieved 2026-08-19]
- gpt-oss USAGE_POLICY: [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/USAGE_POLICY, retrieved 2026-08-19]
- Nemotron 3 Super 120B/12B, Nemotron Open Model License: [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/raw/main/README.md, retrieved 2026-08-19]; [src: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/, retrieved 2026-08-19]
- Nemotron 3.5 Lightning 30B/3B, OpenMDW-1.1: [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/LICENSE, retrieved 2026-08-19]
- Granite-4.1-8B Apache-2.0, IBM, tool-use/FIM: [src: https://huggingface.co/ibm-granite/granite-4.1-8b/raw/main/README.md, retrieved 2026-08-19]
- EXAONE AI Model License 1.2-NC: [src: https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/raw/main/LICENSE, retrieved 2026-08-19]
- Qwen3-Embedding-8B MTEB multilingual 70.58 (as of 2025-06-05), 32k card: [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/raw/main/README.md, retrieved 2026-08-19]

**HQ map used by the skill (org → country).** HF does not publish this.

| Org prefix | Country | Source |
|---|---|---|
| `Qwen/`, `Qwen2*`, `Qwen3*` | CN | Alibaba/Qwen model cards; Qwen copyright on licences [src: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/raw/main/LICENSE, retrieved 2026-08-19] |
| `google/` (Gemma) | US | Gemma 4 authors Google DeepMind [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19] |
| `meta-llama/` | US | Llama 4 licence Meta Platforms, Inc. [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/raw/main/LICENSE, retrieved 2026-08-19] |
| `deepseek-ai/` | CN | Hangzhou DeepSeek Artificial Intelligence Co., Ltd. [src: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html, retrieved 2026-08-19] |
| `moonshotai/` | CN | Beijing address [src: https://www.moonshot.ai/about, retrieved 2026-08-19] |
| `zai-org/` | CN | Z.ai / Zhipu HQ Beijing [src: https://www.reuters.com/world/asia-pacific/after-anthropic-shutdown-chinas-zai-closes-frontier-gap-it-plans-dual-listing-2026-06-25/, retrieved 2026-08-19] |
| `mistralai/` | FR | 15 rue des Halles, 75001 Paris [src: https://mistral.ai/legal/, retrieved 2026-08-19] |
| `openai/` | US | OpenAI gpt-oss card [src: https://huggingface.co/openai/gpt-oss-120b, retrieved 2026-08-19]; HQ city **UNVERIFIED from a 2026 primary “about” page in this pass** (treat as US) |
| `nvidia/` | US | NVIDIA Corporation licence [src: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/, retrieved 2026-08-19] |
| `ibm-granite/` | US | IBM Granite card “Granite Team, IBM” [src: https://huggingface.co/ibm-granite/granite-4.1-8b/raw/main/README.md, retrieved 2026-08-19] |
| `microsoft/` | US | Microsoft Phi cards [src: https://huggingface.co/microsoft/phi-4, retrieved 2026-08-19] |
| `allenai/` | US | Allen Institute for AI [src: https://huggingface.co/allenai/Olmo-3-1125-32B, retrieved 2026-08-19] |
| `CohereLabs/` | CA | **UNVERIFIED in this pass from a 2026 Cohere legal page**; brief’s CA:Cohere mapping used |
| `LGAI-EXAONE/` | KR | LG Management Development Institute Co., Ltd. [src: https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/raw/main/LICENSE, retrieved 2026-08-19] |
| `BAAI/` | CN | BAAI org on HF [src: https://huggingface.co/BAAI/bge-m3, retrieved 2026-08-19]; city **UNVERIFIED** |
| `RedHatAI/` | US | Red Hat AI org [src: https://huggingface.co/RedHatAI, retrieved 2026-08-19]; **does not change origin of the upstream model** |

### 1.2 Architecture fields for KV-cache math

`head_dim` is from config when present, else `hidden_size / num_attention_heads`. `max_pos` is `max_position_embeddings` in the **text** config (not the card’s marketing window). Llama 4 numbers are from ungated RedHatAI copies of `config.json` because Meta resolve URLs return 401 without a token.

| HF id | layers | hidden | q heads | kv heads | head_dim | max_pos (config) | Attention / extras |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3.8-27B` | 64 | 5120 | 24 | 4 | 256 | 262144 | Hybrid: `linear_attention` ×3 + `full_attention` (`full_attention_interval=4`). Linear: 16 k-heads / 48 v-heads, dim 128. GQA on full layers. `partial_rotary_factor=0.25`. MTP 1. VLM: read `text_config`. |
| `Qwen/Qwen3.8-2.4T-A95B` | 92 | 8192 | 64 | 4 | 256 | 262144 | MoE 512 experts, 10 routed + 1 shared, `moe_intermediate_size=2048`. Same 3+1 linear/full layout. Linear v-heads 128. |
| `Qwen/Qwen3.6-35B-A3B` | 40 | 2048 | 16 | 2 | 256 | 262144 | MoE 256 exp, 8 routed + 1 shared, inter 512. Hybrid linear/full. VLM `text_config`. |
| `Qwen/Qwen3.5-397B-A17B` | 60 | 4096 | 32 | 2 | 256 | 262144 | MoE 512 exp, 10 / tok, inter 1024. Hybrid linear/full. VLM `text_config`. |
| `Qwen/Qwen3-8B` | 36 | 4096 | 32 | 8 | 128 | 40960 | Dense GQA. `use_sliding_window=false`. |
| `Qwen/Qwen3-Coder-Next` | 48 | 2048 | 16 | 2 | 256 | 262144 | MoE 512 exp, 10 / tok + shared. Hybrid Gated DeltaNet + gated attn (`full_attention_interval=4`). `partial_rotary_factor=0.25`. |
| `google/gemma-4-31B-it` | 60 | 5376 | 32 | 16 | 256 | 262144 | Hybrid SWA 1024 + full (pattern 5 local / 1 global; last layer global). Card 256K. VLM `text_config`. |
| `google/gemma-4-26B-A4B-it` | 30 | 2816 | 16 | 8 | 256 | 262144 | MoE 128 exp, `top_k_experts=8`. SWA 1024 + full. `num_global_key_value_heads=2`. |
| `google/gemma-4-12B-it` | 48 | 3840 | 16 | 8 | 256 | 262144 | Dense hybrid SWA 1024 + full. Any-to-any (`gemma4_unified`). |
| `google/gemma-4-E4B-it` | 42 | 2560 | 8 | 2 | 256 | 131072 | Dense hybrid SWA 512 + full. Card 128K. |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | 48 | 5120 | 40 | 8 | 128 | **10485760** | MoE `num_local_experts=16`, `num_experts_per_tok=1`. `attention_chunk_size=8192`. VLM `text_config`. |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | 48 | 5120 | 40 | 8 | 128 | 1048576 | MoE 128 experts, top-1. Chunked attn 8192. |
| `meta-llama/Llama-3.3-70B-Instruct` | 80 | 8192 | 64 | 8 | 128 | 131072 | Dense GQA. |
| `meta-llama/Llama-3.1-8B-Instruct` | 32 | 4096 | 32 | 8 | 128 | 131072 | Dense GQA. |
| `meta-llama/Llama-3.2-3B-Instruct` | 28 | 3072 | 24 | 8 | 128 | 131072 | Dense GQA. RedHatAI FP8 copy used for config. |
| `deepseek-ai/DeepSeek-V4-Pro` | 61 | 7168 | 128 | 1 | 512 | 1048576 | CSA+HCA. `sliding_window=128`. `n_routed_experts=384`, 6 / tok + 1 shared, inter 3072. `q_lora_rank=1536`, `qk_rope_head_dim=64`. **Do not use GQA formula.** |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 43 | 4096 | 64 | 1 | 512 | 1048576 | Same family. 256 routed, 6 / tok, inter 2048. `q_lora_rank=1024`. |
| `deepseek-ai/DeepSeek-R1` | 61 | 7168 | 128 | 128* | MLA | 163840 | MLA: `kv_lora_rank=512`, `q_lora_rank=1536`, `qk_nope_head_dim=128`, `qk_rope_head_dim=64`, `v_head_dim=128`. 256 routed, 8 / tok + 1 shared. Native FP8. *`num_key_value_heads=128` is not MHA KV. |
| `moonshotai/Kimi-K3` | 93 | 7168 | 96 | 96 | MLA | 1048576 | Card: 69 KDA + 24 gated MLA; 1 dense layer. 896 exp, 16 / tok + 2 shared. `kv_lora_rank=512`, `q_lora_rank=1536`, `qk_nope=128`, `qk_rope=64`, `v_head_dim=128`. MXFP4 experts. VLM `text_config`. |
| `zai-org/GLM-5.2` | 78 | 6144 | 64 | 64 | 192 | 1048576 | MLA/DSA: `kv_lora_rank=512`, `q_lora_rank=2048`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`. 256 routed, 8 / tok + 1 shared. `first_k_dense_replace=3`. |
| `mistralai/Mistral-Small-4-119B-2603` | 36 | 4096 | 32 | 32 | 128 | **1048576** | Card says 256k. MLA: `kv_lora_rank=256`, `q_lora_rank=1024`, `qk_nope=64`, `qk_rope=64`, `v_head_dim=128`. 128 routed, 4 / tok + 1 shared. Native FP8. VLM `text_config`. |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | 40 | 5120 | 32 | 8 | 128 | 131072 | Dense GQA. `sliding_window=null`. VLM. |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | 40 | 5120 | 32 | 8 | 128 | 393216 | Dense GQA. Native FP8. VLM. |
| `openai/gpt-oss-120b` | 36 | 2880 | 64 | 8 | 64 | 131072 | MoE 128 local exp, 4 / tok. Alternating `sliding_attention` / `full_attention`, SWA **128**. MXFP4. |
| `openai/gpt-oss-20b` | 24 | 2880 | 64 | 8 | 64 | 131072 | MoE 32 local exp, 4 / tok. Same SWA/full pattern, SWA 128. |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | 88 | 4096 | 32 | 2 | 128 | 262144 | Hybrid Mamba-2 + MoE + attn (`hybrid_override_pattern`). 512 routed, 22 / tok + 1 shared. Card: default 256k, up to 1M via override. Mamba `ssm_state_size=128` — those layers are **not** transformer KV. |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 52 | 2688 | 32 | 2 | 128 | 262144 | Same hybrid family. 128 routed, 6 / tok. Card: BF16 on 1×H100 ~256k; 1M needs more GPUs. |
| `ibm-granite/granite-4.1-8b` | 40 | 4096 | 32 | 8 | 128 | 131072 | Dense GQA. |
| `microsoft/phi-4` | 40 | 5120 | 40 | 10 | 128 | 16384 | Dense GQA. |
| `microsoft/Phi-4-mini-instruct` | 32 | 3072 | 24 | 8 | 128 | 131072 | Dense GQA. `partial_rotary_factor=0.75`. |
| `allenai/Olmo-3-1125-32B` | 64 | 5120 | 40 | 8 | 128 | 65536 | Hybrid SWA 4096 + full (LLLG-style). |
| `CohereLabs/command-a-plus-05-2026-bf16` | 32 | 4096 | 128 | 8 | 128 | 200000 | MoE 128 exp, 8 / tok + 4 shared. Hybrid SWA 4096 + full (every 4th). VLM `text_config`. |
| `LGAI-EXAONE/EXAONE-4.5-33B` | 64 | 5120 | 40 | 8 | 128 | 262144 | Hybrid SWA 4096, pattern LLLG. VLM `text_config`. |
| `Qwen/Qwen3-Embedding-8B` | 36 | 4096 | 32 | 8 | 128 | 40960 | Same as Qwen3-8B backbone. Card: 32k, MRL dim ≤4096. |
| `Qwen/Qwen3-Reranker-4B` | 36 | 2560 | 32 | 8 | 128 | 40960 | Qwen3-4B backbone. Tied embeddings. |
| `BAAI/bge-m3` | 24 | 1024 | 16 | 16 | 64 | 8194 | Encoder; not decoder KV. |
| `ibm-granite/granite-embedding-small-english-r2` | 12 | 384 | 12 | 12 | 32 | 8192 | ModernBERT encoder. |
| `openai/whisper-large-v3` | enc 32 / dec 32 | d_model 1280 | 20 / 20 | — | 64 | src 1500 / tgt 448 | Encoder-decoder ASR. KV on decoder only; audio is encoder states. |
| `ibm-granite/granite-speech-4.1-2b` | 40 (text) | 2048 | 16 | 4 | 128 | 4096 | Granite decoder + speech encoder. |

**Config URLs (all retrieved 2026-08-19)**

- `https://huggingface.co/{id}/resolve/main/config.json` — 200 for every non-Llama id in the table.
- Llama 4 Scout / Maverick / 3.3-70B / 3.1-8B: `https://huggingface.co/RedHatAI/{same-name}/resolve/main/config.json`
- Llama 3.2-3B: `https://huggingface.co/RedHatAI/Llama-3.2-3B-Instruct-FP8/resolve/main/config.json` (baseline RedHatAI copy 401)
- Meta originals: `https://huggingface.co/meta-llama/.../resolve/main/config.json` → **HTTP 401** without `Authorization: Bearer <hf_token>` after gated acceptance.

### 1.3 Native precision and RedHatAI / official quants

Naming on `RedHatAI/*` (761 models on 2026-08-19):

| Suffix | Meaning |
|---|---|
| (no suffix) | BF16/FP16 baseline copy, often the validated reference |
| `-FP8-dynamic` | FP8 weights, dynamic activations |
| `-FP8-block` / `-FP8-BLOCK` | Block-scaled FP8 |
| `-FP8` | FP8 (scheme in that repo’s `quantization_config`) |
| `-NVFP4` | NVIDIA NVFP4 |
| `-NVFP4-FP8` | Mixed NVFP4 weights + FP8 |
| `-quantized.w4a16` | INT4 weights, 16-bit activations |
| `-quantized.w8a8` | INT8 W8A8 |
| `-INT4` | INT4 (scheme in card) |
| `-MXFP4xFP8_*` / `-MXFP4xMXFP8` | MXFP4/MXFP8 mixed (GLM-5.2) |
| `-speculator.eagle3` / `.dflash` / `.dspark` | Speculative-decoding draft, not a standalone base |
| `-essential` | gpt-oss trimmed variant |

| Base | Official / RedHatAI quant ids that exist (2026-08-19) |
|---|---|
| Qwen3.8-27B | `Qwen/Qwen3.8-27B-FP8`; `RedHatAI/Qwen3.8-27B`; `RedHatAI/Qwen3.8-27B-INT4`; `RedHatAI/Qwen3.8-27B-NVFP4` |
| Qwen3.8-2.4T-A95B | `Qwen/Qwen3.8-2.4T-A95B-FP8`; `RedHatAI/Qwen3.8-2.4T-A95B`; `-FP8`; `-NVFP4`; `-NVFP4-FP8` |
| Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B-FP8`; `RedHatAI/Qwen3.6-35B-A3B`; `-FP8`; `-FP8-dynamic`; `-NVFP4` |
| Qwen3.5-397B-A17B | `Qwen/Qwen3.5-397B-A17B-FP8`; `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4`; `RedHatAI/Qwen3.5-397B-A17B-FP8-dynamic` |
| Qwen3-8B | `RedHatAI/Qwen3-8B`; `-FP8-dynamic`; `-FP8-block`; `-NVFP4`; `-quantized.w4a16` |
| Qwen3-Coder-Next | `Qwen/Qwen3-Coder-Next-FP8`; `RedHatAI/Qwen3-Coder-Next-FP8-dynamic`; `-NVFP4` |
| Gemma 4 31B-it | `RedHatAI/gemma-4-31B-it`; `-FP8-dynamic`; `-FP8-block`; `-NVFP4` |
| Gemma 4 26B-A4B-it | `RedHatAI/gemma-4-26B-A4B-it`; `-FP8-dynamic`; `-NVFP4` |
| Gemma 4 12B-it | `RedHatAI/gemma-4-12B-it`; `-FP8-Dynamic`; `-NVFP4` |
| Gemma 4 E4B-it | `RedHatAI/gemma-4-E4B-it` (no FP8 sibling in this search) |
| Llama-4-Scout | `RedHatAI/Llama-4-Scout-17B-16E-Instruct`; `-FP8-dynamic`; `-FP8-block`; `-NVFP4`; `-quantized.w4a16` |
| Llama-4-Maverick | `RedHatAI/Llama-4-Maverick-17B-128E-Instruct`; `-FP8`; `-FP8-block`; `-NVFP4`; `-quantized.w4a16` |
| Llama-3.3-70B | `RedHatAI/Llama-3.3-70B-Instruct`; `-FP8-dynamic`; `-FP8-block`; `-NVFP4`; `-quantized.w4a16`; `-quantized.w8a8` |
| Llama-3.1-8B | `RedHatAI/Llama-3.1-8B-Instruct` (RHAIS table); `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8`; `-FP8-dynamic`; `-quantized.w4a16`; `-quantized.w8a8` |
| Llama-3.2-3B | `RedHatAI/Llama-3.2-3B-Instruct-FP8`; `-FP8-dynamic`; `-quantized.w8a8` |
| DeepSeek-V4-Flash | `RedHatAI/DeepSeek-V4-Flash`; `-BF16`; `-NVFP4-FP8` |
| DeepSeek-V4-Pro | `RedHatAI/DeepSeek-V4-Pro`; `-NVFP4-FP8` |
| DeepSeek-R1 | `RedHatAI/DeepSeek-R1-quantized.w4a16` (plus distill quants) |
| Kimi-K3 | `RedHatAI/Kimi-K3`; `-FP8-BLOCK`; `-NVFP4` |
| GLM-5.2 | `zai-org/GLM-5.2-FP8`; `nvidia/GLM-5.2-NVFP4`; `RedHatAI/GLM-5.2`; `-FP8`; `-NVFP4`; `-NVFP4-FP8`; `-MXFP4xFP8_BLOCK`; `-MXFP4xMXFP8` |
| Mistral-Small-4 | `mistralai/Mistral-Small-4-119B-2603-NVFP4`; `RedHatAI/Mistral-Small-4-119B-2603`; `-NVFP4` |
| Mistral-Small-3.1 | `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503`; `-FP8-dynamic`; `-quantized.w4a16`; `-quantized.w8a8` |
| Devstral-Small-2 | `RedHatAI/Devstral-Small-2-24B-Instruct-2512` |
| gpt-oss-120b / 20b | Native MXFP4. `RedHatAI/gpt-oss-120b`; `RedHatAI/gpt-oss-20b`; `*-speculator.eagle3` |
| Nemotron-3-Super | `nvidia/...-NVFP4`; `RedHatAI/...-BF16`; `-FP8`; `-NVFP4` |
| Nemotron-3.5-Lightning | `nvidia/...-NVFP4`; `RedHatAI/...-BF16`; `-FP8`; `-NVFP4` |
| granite-4.1-8b | `RedHatAI/granite-4.1-8b`; `-fp8` |
| phi-4 | `RedHatAI/phi-4`; `-FP8-dynamic`; `-quantized.w4a16`; `-quantized.w8a8` |
| Phi-4-mini | `RedHatAI/Phi-4-mini-instruct-FP8-dynamic`; `-quantized.w8a8` |
| Command A Plus | `RedHatAI/command-a-plus-05-2026-fp8`; `-w4a4` |
| whisper-large-v3 | `RedHatAI/whisper-large-v3-FP8-dynamic`; `-quantized.w4a16`; `-quantized.w8a8` |
| bge-m3 | `RedHatAI/bge-m3` |
| Qwen3-Embedding-8B | `RedHatAI/Qwen3-Embedding-8B` |

[src: https://huggingface.co/api/models?author=RedHatAI&search=..., retrieved 2026-08-19]; [src: https://huggingface.co/RedHatAI, retrieved 2026-08-19]

### 1.4 Attention-specific KV notes

| Family | What to feed the calculator |
|---|---|
| Llama 3.x, Granite 4.1, Qwen3 dense, Phi-4, Mistral Small 3.1 | Standard GQA. All layers full. |
| Llama 4 | GQA **plus** `attention_chunk_size=8192`. Scout `max_pos=10_485_760` is the RoPE limit, not a free 10M KV pool. |
| Gemma 4 | Only ~1/6 of layers are global (pattern 5 SWA + 1 full). SWA window 1024 (512 on E4B). Global layers may share KV (`num_global_key_value_heads` on A4B). Card: unified K/V on global layers. |
| Qwen3.5 / 3.6 / 3.8 / Coder-Next | Only every 4th layer is full attention. Other layers are linear / DeltaNet — **no transformer KV** (small conv/SSM state). |
| gpt-oss | Half the layers SWA 128, half full. MXFP4 is weights; KV precision is a serving choice (vLLM `--kv-cache-dtype`). |
| DeepSeek-R1 (MLA) | Per token per MLA layer ≈ `kv_lora_rank + qk_rope_head_dim` compressed cache, not `2 * n_kv * head_dim`. |
| DeepSeek-V4, Mistral Small 4, GLM-5.2, Kimi MLA layers | Same: use `kv_lora_rank` / CSA-HCA / DSA formula from the serving engine, not GQA. V4 also `sliding_window=128`. |
| Nemotron Super / Lightning | Most layers Mamba-2 or MoE-MLP. Only `*` / attention slots in `hybrid_override_pattern` hold transformer KV. Budget Mamba `ssm_state_size` separately. |
| Command A Plus, EXAONE 4.5, Olmo 3 | Hybrid SWA + full (every 4th full). SWA 4096. |
| Embeddings / Whisper | Not the decoder-only KV formula. Whisper: decoder KV over `max_target_positions=448`. |

---

## 2. Use-case → model recommendations

Scores below are **vendor-published** unless noted. Different harnesses (Claude Code vs OpenHands vs mini-SWE-agent) are not comparable. Do not treat them as a single leaderboard.

### Chatbot / Q&A

**Default:** `Qwen/Qwen3.8-27B` (or `Qwen/Qwen3.8-27B-FP8` / `RedHatAI/Qwen3.8-27B-NVFP4`).

Why this model: It is the Aug 2026 Hub-trending general instruct/VLM in the 30B class (1.01M monthly downloads, 11.3k likes on 2026-08-19), Apache-2.0, ungated, native 262k context with a documented YaRN path to 1M, hybrid linear+full attention that cuts KV versus a dense 27B, and it reports 61.7 SWE-bench Pro and 73.0 Terminal Bench 2.1 (Terminus) against other open 30B-class models on the same card. [src: https://huggingface.co/Qwen/Qwen3.8-27B, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/README.md, retrieved 2026-08-19]

**US-origin:** `google/gemma-4-31B-it` (Apache-2.0, ungated, 256k, multimodal) or `openai/gpt-oss-120b` if you need MXFP4-on-1×H100 and tool use. [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/README.md, retrieved 2026-08-19]

**Apache/MIT only:** unchanged (both defaults are Apache-2.0). Skip Llama 3.3/4.

### RAG assistant

**Default:** Generator `ibm-granite/granite-4.1-8b` or `Qwen/Qwen3.8-27B`; embed `Qwen/Qwen3-Embedding-8B`; rerank `Qwen/Qwen3-Reranker-4B`.

Why this model: Granite 4.1-8B is Apache-2.0, 131k context, and the card lists RAG, extraction, function-calling, and multilingual dialog as first-class intended uses — the right shape for a grounded assistant that must stay on one GPU. Qwen3-Embedding-8B is the Qwen card’s MTEB-multilingual #1 as of 2025-06-05 (score 70.58) with 32k / MRL dims 32–4096; pair with Qwen3-Reranker-4B (same family, `pipeline_tag=text-ranking`). If you need a battle-tested multilingual bi-encoder instead, `BAAI/bge-m3` (MIT, 8k) remains the Hub download leader in that class. [src: https://huggingface.co/ibm-granite/granite-4.1-8b/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/api/models/BAAI/bge-m3, retrieved 2026-08-19]

**US-origin:** Granite 4.1-8B + `ibm-granite/granite-embedding-small-english-r2` (or a larger Granite embedding if English-only latency matters). Gemma 4 31B as the generator if you need vision over retrieved pages.

**Apache/MIT only:** unchanged. Do not pick Llama 4 Scout just for 10M RoPE — the KV cost is not free, and the licence is not Apache.

### AI-assisted development

**IDE completion / FIM:** `ibm-granite/granite-4.1-8b` (card lists FIM) or `Qwen/Qwen3-Coder-Next` when you can spend ~80B-class weights for a 3B-active MoE.

**Chat / agent coding:** `Qwen/Qwen3-Coder-Next`.

Why this model: The card is explicit: 80B total / 3B active, 256k, non-thinking, trained for coding agents, ships a `qwen3_coder` tool-call parser for vLLM/SGLang, and Qwen publishes a SWE-bench Pro figure on the card (image + blog; numeric SWE-Pro on the README is a figure, not a typed table — **do not invent the percentage**). For a denser 24B coding VLM already in Red Hat’s March 2026 validated collection, use `mistralai/Devstral-Small-2-24B-Instruct-2512` (Apache-2.0, native FP8). [src: https://huggingface.co/Qwen/Qwen3-Coder-Next/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/collections/RedHatAI/red-hat-ai-validated-models-march-2026, retrieved 2026-08-19]

**US-origin:** `openai/gpt-oss-20b` for local/IDE (3.6B active, Apache-2.0, native function calling on the card) or `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` for a 3B-active agent coder. gpt-oss-120b if the IDE backend is a single H100. [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/README.md, retrieved 2026-08-19]

**Apache/MIT only:** Coder-Next, gpt-oss, Devstral Small 2, Granite 4.1. Not Llama.

### Agentic workflows

**Default:** `deepseek-ai/DeepSeek-V4-Flash-0731` when you can run a 284B/13B MoE; `Qwen/Qwen3.8-27B` when you cannot.

Why this model: Flash-0731 is MIT, 1M context, 13B active, and DeepSeek’s own table has it above the V4-Pro *preview* on Terminal Bench 2.1 (82.7 vs 72.1), DeepSWE (54.4 vs 12.8), and Toolathlon-Verified (70.3 vs 55.9) under their harness. That is a vendor self-report, but it is the reason to prefer Flash over Pro for agents unless you need Pro’s knowledge-heavy scores (V4-Pro-Max LiveCodeBench 93.5, SWE Verified 80.6, SWE Pro 55.4 on the Pro card). GLM-5.2 (MIT, 1M, SWE-bench Pro 62.1, Terminal Bench 2.1 Terminus-2 81.0) is the alternative if you want a single BF16 MoE and already run Z.ai stacks. Kimi K3 (2.8T/104B, 1M, native vision) is the long-horizon multimodal agent, but the licence is not Apache and the cluster footprint is large. [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/zai-org/GLM-5.2/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/moonshotai/Kimi-K3/raw/main/README.md, retrieved 2026-08-19]

**US-origin:** `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` (or FP8/NVFP4) — card targets agentic workflows / tool use / RAG; vendor SWE-Bench OpenHands 60.47. Smaller: `openai/gpt-oss-120b` (native function calling, web/python tools on the card) or Nemotron 3.5 Lightning NVFP4. [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/raw/main/README.md, retrieved 2026-08-19]

**Apache/MIT only:** Flash-0731 (MIT), GLM-5.2 (MIT), Qwen3.8-27B / Coder-Next / Mistral Small 4 (Apache), gpt-oss (Apache). Not Kimi K3, not Llama 4, not Nemotron Super (NVIDIA licence). Nemotron Lightning *is* OpenMDW-1.1 (permissive, not Apache/MIT).

### Summarisation / batch extraction

**Default:** `Qwen/Qwen3.6-35B-A3B` or `google/gemma-4-26B-A4B-it`.

Why this model: Batch extraction is bandwidth- and KV-bound, not SWE-bench-bound. Qwen3.6-35B-A3B is Apache-2.0, 3B active, 262k native (YaRN to ~1M), multimodal, and already has a high-download FP8/NVFP4 path (`RedHatAI/Qwen3.6-35B-A3B-NVFP4` at 1.77M downloads). Gemma 4 26B-A4B is the US/Apache twin (3.8B active, 256k, hybrid SWA). For long-document extract where 1M+ context is the requirement, use Llama 4 Scout (10M RoPE, gated, Llama 4 licence, EU multimodal ban) or DeepSeek-V4-Flash / GLM-5.2 / Kimi K3. [src: https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19]

**US-origin:** Gemma 4 26B-A4B-it or Nemotron 3 Super for very long tickets/docs.

**Apache/MIT only:** Qwen3.6 or Gemma 4. Scout fails this filter.

### Embeddings + reranking

**Default:** `Qwen/Qwen3-Embedding-8B` + `Qwen/Qwen3-Reranker-4B`.

Why this model: Same rationale as RAG: Qwen’s card claims MTEB multilingual 70.58 (2025-06-05) for the 8B embedder, instruction-aware, 100+ languages, MRL. The 4B reranker is the matching cross-encoder-style ranker (`pipeline_tag=text-ranking`). Fall back to `Qwen/Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B` when the embedder must share a GPU with the generator. `BAAI/bge-m3` (MIT) if you need a smaller encoder and mature bi-encoder tooling. [src: https://huggingface.co/Qwen/Qwen3-Embedding-8B/raw/main/README.md, retrieved 2026-08-19]

**US-origin:** `ibm-granite/granite-embedding-small-english-r2` (47.7M, 8k, Apache-2.0) for English; there is no US-origin model in this catalog that matches Qwen3-Embedding-8B’s multilingual MTEB claim.

**Apache/MIT only:** unchanged.

### Fine-tuning base models

**Default:** `Qwen/Qwen3-8B` (or `Qwen3-8B` base via `cardData.base_model`) for a permissive 8B; `ibm-granite/granite-4.1-8b` if you want IBM/Apache and InstructLab-shaped data; `allenai/Olmo-3-1125-32B` if you need fully open data/weights at 32B.

Why this model: Fine-tunes should start from a dense, Apache/MIT, ungated checkpoint whose config is ordinary GQA — not a 2.4T MoE or a gated Llama. Qwen3-8B is the highest-download Qwen3 dense instruct (15.8M downloads on 2026-08-19), Apache-2.0, 36 layers / GQA 32/8/128. Olmo 3 32B is Apache-2.0 with open training lineage (Allen AI). For a US 3B-active customization target, NVIDIA documents Lightning BF16 as the post-training starting point and NVFP4 as the deploy SKU. [src: https://huggingface.co/api/models/Qwen/Qwen3-8B, retrieved 2026-08-19]; [src: https://huggingface.co/allenai/Olmo-3-1125-32B, retrieved 2026-08-19]; [src: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/README.md, retrieved 2026-08-19]

**US-origin:** Olmo-3-1125-32B, Granite-4.1-8B, Llama-3.1-8B-Instruct (gated, Llama 3.1 licence), Phi-4 / Phi-4-mini (MIT), Lightning BF16.

**Apache/MIT only:** Qwen3-8B, Granite 4.1, Olmo 3, Phi-4, Lightning (OpenMDW, not Apache — exclude if the filter is SPDX Apache/MIT only).

### Speech (short)

`ibm-granite/granite-speech-4.1-2b` (Apache-2.0, US) for a Granite-stack ASR; `openai/whisper-large-v3` (Apache-2.0, 1.54B, FP16) as the generic ASR. RedHatAI ships Whisper FP8/INT4/INT8. [src: https://huggingface.co/openai/whisper-large-v3, retrieved 2026-08-19]; [src: https://huggingface.co/ibm-granite/granite-speech-4.1-2b, retrieved 2026-08-19]

### Edge / single-workstation

`google/gemma-4-E4B-it` (4.5B effective, any-to-any, Apache-2.0), `openai/gpt-oss-20b` (3.6B active, MXFP4, ~16 GB), `microsoft/Phi-4-mini-instruct` (3.8B, 131k, MIT), `meta-llama/Llama-3.2-3B-Instruct` (gated, Llama 3.2). [src: https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md, retrieved 2026-08-19]; [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/README.md, retrieved 2026-08-19]

---

## 3. Hugging Face lookup procedure

Official docs: Hub API overview [src: https://huggingface.co/docs/hub/en/api, retrieved 2026-08-19]; OpenAPI [src: https://huggingface.co/.well-known/openapi.md, retrieved 2026-08-19]; Python `list_models` filters [src: https://huggingface.co/docs/huggingface_hub/en/guides/search, retrieved 2026-08-19]; gated repos [src: https://huggingface.co/docs/hub/en/models-gated, retrieved 2026-08-19]; rate limits [src: https://huggingface.co/docs/hub/en/rate-limits, retrieved 2026-08-19].

Base: `https://huggingface.co`. Send `User-Agent`. Authenticated calls: `Authorization: Bearer hf_...`.

### 3.1 Search / list — `GET /api/models`

Query parameters that **worked in live calls on 2026-08-19**:

| Param | Effect | Tested value |
|---|---|---|
| `search` | Substring on id / metadata | `Qwen3.8-27B` |
| `author` | Namespace | `Qwen`, `RedHatAI`, `meta-llama` |
| `pipeline_tag` | Task | `text-generation`, `image-text-to-text`, `feature-extraction`, `text-ranking`, `automatic-speech-recognition` |
| `library` | Library | `transformers` |
| `filter` | Tag filter (repeatable) | `license:apache-2.0`, `license:mit` |
| `sort` | `downloads`, `likes`, `trendingScore`, `lastModified`, `createdAt` | all four used |
| `direction` | `1` asc, `-1` desc | `-1` |
| `limit` | Page size | `1`–`20` |
| `cardData` | Include model-card YAML | `true` |
| `full` | Include `siblings[]`, `sha`, `gated`, `lastModified` | `true` |
| `config` | Include compact `config` (architectures / model_type / tokenizer_config) | `true` |

Python equivalent: `HfApi.list_models(filter=..., author=..., search=..., num_parameters="min:6B,max:128B", sort="downloads", limit=...)` [src: https://huggingface.co/docs/huggingface_hub/en/guides/search, retrieved 2026-08-19].

Hub UI also exposes `other=vllm`. **Do not use it as a quality filter** — `GET /api/models?other=vllm&sort=downloads&direction=-1&limit=5` returned `sentence-transformers/all-MiniLM-L6-v2`, `google-bert/bert-base-uncased`, … (2026-08-19).

**Live results (2026-08-19):**

```
GET /api/models?pipeline_tag=text-generation&sort=downloads&direction=-1&limit=5
→ ["Qwen/Qwen3-0.6B","facebook/opt-125m","trl-internal-testing/tiny-Qwen2ForCausalLM-2.5","Qwen/Qwen3-8B","openai-community/gpt2"]
```

```
GET /api/models?filter=license:apache-2.0&pipeline_tag=text-generation&sort=downloads&direction=-1&limit=5
→ ["Qwen/Qwen3-0.6B","Qwen/Qwen3-8B","nvidia/Qwen3.6-35B-A3B-NVFP4","Qwen/Qwen2.5-7B-Instruct","unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"]
```

```
GET /api/models?sort=trendingScore&direction=-1&limit=5
→ Qwen/Qwen3.8-27B (10718), unsloth/Qwen3.8-27B-GGUF (1785), Qwen/Qwen3.8-2.4T-A95B (1031), ...
```

```
GET /api/models?search=Qwen3.8-27B&cardData=true&limit=1
→ id=Qwen/Qwen3.8-27B, cardData.license=apache-2.0, cardData keys=[library_name, license, pipeline_tag]
```

List payloads do **not** include `num_hidden_layers` / `num_key_value_heads`. Always follow with §3.2 + §3.3.

### 3.2 Model metadata — `GET /api/models/{namespace}/{repo}`

Ungated example, fields the skill should persist:

```
GET https://huggingface.co/api/models/Qwen/Qwen3.8-27B
```

Observed 2026-08-19:

```json
{
  "id": "Qwen/Qwen3.8-27B",
  "gated": false,
  "pipeline_tag": "image-text-to-text",
  "library_name": "transformers",
  "downloads": 1006235,
  "likes": 11333,
  "tags": [
    "transformers", "safetensors", "qwen3_5", "image-text-to-text",
    "conversational", "license:apache-2.0", "eval-results",
    "endpoints_compatible", "deploy:azure", "region:us"
  ],
  "cardData": { "license": "apache-2.0" },
  "safetensors": { "total": 27781427952, "parameters": { "BF16": 27781427952 } },
  "config": { "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"] }
}
```

Gated example:

```
GET https://huggingface.co/api/models/meta-llama/Llama-4-Scout-17B-16E-Instruct
→ gated="manual", cardData.license="other", cardData.license_name="llama4",
  safetensors.total=108641793536
```

Metadata **is** readable without a token. Weights and `resolve/main/config.json` are not.

`safetensors.total` is a tensor-element count, not “active params” and not always “vendor total params” (DeepSeek-V4-Flash card 284B vs HF ST 304B; gpt-oss MXFP4 U8 packing).

### 3.3 Architecture — `GET https://huggingface.co/{id}/resolve/main/config.json`

Also valid: `/raw/main/config.json`.

**Nested VLM pattern** (Gemma 4 31B-it, 2026-08-19):

```json
{
  "model_type": "gemma4",
  "architectures": ["Gemma4ForConditionalGeneration"],
  "text_config": {
    "hidden_size": 5376,
    "num_hidden_layers": 60,
    "num_attention_heads": 32,
    "num_key_value_heads": 16,
    "head_dim": 256,
    "max_position_embeddings": 262144,
    "sliding_window": 1024,
    "layer_types": ["sliding_attention", "...", "full_attention"]
  },
  "vision_config": {},
  "audio_config": {}
}
```

Walk, in order: `text_config` → `language_config` → `llm_config` → top-level. Same nest on Qwen3.5/3.6/3.8 VL, Llama 4, Mistral 3/4, Kimi K3, Command A Plus, EXAONE 4.5, Granite Speech.

### 3.4 Gated / private + token

1. User accepts the gate in the HF UI (or the skill opens the model page). Access is **per user**, not per org. [src: https://huggingface.co/docs/hub/en/models-gated, retrieved 2026-08-19]
2. Pass a token with read access:

```
Authorization: Bearer hf_xxx
GET https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/resolve/main/config.json
```

Without token, that URL returned **HTTP 401 Unauthorized** on 2026-08-19. Workaround used here: RedHatAI ungated copies of the same `config.json`.

Private repos: 401/404 without a token that has been granted access.

### 3.5 Rate limits

Three buckets over **5-minute** windows: Hub APIs, Resolvers (`/resolve/`), Pages. 429 + `RateLimit` / `RateLimit-Policy` headers. Anonymous: 500 API / 3,000 resolvers / 100 pages per 5 min per IP. Free user: 1,000 / 5,000 / 200. PRO: 2,500 / 12,000 / 400. Team org: 3,000 / 20,000 / 400. [src: https://huggingface.co/docs/hub/en/rate-limits, retrieved 2026-08-19] (table dated September 2025 on that page).

Skill policy: cache `config.json` and `api/models/{id}`; backoff on 429; prefer one `api/models/{id}` + one `resolve/.../config.json` per candidate, not unbounded trending scrapes.

### 3.6 What HF does **not** tell you

| Need | HF field? | Derive how |
|---|---|---|
| Country of origin | **No.** `region:us` is storage. | Org → country map (§1.1). |
| Real licence restrictions | `cardData.license` is often `other` or a short SPDX. | Fetch `LICENSE` / `cardData.license_link` / `license_name`. |
| MAU / MaaS / EU multimodal | **No** | Llama 4 / Qwen3.8-Max / Kimi K3 licence files + Meta AUP. |
| Active vs total (MoE) | **No** (ST is stored tensors) | Model card “X in total and Y activated”. |
| Tool calling quality | `conversational` ≠ tools | Card + vLLM `--tool-call-parser` + a live BFCL-style probe. **UNVERIFIED** as an HF field. |
| Fits 1×H100 | **No** | `safetensors.total` × bytes/param + KV from §1.2. |
| Red Hat validated | **No** on upstream repos | `RedHatAI` collections / RHAIS docs (§4). |

---

## 4. Red Hat AI relevance

**What `RedHatAI` publishes.** Third-party baselines and compressed checkpoints for vLLM / RHEL AI / RHOAI / AI Inference Server. Org card (2026-08-19): 761 models, 25 collections; validation via GuideLLM (capacity), LM Evaluation Harness (accuracy), vLLM (serving). Compression: FP8-dynamic, INT8, INT4, NVFP4, sparsity, speculators. Explicitly lists Llama, Mistral, Qwen, Gemma, DeepSeek. [src: https://huggingface.co/RedHatAI, retrieved 2026-08-19]; [src: https://www.redhat.com/en/products/ai/validated-models, retrieved 2026-08-19]

**Validated-models programme.** Monthly collections matching upstream vLLM cadence. Third-party models are **not** supported, indemnified, certified, or guaranteed by Red Hat Support. Capacity numbers are guidance. n+2 vLLM minor-version forward-compat “in good faith”. [src: https://www.redhat.com/en/products/ai/validated-models, retrieved 2026-08-19]

**Where to look.** HF collections + Red Hat Ecosystem Catalog + `registry.redhat.io/rhelai1/...` OCI / ModelCar images. [src: https://www.redhat.com/en/products/ai/validated-models, retrieved 2026-08-19]; [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.0/html/validated_models/red_hat_ai_validated_models, retrieved 2026-08-19]

**May 2026 validated collection** (updated 2026-08-17):  
`RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-{BF16,FP8,NVFP4}`, `RedHatAI/Qwen3.5-{397B-A17B,35B-A3B,122B-A10B}-FP8-dynamic`, `RedHatAI/Mistral-Small-4-119B-2603` (+ NVFP4), `RedHatAI/sarvam-105b-FP8-dynamic`, `RedHatAI/sarvam-30b-FP8-dynamic`. [src: https://huggingface.co/api/collections/RedHatAI/red-hat-ai-validated-models-may-2026, retrieved 2026-08-19]

**March 2026 validated collection:**  
`RedHatAI/Qwen3-Coder-Next-NVFP4`, `RedHatAI/MiniMax-M2.5`, `RedHatAI/Ministral-3-3B-Instruct-2512`, `RedHatAI/Devstral-Small-2-24B-Instruct-2512`, `RedHatAI/Phi-4-mini-instruct-FP8-dynamic`. [src: https://huggingface.co/api/collections/RedHatAI/red-hat-ai-validated-models-march-2026, retrieved 2026-08-19]

**RHAIS 3.0 product table** (older than the 2026 monthly collections; still the shipped OCI/ModelCar map for that release): Llama-4-Scout (INT4, FP8), Llama-4-Maverick (FP8), Mistral-Small-3.1-24B (INT4/INT8/FP8), Llama-3.3-70B, Llama-3.1-8B, granite-3.1-8b-instruct, phi-4, Qwen2.5-7B-Instruct, Mistral-Small-24B-2501, Mixtral-8x7B, granite-3.1-8b-base (INT4), granite-3.1-8b-starter-v2, Llama-3.1-Nemotron-70B, gemma-2-9b-it. AMD GPUs: FP8 W8A8 and GGUF only. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.0/html/validated_models/red_hat_ai_validated_models, retrieved 2026-08-19]

**Catalog overlap.** Nearly every §1 model except EXAONE, Olmo-3, Cohere Command A Plus (only fp8/w4a4, not in a monthly validated list), and BAAI/bge-m3-as-primary has a `RedHatAI/` sibling. Treat “exists on RedHatAI” ≠ “in this month’s validated collection”.

---

## 5. Filtering guidance

| User constraint | Primary signal | Implementation |
|---|---|---|
| US-origin only | Catalog `origin` / org map | Allow `google`, `meta-llama`, `openai`, `nvidia`, `ibm-granite`, `microsoft`, `allenai`. Deny `Qwen`, `deepseek-ai`, `moonshotai`, `zai-org`, `BAAI`, `LGAI-EXAONE`. `mistralai` = FR. `CohereLabs` = CA. `RedHatAI/*` inherits **upstream** origin (Llama stays US; Qwen stays CN). |
| No gated | `GET /api/models/{id}` → `gated` | Accept only `false` / `None`. `"manual"` and `"auto"` require a token + acceptance. Llama 3.x/4 fail this filter. |
| Apache/MIT only | `cardData.license` ∈ `{apache-2.0, mit}` **and** no custom `license_name` that overrides | Pass: Qwen3.8-27B, Qwen3.6, Qwen3.5-397B, Qwen3-8B, Coder-Next, Gemma 4, gpt-oss, Granite 4.1, Mistral Small 3.1/4, Devstral Small 2, DeepSeek V4/R1, GLM-5.2, Olmo 3, Phi-4, Command A Plus, Whisper, Qwen embed/rerank, bge-m3. Fail: Llama 3/4, Qwen3.8-2.4T (`qwen3.8-max`), Kimi K3, Nemotron Super (NVIDIA licence), EXAONE (NC). Lightning is OpenMDW-1.1 — fail a strict SPDX Apache/MIT check, pass a “permissive commercial” check. Always open `LICENSE` when licence is `other`. |
| Must fit 1×H100 80 GiB at FP8 | `safetensors.total` × 1 byte + KV | Comfortable if FP8 weights ≲ 60–70 GiB so KV remains. **Yes:** Qwen3.8-27B (~28 GB), Gemma 4 31B/26B/12B/E4B, Qwen3.6-35B, Qwen3-8B, Granite 4.1, Phi-4, gpt-oss-20b, gpt-oss-120b (**native MXFP4**, card: 1×80 GB), Lightning 30B, Llama 3.1 8B, Mistral Small 3.1 24B, Devstral 24B FP8, Coder-Next at NVFP4/FP8-dynamic (BF16 80B will not). **Tight:** Llama 3.3 70B FP8 (~70 GB). **No at FP8:** Scout 109B, Maverick 402B, Small 4 119B, V4-Flash 284B, V4-Pro 1.6T, Kimi 2.8T, GLM 753B, Qwen3.8-2.4T, Qwen3.5-397B, Command A 219B. Flash/Kimi/GLM need FP4/NVFP4 + many GPUs. |
| Needs ≥128K context | `text_config.max_position_embeddings` | ≥131072: Llama 3.x/4, Granite 4.1, Gemma 4 12/26/31B (262144), Qwen3.5/3.6/3.8, Coder-Next, V4, Kimi, GLM-5.2, Small 4, Nemotron Super/Lightning, Command A (200000), EXAONE, Phi-4-mini, gpt-oss (131072). **Fail:** Qwen3-8B (40960), Phi-4 (16384), Olmo-3 (65536), Gemma 4 E4B (131072 — *passes*), Whisper (448), Granite Speech (4096), bge-m3 (8194). Prefer config over the card (Small 4 card 256k vs config 1M; Nemotron Super card 1M vs config 256k default). |
| Needs tool calling | Not an HF field | Prefer cards that document tools: gpt-oss, Qwen3-Coder-Next (`--tool-call-parser qwen3_coder`), Granite 4.1, Nemotron Super/Lightning, Mistral Small 4, Qwen3.8, DeepSeek V4, GLM-5.2, Kimi K3. Then verify with the engine parser. `tags` containing only `conversational` is insufficient. |

**Recommended lookup pipeline for the skill**

1. If the user named a model: `GET /api/models/{id}` + `resolve/main/config.json` (token if `gated`).
2. Else search: `pipeline_tag` + `author` and/or `search` + `filter=license:...` + `sort=downloads|trendingScore` + `cardData=true` + `limit=25`.
3. Drop gated if requested; map `author` → country; drop `license=other` unless `LICENSE` parsed as acceptable.
4. Unnest `text_config`; compute GQA vs MLA vs hybrid KV; estimate FP8 weight bytes from `safetensors.total` or vendor total.
5. If Hub is down or gated/tokenless: use this catalog.

---

## Confidence & gaps

**Solid**

- Live Hub IDs, `gated`, SPDX/`license_name`, `safetensors.total`, downloads for every catalog row (API, 2026-08-19).
- `config.json` architecture for every row; Llama via RedHatAI copies after Meta 401.
- Licence *text* for Qwen3.8-Max, Kimi K3, Llama 4, Llama 3.3, EXAONE NC, gpt-oss Apache + USAGE_POLICY, OpenMDW-1.1, NVIDIA Nemotron Open Model (commercial + NOTICE).
- RedHatAI org, naming suffixes, May/March 2026 validated collections, RHAIS 3.0 OCI table.
- HF list/detail/config/gated/rate-limit behaviour, tested.
- Vendor total/active for Qwen3.8-Max, Qwen3.6, Coder-Next, Gemma 4, DeepSeek V4, Kimi K3, Mistral Small 4, gpt-oss, Nemotron Super/Lightning.

**Shaky**

- Vendor benchmark tables (SWE-bench Pro, Terminal Bench, DeepSWE, GPQA) — different harnesses; quoted only from first-party cards.
- Gemma 4 “A4B” vs card **3.8B active** — trust the card, keep the id.
- DeepSeek-V4-Pro Hub card is still the April preview; `DeepSeek-V4-Pro-0813` is the later official SKU (not fully catalogued here).
- Mistral Small 4 / Nemotron Super **card context vs config max_pos**.
- Qwen3-Embedding MTEB 70.58 is dated **2025-06-05** on the card; 2026 MTEB rank **UNVERIFIED**.
- Command A Plus and Cohere HQ (CA) not re-verified on a 2026 Cohere legal page.
- OpenAI / NVIDIA / IBM / Microsoft / Google street HQ not re-fetched; country from licence/card is enough for the filter.
- Nemotron Super “Trustworthy AI” extra use limits: pointed at NVIDIA terms, not line-parsed in full.

**Not found / UNVERIFIED**

- GLM-5.2 official **active** parameter count (753.3B stored tensors only).
- Command A Plus official active-parameter count.
- Independent (non-vendor) Aug 2026 SWE-bench / LiveCodeBench / Aider / BFCL / Arena scores for the new 2026 checkpoints.
- A single current RHOAI “supported models” table that includes Qwen3.8 / Gemma 4 / Kimi K3 — only monthly HF collections + the older RHAIS 3.0 table.
- HF API field for country of origin or tool-calling support.
- Exact Llama 4 Scout/Maverick vendor “109B/402B” wording from Meta’s own blog in this pass (used HF ST + id).
- Whether Gemma 4 Apache 2.0 is subject to additional Google prohibited-use terms beyond the Apache text — the published licence page is Apache 2.0; prohibited-use extras **UNVERIFIED**.
