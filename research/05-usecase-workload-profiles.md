# Use-case workload profiles, concurrency models, and sizing interview

Retrieved and prepared 2026-08-19.

## How to use this report

An LLM sizing input is a distribution, not a single context-window number: record input sequence length (ISL), output sequence length (OSL), arrival rate, in-flight sequences, and latency percentiles together. NVIDIA defines ISL as the complete prompt—including system instructions, history, reasoning content, and RAG context—and OSL as generated tokens; the maximum context bounds input plus generated output. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html, retrieved 2026-08-19]

`A:` means **ASSUMPTION for first-pass sizing; replace with measured p50/p95/p99 telemetry before purchase**. A number carrying `A:` is deliberately not represented as published telemetry. `UNVERIFIED` means the requested fact could not be established from a primary source.

“Prefill:decode” below is the **token-count ratio ISL:OSL**, not a compute-time ratio. Prefill processes the prompt and decode emits tokens incrementally; long prompts primarily raise TTFT while long outputs raise generation time and KV-cache occupancy. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]

“Concurrent request” means a request currently running in or waiting for the inference scheduler, not a licensed, logged-in, or browser-open human. vLLM exposes `num_requests_running`, `num_requests_waiting`, prompt-token, generation-token, KV-cache-usage, and prefix-cache counters, which are the measurements to calibrate after launch. [src: https://docs.vllm.ai/en/v0.12.0/design/metrics/, retrieved 2026-08-19]

## Evidence anchors and limits

- LMSYS-Chat-1M contains one million real-world conversations and reports an average of `2.0` turns, `69.5` prompt tokens, and `214.5` response tokens. This is a useful public-chat floor, not an enterprise RAG or agent distribution. [src: https://huggingface.co/datasets/lmsys/lmsys-chat-1m, retrieved 2026-08-19]
- Microsoft's Azure LLM inference trace records production timestamps, context tokens, and generated tokens from multiple services over 2024-05-10 through 2024-05-19, but hides prompt content for privacy; therefore it supports distribution-driven benchmarking but cannot identify use-case-specific defaults. [src: https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md, retrieved 2026-08-19]
- NVIDIA publishes a RAG customer-service load shape of `256` ISL / `256` OSL, concurrency `300`, TTFT p90 at or below `2 s`, and end-to-end latency below `20 s`; it also treats the LLM, embedding, and reranking services as independently scalable components. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19]
- NVIDIA's enterprise NIM methodology uses a `2,000:200` summarization workload and reports model, precision, GPU, pod count, concurrency, output TPS, and TTFT together. [src: https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/performance-and-scale-methodology.html, retrieved 2026-08-19]
- GitHub's Accenture study found about `30%` suggestion acceptance, `67%` of participants using Copilot at least five days per week, and mean use on `3.4` days per week; it does **not** publish suggestions or model calls per active developer-hour. [src: https://github.blog/news-insights/research/research-quantifying-github-copilots-impact-in-the-enterprise-with-accenture/, retrieved 2026-08-19]
- Anthropic reports that agents use about `4x` the tokens of chat and multi-agent systems about `15x`; token use alone explained `80%` of observed BrowseComp performance variance, and token use, tool calls, and model choice together explained `95%`. [src: https://www.anthropic.com/engineering/multi-agent-research-system, retrieved 2026-08-19]
- OpenAI describes an agent turn as potentially containing many inference/tool iterations, states that a turn could make hundreds of tool calls, and explains that every subsequent request carries growing conversation history until compaction. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]
- By May 2026, `70.2%` of sampled individual Codex users had made at least one request estimated to exceed one hour of human work; by June 2026, OpenAI's 99th-percentile internal users regularly generated more than `60` hours of agent turns per day across parallel agents. These figures establish long horizon and fan-out, not a server-side model-call count. [src: https://openai.com/index/how-agents-are-transforming-work/, retrieved 2026-08-19]
- **UNVERIFIED:** no first-party per-user token/request distribution was found for Cursor Agent, Continue, or Red Hat Developer Lightspeed. Do not turn product seats into request concurrency without telemetry.

## Workload profiles

### Profile dimensions and service objectives

Every `A:` value in the following tables is a calculator default, not a statement that most deployments exhibit that value. A: percentile targets are p95 unless a cited source explicitly uses another percentile.

| Use case | Typical ISL / OSL per model call | Total context or work unit | Turns / calls and rate | Latency or deadline | Prefill:decode | Burst and prefix-cache potential |
|---|---|---|---|---|---|---|
| Internal chatbot / Q&A | A: `1,000 / 250` tokens; public-chat evidence is much shorter at `69.5 / 214.5` mean tokens. [src: https://huggingface.co/datasets/lmsys/lmsys-chat-1m, retrieved 2026-08-19] | A: `4k–8k` tokens/session | A: `4` turns/session; `4` requests/active-user-hour | A: TTFT `≤2 s`; `≥20 tok/s/user` | A: `4:1` | A: moderate office-hour burst; `20–50%` token-level prefix hit potential if system/policy text is an exact stable prefix. vLLM only reuses shared prefixes. [src: https://docs.vllm.ai/en/v0.10.1/features/automatic_prefix_caching.html, retrieved 2026-08-19] |
| RAG knowledge assistant | A: `6,000 / 300` tokens after retrieval | A: `16k–32k` tokens/session | A: `5` turns; `3` requests/active-user-hour | A: TTFT `≤3 s`; `≥20 tok/s/user` | A: `20:1` | A: bursty after meetings/log-in; `10–40%` hit potential because the system prompt is shared but retrieved chunks vary. Red Hat AutoRAG searches chunk sizes `1,024/2,048` characters, overlaps `128/256` characters, and top-k `3/5/10`, showing why retrieved context must be counted. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html/working_with_autorag/autorag-configuration-parameters_autorag, retrieved 2026-08-19] |
| Customer-facing support bot | Published benchmark anchor: `256 / 256` tokens; A: production envelope `256–2,000 / 128–400`. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19] | A: `4k–8k` tokens/contact | A: `8` turns/contact; `8` requests/active-user-hour | Published target anchor: TTFT p90 `≤2 s`, end-to-end `<20 s`; A: `≥20 tok/s/user`. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19] | Published anchor `1:1`; A: up to `5:1` with policies/RAG. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19] | A: high burst/flash-event risk; `40–70%` prefix potential for stable brand, safety, and workflow instructions, lower when customer history leads the prompt. |
| IDE inline completion / FIM | A: `1,500 / 64` tokens | A: `2k–8k` per stateless request; keep the suffix as well as prefix | A: one model call/suggestion; `30` requests/active-developer-hour | A: TTFT `≤300 ms`; `≥50 tok/s/user`; cancel obsolete requests | A: `24:1` | A: keystroke bursts and high cancellation; `30–70%` hit potential for repository policy and recently repeated file prefix. StarCoder2 provides `3B/7B/15B` FIM-trained variants with a `16,384`-token context, supporting the small, specialized model pattern. [src: https://huggingface.co/docs/transformers/model_doc/starcoder2, retrieved 2026-08-19] |
| Developer chat / explain | A: `6,000 / 500` tokens | A: `16k–64k` tokens/session | A: `6` turns; `4` requests/active-developer-hour | A: TTFT `≤2 s`; `≥25 tok/s/user` | A: `12:1` | A: workday burst; `20–60%` potential when repository instructions and attached files remain stable. |
| Agentic coding | A: `32,000 / 1,000` tokens per inference pass | A: `100k–200k` logical task context before/through compaction; OpenAI confirms prompt growth and automatic compaction, while Anthropic describes saving state before a `200,000`-token truncation point in its research agent. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19] [src: https://www.anthropic.com/engineering/multi-agent-research-system, retrieved 2026-08-19] | A: `15–60` model calls/human task, `0.5` tasks/active-developer-hour, A: `2` simultaneous inference paths during fan-out | A: TTFT `≤5 s`; `≥15 tok/s/path`; task deadline `10–60 min` | A: `32:1` per pass | A: highly bursty at task start/test failures; `60–95%` within-thread prefix potential if history is append-only. OpenAI says an old prompt is intentionally an exact prefix of the next request, but tool/model/sandbox changes can cause misses. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19] |
| Agentic workflows: planning, tools, MCP | A: `16,000 / 1,000` tokens per model call | A: `32k–128k` tokens/task | A: `6–30` model calls/task; `1` task/active-user-hour; A: `3` parallel paths for breadth-first work | A: TTFT `≤5 s`; `≥15 tok/s/path`; task deadline `5–30 min` | A: `16:1` | A: event-driven bursts; `30–80%` potential if tool schemas/system prompt stay fixed. Anthropic reports five MCP servers totaling `58` tools can consume about `55k` tokens before optimization and that a five-tool natural-language workflow entails five inference passes. [src: https://www.anthropic.com/engineering/advanced-tool-use, retrieved 2026-08-19] |
| Document summarisation / extraction, batch | Published benchmark anchor `2,000 / 200`; A: enterprise documents `8,000 / 500` after chunking. [src: https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/performance-and-scale-methodology.html, retrieved 2026-08-19] | A: `8k–64k` per document/chunk group | A: one pass/item unless map-reduce; rate is documents/hour, not users | A: complete `10,000` documents in `2 h`; no interactive TTFT SLO | Published anchor `10:1`; A: `16:1` long-document case. [src: https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/performance-and-scale-methodology.html, retrieved 2026-08-19] | A: scheduled batch spikes; `20–80%` prefix potential when the extraction schema/instructions precede each variable document. |
| Classification / routing | A: `512 / 16` tokens, structured label only | A: `≤2k` tokens/event | One pass/event; rate is events/s | A: end-to-end `≤250 ms` for synchronous routing, or finish queue inside `1 h` | A: `32:1` | A: event bursts; `80–99%` prefix potential if a stable rubric and label schema precede input. |
| Embeddings + vector search | A: query `32–128` tokens; ingestion chunk `256–1,024` tokens; no autoregressive OSL | Per-item limit depends on model: multilingual-e5-large uses `512`-token truncation, while BGE-M3 supports `8,192` tokens. [src: https://huggingface.co/intfloat/multilingual-e5-large, retrieved 2026-08-19] [src: https://huggingface.co/BAAI/bge-m3, retrieved 2026-08-19] | One embedding call/query or chunk; A: `10` searches/active-user-hour; ingestion measured in chunks/s | A: query embedding + vector lookup `≤100 ms`; A: ingestion batch deadline `4 h` | Prefill-only encoder; decode N/A | Query bursts plus large ingestion waves; autoregressive KV-prefix hit N/A. NVIDIA identifies embedding and vector indexing as separate ingestion bottlenecks. [src: https://developer.nvidia.com/blog/deploying-retrieval-augmented-generation-applications-on-nvidia-gh200-delivers-accelerated-performance/, retrieved 2026-08-19] |
| Image / vision understanding | A: `1–4` images plus `256–2,000` text-equivalent input tokens / `200` output tokens. Gemma 3 encodes each normalized image as `256` tokens. [src: https://ai.google.dev/gemma/docs/core/model_card_3, retrieved 2026-08-19] | A: `2k–16k` tokens/request/session | A: `1–4` turns; `2` requests/active-user-hour | A: TTFT `≤5 s`; `≥15 tok/s/user` | A: `5:1` text-equivalent, plus vision encoder cost | A: upload bursts; `10–40%` prefix potential because instructions may repeat but images differ. vLLM tracks multimodal cache queries/hits separately. [src: https://docs.vllm.ai/en/v0.12.0/design/metrics/, retrieved 2026-08-19] |
| Speech, short transcription/understanding | For Whisper, input is audio, not LLM text tokens: `30 s` windows; A: `15 s` clip and `50–100` output text tokens. Whisper uses a sliding `30 s` window. [src: https://github.com/openai/whisper/blob/main/README.md, retrieved 2026-08-19] | One audio clip/window; A: `4–12` utterances/session | A: `120` chunks/active-stream-hour for `30 s` windows | A: batch real-time factor `≤0.5`; streaming partial result `≤1 s` | N/A for encoder-decoder audio; report audio seconds and output tokens separately | A: call-start bursts; text KV-prefix caching N/A. Gemma 3n is a different multimodal design that encodes audio at `6.25 tokens/s`, illustrating why model-specific audio accounting is required. [src: https://ai.google.dev/gemma/docs/gemma-3n/model_card, retrieved 2026-08-19] |
| Fine-tuning | A: training sequence `2k–8k` tokens; no TTFT/OSL | Dataset tokens × epochs; report train/validation split, global batch, gradient accumulation, checkpoints | One job; A: `4` jobs/night; user-session metrics N/A | A: overnight `≤8 h`, or project deadline | N/A; training forward/backward, not prefill/decode serving | Scheduled jobs; prefix cache N/A. Training memory includes parameters, gradients, optimizer states, and activations and varies with dtype, sequence length, and batch. [src: https://huggingface.co/docs/peft/main/developer_guides/memory_efficient_training, retrieved 2026-08-19] |

### Peak-concurrent-to-total-population defaults

These ratios use Little's-law-derived `C/N = a × r × W / 3,600`, where `a` is the peak active fraction, `r` is model requests per active user-hour, and `W` is mean model-request residence time in seconds. [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19] Agent rows additionally include model calls per task and a fan-out burst factor. All numbers in this table are `A:` assumptions and should never override an observed arrival trace.

| Use case | Peak active fraction | Request residence time | Raw in-flight / total population | Planning interpretation |
|---|---:|---:|---:|---|
| Internal chatbot | A: `10%` | A: `12 s` | A: `0.13%` | About A: `13` in-flight requests per `10,000` people before headroom. |
| RAG assistant | A: `10%` | A: `18 s` | A: `0.15%` | About A: `8` per `5,000`. |
| Customer support | A: `15%` | A: `14.75 s` | A: `0.49%` | About A: `98` per `20,000`; event spikes can dominate this estimate. |
| IDE inline FIM | A: `25%` | A: `1.56 s` | A: `0.33%` | About A: `1.3` per `400`; cancellation traffic must still be load-tested. |
| Developer chat | A: `15%` | A: `21.96 s` | A: `0.37%` | About A: `1.5` per `400`. |
| Agentic coding | A: `15%`, `0.5` tasks/h, `30` calls/task, `2x` burst fan-out | A: `55 s`/call | A: `6.88%` after fan-out | About A: `27.5` in-flight model calls per `400` developers before headroom. |
| Agentic workflow | A: `10%`, `1` task/h, `12` calls/task, `3x` burst fan-out | A: `30 s`/call | A: `3.00%` after fan-out | About A: `6` calls per `200` users before headroom. |
| Embedding search | A: `10%` | A: `0.10 s` | A: `0.0028%` | Query embedding alone; vector DB latency/capacity is a separate tier. |
| Image understanding | A: `5%` | A: `10 s` | A: `0.028%` | About A: `0.56` per `2,000`; minimum HA replicas may govern. |
| Short speech chunks | A: `5%` simultaneously streaming | A: `3 s` compute per `30 s` chunk | A: `0.50%` | About A: `5` active chunk computations per `1,000` enrolled users. |
| Batch summarization, classification, ingestion, fine-tuning | N/A | N/A | N/A | Size work in system from item arrival rate and residence/deadline, not a human ratio. [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19] |

### Model-class defaults

| Use case | First-pass model class | Capability gate that must be tested |
|---|---|---|
| Internal Q&A | A: dense instruction model `7B–14B`; move to A: `20B–70B` only if the task evaluation requires it. Granite 3.3 8B is an Apache-2.0, `128k`-context example supporting QA and multilingual dialog. [src: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct, retrieved 2026-08-19] | Instruction following, safety, languages; tool calling optional. |
| RAG assistant | A: `8B–32B` instruction model plus a dedicated A: `0.1B–0.6B` embedder and optional reranker. BGE-M3 is a `1,024`-dimension, `8,192`-token example; Red Hat recommends it for AutoRAG and reports about `1.1 GB` fp16 memory. [src: https://huggingface.co/BAAI/bge-m3, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html/working_with_autorag/autorag-configuration-parameters_autorag, retrieved 2026-08-19] | Grounded answer quality, citations, multilingual retrieval, structured output; tool calling only for dynamic retrieval/actions. |
| Customer support | A: `8B–32B`, with a smaller classifier/router and separate embedding/reranker when RAG is used | Reliable tool schemas for CRM/order/ticket actions, refusal policy, PII controls, language coverage. |
| IDE inline FIM | A: specialized `1B–7B` code/FIM model; A: `15B–22B` when quality outweighs latency. StarCoder2's sizes and FIM training are primary-source examples. [src: https://huggingface.co/docs/transformers/model_doc/starcoder2, retrieved 2026-08-19] | FIM tokens/template, low-latency serving, repository languages; conversational tool calling not required. |
| Developer chat | A: code-instruct `8B–32B`, A: `16k–64k` served context | Code reasoning, repository languages, structured diffs; tools optional. |
| Agentic coding | A: reasoning/code model `20B–120B` total parameters or MoE with A: `32k–128k+` served context | Native/validated tool calling, structured outputs, long-horizon code evaluation, compaction, parallel-agent harness. OpenAI's `gpt-oss-20b` is an Apache-2.0 example with `21B` total/`3.6B` active parameters and documented function calling/agentic use. [src: https://huggingface.co/openai/gpt-oss-20b, retrieved 2026-08-19] |
| General agentic workflows | A: `8B–70B`; use the smallest model that passes tool-selection and task-success evaluations | Tool calling is required; test schema count, tool-choice accuracy, loop termination, and parallelism. Granite 3.3 8B explicitly lists function calling. [src: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct, retrieved 2026-08-19] |
| Batch summarization / extraction | A: `3B–14B` for bounded extraction; A: `20B–70B` for difficult reasoning or long synthesis | Maximum served context, JSON/schema validity, factuality; tools usually not required. Granite 3.3 8B explicitly lists summarization, extraction, classification, and long-context tasks. [src: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct, retrieved 2026-08-19] |
| Classification / routing | A: encoder or specialized model `0.1B–1B`; A: generative `1B–8B` only for open-set reasoning | Label accuracy/calibration and structured output; no tool calling. FunctionGemma is a `270M`, `32k`-context foundation for task-specific function routing but is intended to be fine-tuned rather than used as direct dialogue. [src: https://ai.google.dev/gemma/docs/functiongemma/model_card, retrieved 2026-08-19] |
| Embeddings | A: `0.1B–0.6B` encoder; A: CPU for low QPS and GPU for ingestion/high QPS | Language/domain retrieval evaluation, dimension, sequence limit, and vector-DB compatibility. EmbeddingGemma is `300M`, has a `2k` maximum input, and emits `768` dimensions with `512/256/128` truncation options. [src: https://ai.google.dev/gemma/docs/embeddinggemma/model_card, retrieved 2026-08-19] |
| Vision | A: `4B–12B` multimodal model; A: larger class only if visual reasoning evaluation requires it | Image count/resolution/tokenization, OCR/chart accuracy, supported languages. Llama 3.2 Vision offers `11B` and `90B` variants with `128k` context; its image+text support is officially English-only. [src: https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct, retrieved 2026-08-19] |
| Speech | A: Whisper `small`/`turbo` for throughput, `large` when accuracy testing requires it | Word error rate by language/accent, diarization, timestamps, streaming. OpenAI lists `39M–1,550M` parameters and about `1–10 GB` VRAM across Whisper sizes, with `turbo` at `809M` and about `6 GB`. [src: https://github.com/openai/whisper/blob/main/README.md, retrieved 2026-08-19] |
| Fine-tuning | A: begin with LoRA/QLoRA on the selected inference model; use full SFT only when evaluation proves adapter methods insufficient | Dataset quality, sequence length, effective batch, epochs, checkpointing, and evaluation. NVIDIA estimates LoRA minima of `40 GB` for `7–8B`, `80 GB` for `13B`, and `2 × 80 GB` for `70B`; full fine-tuning minima are substantially larger. [src: https://docs.nvidia.com/nemo-platform/documentation/customizer-reference/manage-customization-jobs/training-configuration, retrieved 2026-08-19] |

### Why agentic coding is materially heavier than chat

1. A chat turn normally performs one inference pass, while the Codex loop appends each tool result and re-invokes the model until it stops requesting tools; OpenAI states one turn may contain many iterations and potentially hundreds of tool calls. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]
2. Each later pass contains prior messages and tool results, so prompt length grows across the task; OpenAI calls the unoptimized transfer pattern quadratic and relies on exact-prefix caching and compaction. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]
3. Tool definitions and results can be a workload themselves: Anthropic observed `50,000+` context tokens from MCP definitions/results, with one five-server example using about `55k` tokens and an observed unoptimized maximum of `134k` tool-definition tokens. [src: https://www.anthropic.com/engineering/advanced-tool-use, retrieved 2026-08-19]
4. Parallel subagents create separate contexts and simultaneous model calls. Anthropic reports about `4x` chat token use for agents and `15x` for multi-agent systems; its research orchestrator can spawn an arbitrary number of subagents. [src: https://www.anthropic.com/engineering/multi-agent-research-system, retrieved 2026-08-19]
5. Real use is long-horizon: OpenAI reports agents operating for minutes or hours and 99th-percentile internal users producing more than `60` hours of agent turns per day across parallel agents. [src: https://openai.com/index/how-agents-are-transforming-work/, retrieved 2026-08-19]

Sizing consequence: treat the human prompt as a **task arrival**, then estimate model calls/task, the distribution of ISL/OSL for every pass, simultaneous subagents, cache-hit tokens, and task-start burstiness. `A: 15–60` model calls/task and `A: 2x` fan-out are conservative interview defaults, not product telemetry.

## Concurrency mathematics

### Definitions and equations

Little's law is `L = λW`: mean work in the system equals effective arrival rate times mean residence time, under the law's stationarity/finite-mean conditions. [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19]

Use these calculator equations derived from Little's law: [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19]

```text
lambda_peak = N_total * active_fraction_peak * requests_per_active_user_hour / 3600
C_raw       = lambda_peak * W_seconds
C_plan      = ceil(C_raw * H_burst)

# When only a daily total is known:
lambda_peak = requests_per_day / active_seconds_per_day * peak_to_mean_multiplier

# Agent task traffic:
lambda_calls = N_total * active_fraction_peak * tasks_per_active_user_hour
               * model_calls_per_task / 3600
C_agent_raw  = lambda_calls * W_model_call_seconds * fanout_burst_factor
```

`H_burst = A: 1.30` is a first-pass `30%` uncertainty/burst reserve. It is **not** a published universal standard and does not guarantee survival of a replica or node failure. Calculate failure capacity separately as `required healthy capacity / (replicas - failed_replicas)` and retain at least A: `2` serving replicas when high availability is required.

For streamed generation, estimate `W ≈ TTFT + (OSL - 1) / user_TPS`; NVIDIA defines end-to-end latency as TTFT plus generation time and defines inter-token latency as `(e2e - TTFT)/(output tokens - 1)`. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]

Do not count external tool execution as GPU request residence if the serving engine has completed the tool-call response and released the sequence. Count the next inference call when the tool result returns; preserve the whole agent task only for application-level concurrency and sandbox/CPU/storage sizing. OpenAI's loop explicitly alternates inference, tool execution, append, and re-query. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]

Use an observed one-minute or five-minute peak arrival distribution when available; do not apply both an observed peak and an assumed active/diurnal multiplier. Kubernetes HPA is an intermittent control loop—documented with a default `15 s` sync period—so a fast burst can arrive before new replicas are ready. [src: https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/, retrieved 2026-08-19]

### Worked examples

All workload inputs and the `1.30` headroom factor below are `A:` assumptions; arithmetic is deterministic from those assumptions. “Plan” is in-flight work to benchmark, not a GPU count.

| Use case | Inputs | Calculation | Result |
|---|---|---|---:|
| Internal chatbot | A: `10,000` people × `10%` peak active × `4 req/h` × `12 s` | `C=10,000×.10×4×12/3,600`; plan `ceil(C×1.30)` | A: `13.33` raw; `18` plan |
| RAG assistant | A: `5,000` × `10%` × `3 req/h` × `18 s` | `C=5,000×.10×3×18/3,600` | A: `7.5` raw; `10` plan |
| Customer support | A: `20,000` addressable users × `15%` × `8 req/h` × `14.75 s` | `C=20,000×.15×8×14.75/3,600` | A: `98.33` raw; `128` plan |
| IDE FIM | A: `400` developers × `25%` × `30 req/h` × `1.56 s` | `C=400×.25×30×1.56/3,600` | A: `1.30` raw; `2` plan |
| Developer chat | A: `400` × `15%` × `4 req/h` × `21.96 s` | `C=400×.15×4×21.96/3,600` | A: `1.46` raw; `2` plan |
| Agentic coding | A: `400` × `15%` × `0.5 tasks/h` × `30 calls/task` × `55 s` × `2` fan-out burst | `C=400×.15×.5×30×55×2/3,600` | A: `27.5` raw calls; `36` plan |
| Agentic workflows | A: `200` × `10%` × `1 task/h` × `12 calls/task` × `30 s` × `3` fan-out burst | `C=200×.10×1×12×30×3/3,600` | A: `6` raw calls; `8` plan |
| Batch summarization | A: `10,000` documents / `7,200 s` deadline × `45 s/item` | `C=(10,000/7,200)×45` | A: `62.5` raw items; `82` plan |
| Classification/routing | A: `1,000,000` events over `16 h`, A: `5x` peak/mean, A: `0.20 s` | `λ_peak=(1,000,000/57,600)×5`; `C=λ×.20` | A: `86.81 req/s`; `17.36` raw; `23` plan |
| Embedding + search | A: `5,000` × `10%` × `10 req/h` × `0.10 s` | `C=5,000×.10×10×.10/3,600` | A: `0.139` raw; `1` throughput slot, then HA minimum |
| Image understanding | A: `2,000` × `5%` × `2 req/h` × `10 s` | `C=2,000×.05×2×10/3,600` | A: `0.556` raw; `1` throughput slot, then HA minimum |
| Short speech | A: `1,000` × `5%` active streams × `120 chunks/h` × `3 s` | `C=1,000×.05×120×3/3,600` | A: `5` raw chunks; `7` plan |
| Fine-tuning | A: `4` jobs start together; A: `1.30` reserve | `ceil(4×1.30)` | A: `6` job slots; an `8B` LoRA planning anchor is one `40 GB` GPU/slot. [src: https://docs.nvidia.com/nemo-platform/documentation/customizer-reference/manage-customization-jobs/training-configuration, retrieved 2026-08-19] |

Convert planned concurrency into GPUs only by benchmarking the exact model, precision, engine, ISL/OSL distribution, cache policy, and SLA. NVIDIA demonstrates that total system TPS rises and per-user TPS falls with concurrency, and that throughput can saturate while latency continues to rise. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]

For example, NVIDIA's published Llama-3.3-70B FP8 result on `2 × H100 80G` at `5,000/500` tokens moves from TTFT `406.77 ms` and ITL `18.58 ms` at concurrency `1` to TTFT `7,996.25 ms` and ITL `92.91 ms` at concurrency `100`; this is why “the model fits” is not a capacity result. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html, retrieved 2026-08-19]

## Minimum sizing interview

Ask in this order. Stop asking once an answer is already supplied by telemetry or policy. Every default labeled `A:` is a proposed skill behavior.

| Order | Decision-changing question and choices | Default if unknown | Hardware decision changed |
|---:|---|---|---|
| 1 | **What is the primary workload?** Internal chat; RAG; customer support; IDE FIM; developer chat; coding agent; other agent; batch generation/extraction; classification; embeddings/search; vision; speech; fine-tuning; mixed. | A: internal chat/Q&A, but flag low confidence. | Selects the profile, latency class, accelerator type, auxiliary services, and traffic unit. NVIDIA separates prompt, prefill, and decode and Red Hat/NVIDIA treat RAG components independently. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html, retrieved 2026-08-19] [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19] |
| 2 | **What demand evidence exists?** Measured timestamped trace; measured peak RPS/concurrency; daily active users plus requests/user; only total seats/users; batch item count/deadline. | A: use total population with the selected profile's active fraction/rate and mark both assumed. | Determines arrival rate and in-flight sequences. Concurrency is the most common LLM benchmark load control, and request rate above service throughput can create an unbounded outstanding queue. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html, retrieved 2026-08-19] |
| 3 | **What peak pattern must be survived?** Smooth business hours; shift-change/meeting burst; public event/marketing flash; scheduled batch; unknown. Supply one-/five-minute peak if measured. | A: business-hours with `1.30` reserve; public workloads require a scenario test, not a larger silent multiplier. | Sets warm replicas, autoscaling ceiling, queue, and reserve. Kubernetes HPA reconciles periodically rather than continuously. [src: https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/, retrieved 2026-08-19] |
| 4 | **What complete prompt/context is required at p50/p95/p99?** `≤8k`; `8k–32k`; `32k–128k`; `>128k`; unknown. Include system prompt, history, RAG chunks, tool schemas/results, code, and images. | A: `16k` served maximum for chat/RAG; use the profile for others. | Changes KV-cache memory, max batch/concurrency, prefill compute, tensor/context parallelism, and GPU count. Red Hat identifies `--max-model-len` as a key memory control. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19] |
| 5 | **How much output is needed at p50/p95/p99?** Label/JSON `<64`; short `64–256`; answer/code `256–1k`; long `>1k`; unknown. | A: profile OSL. | Changes request residence time, per-user TPS requirement, decode throughput, and KV-cache growth. NVIDIA notes longer OSL increases generation-stage memory/bandwidth and ITL. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html, retrieved 2026-08-19] |
| 6 | **Which SLO class applies?** Inline (`≤300 ms` first token); interactive (`≤2 s`); relaxed interactive (`≤5 s`); async deadline; hard real-time/voice. | A: interactive TTFT `≤2 s` and `≥20 tok/s/user`; all are assumptions unless contracted. | Trades latency-optimized replicas/extra GPUs against throughput-optimized packing. NVIDIA documents separate latency and throughput engine profiles with different GPU-use strategies. [src: https://docs.nvidia.com/nim/large-language-models/1.0.0/optimization.html, retrieved 2026-08-19] |
| 7 | **What quality/capability gate must the model pass?** Existing evaluated model; simple transform/classify; enterprise QA/RAG; code; vision/audio; reasoning; tool calling/agentic; multilingual. | A: smallest validated `8B`-class instruction model for text, then evaluate. | Selects architecture/parameter class, context, modality, and possibly dedicated models. Granite 3.3 8B lists QA, RAG, code, function calling, summarization, classification, extraction, multilingual and long-context capabilities, but workload-specific evaluation remains required. [src: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct, retrieved 2026-08-19] |
| 8 | **Where may inference and data run?** On-prem; public cloud; hybrid/burst; disconnected/air-gapped. | A: on-prem/self-managed because this skill is Red Hat-first; label assumption. | Changes buy-versus-rent, accelerator availability, autoscaling, storage/mirroring, egress, and network design. Red Hat publishes different supported accelerator/cloud combinations and notes requirements vary by model, quantization, context, and concurrency. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html/supported_product_and_hardware_configurations/rhelai-supported-ai-accelerators-for-inference-serving_supported-configurations, retrieved 2026-08-19] |
| 9 | **Are model/developer origins restricted?** No origin restriction; US-only; EU-only; approved-country list; no Chinese-origin models; named-vendor allowlist. | A: no origin restriction, subject to legal/security approval. | Removes models before benchmarking and can force a larger/slower alternative. **UNVERIFIED:** “origin” has no universal technical definition; the customer must define whether developer domicile, weights host, training data, or governing law controls. |
| 10 | **What license/access restrictions apply?** Any commercially usable; Apache/MIT/BSD only; no gated downloads; no custom/community licenses; named allowlist. | A: commercially usable and redistributable internally; gated allowed only if credentials can be managed. | Changes model shortlist, image mirroring, air-gap feasibility, and sometimes model size. Granite 3.3 8B is Apache 2.0, Llama 3.2 Vision uses the custom Llama 3.2 Community License, and StarCoder2 uses OpenRAIL-M, demonstrating that “open weights” is not one license category. [src: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct, retrieved 2026-08-19] [src: https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct, retrieved 2026-08-19] [src: https://huggingface.co/blog/starcoder2, retrieved 2026-08-19] |
| 11 | **Which serving platform is required?** RHOAI/llm-d; Red Hat AI Inference on RHEL; vanilla Kubernetes/vLLM; bare metal/Podman; existing managed endpoint. | A: RHOAI with vLLM; use llm-d only when scale/long-context behavior justifies it. | Determines supported GPUs, operators, scheduler/cache routing, autoscaling, and deployment unit. Red Hat documents prefix-cache-aware routing, KV-cache management, and prefill/decode disaggregation in distributed inference. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/getting_started/index, retrieved 2026-08-19] |
| 12 | **What hardware is already owned or preferred?** Inventory with exact SKU/count/memory/interconnect; NVIDIA; AMD; Intel Gaudi; CPU only; no preference. | A: no sunk-hardware constraint; compare currently supported data-center accelerators. | Bounds model fit, precision/kernel support, tensor parallelism, host RAM, and interconnect. Red Hat's llm-d matrix lists supported NVIDIA/AMD accelerator families and different network/storage recommendations by inference pattern. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19] |
| 13 | **What availability and growth horizon?** Dev only; production no HA; N+1; multi-zone/site; expected demand at `12/24/36` months. | A: two replicas/N+1 and `24`-month demand estimate for production; assumption. | Adds failure-domain capacity, load balancers, replica count, spare power/rack/network, and expansion path. Hardware profiles in RHOAI encode resource limits, accelerators, node selectors, and tolerations for targeted placement. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.3/html/working_with_accelerators/working-with-hardware-profiles_accelerators, retrieved 2026-08-19] |
| 14 | **Are retrieval, reranking, embedding ingestion, or fine-tuning in scope?** None; online RAG only; RAG plus bulk ingestion; LoRA/QLoRA; full SFT; mixed simultaneous workloads. | A: for RAG, include embedding/vector search and optional reranker; no fine-tuning unless requested. | Adds auxiliary GPU/CPU services, vector storage, ingestion capacity, training memory, checkpoint storage, and scheduling isolation. NVIDIA separately autoscales LLM, embedder, and reranker; PEFT docs warn that PEFT is not automatically memory-efficient because activations still depend on sequence and batch. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19] [src: https://huggingface.co/docs/peft/main/developer_guides/memory_efficient_training, retrieved 2026-08-19] |
| 15 | **What budget/power/rack boundary is real?** Fixed capex; monthly opex ceiling; fixed GPU inventory; rack/power limit; performance-first; unknown. | A: present good/better/best options with cost left `UNVERIFIED` until region/vendor quotes are retrieved. | Determines quantization, model tier, accelerator generation, utilization target, cloud burst, and whether SLO/quality must be renegotiated. Red Hat states actual requirements vary with model, quantization, context, and concurrent load. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html/supported_product_and_hardware_configurations/rhelai-supported-ai-accelerators-for-inference-serving_supported-configurations, retrieved 2026-08-19] |

### Questions to skip unless they expose a decision-changing constraint

- Skip project name, sponsor name, UI framework, bot persona, color scheme, and launch-event date; they do not change accelerator memory or throughput. This is a sizing-method recommendation, not an empirical claim.
- Skip “How many employees have a login?” after measured peak request telemetry is available; use timestamps, token lengths, and latency distributions instead. Azure's public trace schema demonstrates the minimum useful fields: timestamp, context tokens, and generated tokens. [src: https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md, retrieved 2026-08-19]
- Skip exact prompt prose before a tokenizer/export exists; ask for token-length percentiles and prefix stability. Tokens are model-tokenizer-specific, and benchmark metrics depend on ISL/OSL. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html, retrieved 2026-08-19]
- Skip favorite model brand until residency, origin, license, capability, and quality gates are known; ask for the evaluated minimum capability instead. This is a decision-order recommendation.
- Skip “Do you want AI?” and generic maturity questions; they do not alter sizing once the workload and SLO are defined. This is a decision-order recommendation.
- Do not ask business department as a proxy for load. Ask whether traffic is inline, interactive, agentic, streaming, or batch; those categories change residence time and concurrency. This is a workload-model recommendation grounded in the separate prefill/decode metrics. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]

## Red flags and anti-patterns

1. **Equating total users with concurrent requests.** The serving state is running/waiting sequences; derive it from arrival rate and residence time. [src: https://docs.vllm.ai/en/v0.12.0/design/metrics/, retrieved 2026-08-19] [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19]
2. **Sizing to an all-day average.** Short peaks and replica-start delay determine queues; HPA operates on periodic observations and may scale only after the burst starts. [src: https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/, retrieved 2026-08-19]
3. **Benchmarking a constant concurrency without an arrival-rate overload test.** NVIDIA warns that when request rate exceeds throughput the number of outstanding requests can grow without bound. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html, retrieved 2026-08-19]
4. **Treating maximum advertised context as free.** Red Hat identifies maximum model length, GPU-memory utilization, tensor parallelism, and maximum batched tokens as the key controls over weights, activations, and KV cache. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19]
5. **Ignoring RAG prefill.** Retrieved chunks expand ISL and TTFT; Red Hat's default AutoRAG search includes up to `10` retrieved chunks of `2,048` characters each. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html/working_with_autorag/autorag-configuration-parameters_autorag, retrieved 2026-08-19]
6. **Forgetting embedder, reranker, parser, and vector DB capacity.** NVIDIA's RAG reference scales LLM, reranker, and embedding NIMs independently and identifies ingestion embedding/indexing bottlenecks. [src: https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/, retrieved 2026-08-19]
7. **Assuming quantization is free accuracy and speed.** Hugging Face documents an efficiency/accuracy trade-off, non-guaranteed speedup for some methods, and recommends task- and hardware-specific validation; sub-4-bit methods show a noticeable accuracy drop in its comparison. [src: https://huggingface.co/docs/transformers/v4.53.3/quantization/selecting, retrieved 2026-08-19]
8. **Using one giant generative model for every stage.** Small specialized FIM, embedding, routing, reranking, and speech models have different execution shapes and can be scaled separately; public model families span `270M` function routing, `300M` embeddings, and `3B` FIM examples. [src: https://ai.google.dev/gemma/docs/functiongemma/model_card, retrieved 2026-08-19] [src: https://ai.google.dev/gemma/docs/embeddinggemma/model_card, retrieved 2026-08-19] [src: https://huggingface.co/docs/transformers/model_doc/starcoder2, retrieved 2026-08-19]
9. **Applying chat ratios to agents.** Anthropic measured about `4x` chat tokens for agents and `15x` for multi-agent systems, while OpenAI documents repeated tool/inference passes and parallel long-horizon work. [src: https://www.anthropic.com/engineering/multi-agent-research-system, retrieved 2026-08-19] [src: https://openai.com/index/how-agents-are-transforming-work/, retrieved 2026-08-19]
10. **Counting an entire agent wall-clock task as one GPU sequence.** Tool execution and inference alternate; count model-call residence for GPU concurrency and whole-task residence for sandboxes, CPU, storage, and orchestration. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]
11. **Assuming a prefix-cache percentage without exact-prefix analysis.** vLLM reuses blocks only for shared prefixes, and OpenAI identifies changes to tools, model, sandbox, approvals, or working directory as cache-miss risks. [src: https://docs.vllm.ai/en/v0.10.1/features/automatic_prefix_caching.html, retrieved 2026-08-19] [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19]
12. **Reporting only aggregate TPS.** NVIDIA distinguishes TPS/system from TPS/user and shows that per-user throughput falls as concurrency raises latency. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]
13. **Calling “weights fit in HBM” a sizing result.** KV cache grows with context/output and concurrent sequences; NVIDIA gives an example where Llama-2-70B FP16 at batch `32` and context `4,096` uses about `40 GB` of KV cache. [src: https://developer.nvidia.com/blog/deploying-retrieval-augmented-generation-applications-on-nvidia-gh200-delivers-accelerated-performance/, retrieved 2026-08-19]
14. **Co-locating training and latency-critical inference without quotas/isolation.** Training memory includes gradients, optimizer states, and activations beyond weights, so its resource behavior differs from inference. [src: https://huggingface.co/docs/peft/main/developer_guides/memory_efficient_training, retrieved 2026-08-19]
15. **Benchmarking only one synthetic length or ignoring early stop.** NVIDIA recommends sweeping sequence lengths/concurrency and notes that forcing `ignore_eos=true` is useful for repeatable intended output length but differs from normal EOS-respecting production. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html, retrieved 2026-08-19]
16. **Leaving availability implicit.** A percentage reserve does not by itself survive loss of a model replica, GPU, node, or zone; state normal-load reserve and failure-domain capacity separately. This is a reliability recommendation; A: use at least two replicas for production unless the customer accepts interruption.

## Output-format guidance

The strongest public sizing examples bind a workload shape to a model, precision, hardware, concurrency, TTFT, and throughput instead of publishing a context-free GPU number. NVIDIA's NIM guide does this directly, and its sizing guidance derives GPU/server count from measured peak load. [src: https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/sizing-guidelines.html, retrieved 2026-08-19]

Red Hat's platform guidance adds the non-GPU facts a deployable answer needs: supported accelerator, networking, storage, tensor parallelism, memory-utilization cap, served context, and batched-token limit. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19]

### Quick-reference sizing sheet template

Keep this to one or two pages; every value must be marked `measured`, `source-derived`, `assumed`, or `UNVERIFIED`.

```markdown
# <use case> — quick sizing reference

## Decision
- Model/checkpoint + revision + license/origin status
- Precision/quantization + serving engine/version
- Deployment: RHOAI/llm-d, RHEL AI, Kubernetes, or bare metal
- Normal / N+1 GPU count and exact SKU; replicas; TP/PP/DP

## Workload contract
| Metric | p50 | p95 | p99 | provenance |
| ISL tokens | | | | |
| OSL tokens | | | | |
| arrivals/s | | | | |
| in-flight sequences | | | | |
| cache-hit tokens/rate | | | | |
| agent calls/task and fan-out | | | | |

## SLO and validated capacity
| configuration | concurrency/RPS | TTFT p95/p99 | ITL p95/p99 | TPS/user | TPS/system | pass/fail |

## Resource envelope
- GPU HBM: weights / KV / runtime reserve
- Host CPU and RAM; local NVMe/model storage; shared storage
- NIC/fabric and topology; power/rack envelope
- Auxiliary services: embedder, reranker, vector DB, guardrail, speech/vision, agent sandboxes

## Assumptions, exclusions, and next test
- Three largest sensitivities
- UNVERIFIED inputs
- Exact reproducible benchmark command/config and acceptance gate
```

This template includes TTFT, ITL, TPS/user, and TPS/system because NVIDIA defines them separately and warns that definitions/tools differ. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]

### Right-sizing report template

```markdown
# <engagement> — right-sizing report

## 1. Executive decision
- Recommended and alternate configurations
- Capacity/SLO/availability delivered; cost and growth boundary

## 2. Requirements and policy gates
- Use cases and priority classes
- Deployment/residency/origin/license constraints
- Availability, growth horizon, budget/power/rack constraints

## 3. Evidence and workload model
- Telemetry period, sampling, cleaning, tokenizer, p50/p95/p99 histograms
- ISL/OSL, arrival, session/task, burst, cancellation, cache, modality distributions
- Little's-law derivation; agent calls/task and fan-out; batch deadlines

## 4. Model and pipeline selection
- Quality evaluation and rejection criteria
- Generator, embedder, reranker, classifier/router, guardrail, speech/vision models
- Revisions, licenses, origins, gating, precision/quantization

## 5. Memory and compute sizing
- Weights, KV cache, activations/runtime reserve, max served context
- TP/PP/DP, replicas, normal headroom, N+1/zone failure calculation
- Training gradients/optimizer/activation/checkpoint estimate when applicable

## 6. Benchmark method and results
- Engine/container/driver versions and all server flags
- Exact GPU/server/topology; dataset/replay; warm-up; EOS/caching policy
- Concurrency and request-rate sweeps; TTFT/ITL/e2e/TPS/error/queue percentiles
- Quality regression for quantized variants

## 7. Deployable architecture
- OpenShift/RHOAI/llm-d or Kubernetes objects, routing, autoscaling, queues
- CPU/RAM, NVMe/shared storage, vector DB, networking/fabric
- Observability, failure domains, security and disconnected-operation design

## 8. Economics and sensitivity
- Capex/opex, utilization, energy/support assumptions
- Low/base/high traffic, context, output, cache, growth, and model scenarios

## 9. Risks, gaps, and validation plan
- UNVERIFIED facts, owners, due dates
- Pilot, load test, acceptance criteria, expansion triggers, rollback

## Appendix
- Source register with retrieval dates
- Calculations, raw result locations, benchmark commands, model cards/configs
```

The benchmark section should retain queue time and per-request timing rather than only dashboard averages; vLLM can expose per-request queue and timing metrics plus aggregate TTFT histograms. [src: https://docs.vllm.ai/en/latest/features/per_request_metrics/, retrieved 2026-08-19]

For RHOAI, translate the accepted resource envelope into hardware profiles containing explicit CPU, memory, accelerator limits, node selectors, and tolerations. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.3/html/working_with_accelerators/working-with-hardware-profiles_accelerators, retrieved 2026-08-19]

For distributed inference, record which feature creates the network/storage requirement: Red Hat recommends `25/100 GbE` plus local NVMe for intelligent scheduling, `100 GbE` plus local NVMe for prefill/decode disaggregation, high-speed NVMe for KV offload, and RDMA fabric for wide expert parallelism on the listed supported accelerators. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

## Confidence & gaps

### Solid

- Definitions of ISL, OSL, TTFT, ITL, per-user/system TPS, concurrency, and the prefill/decode pipeline are supported by NVIDIA's current benchmark documentation. [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html, retrieved 2026-08-19] [src: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html, retrieved 2026-08-19]
- Little's-law derivation and the distinction between arrival rate, residence time, and work in system are supported by the original proof. [src: https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383, retrieved 2026-08-19]
- Agent loop growth, tool-call repetition, exact-prefix caching constraints, compaction, long task horizons, and multi-agent token multipliers have first-party OpenAI/Anthropic support. [src: https://openai.com/index/unrolling-the-codex-agent-loop/, retrieved 2026-08-19] [src: https://openai.com/index/how-agents-are-transforming-work/, retrieved 2026-08-19] [src: https://www.anthropic.com/engineering/multi-agent-research-system, retrieved 2026-08-19]
- RAG component separation/default search space, Red Hat platform knobs, supported distributed-inference hardware patterns, and LoRA memory anchors are first-party vendor documentation. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html/working_with_autorag/autorag-configuration-parameters_autorag, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19] [src: https://docs.nvidia.com/nemo-platform/documentation/customizer-reference/manage-customization-jobs/training-configuration, retrieved 2026-08-19]

### Shaky / assumptions requiring telemetry

- **UNVERIFIED as universal defaults:** all “typical” enterprise ISL/OSL ranges, active-user fractions, requests per active-user-hour, turns/session, task calls, fan-out factors, prefix-cache hit ranges, latency defaults, batch deadlines, and the `30%` planning reserve are explicitly marked `A:`.
- The public LMSYS and Azure datasets establish real workload variability but do not map cleanly to internal RAG, support, inline FIM, agentic coding, vision, or speech categories. [src: https://huggingface.co/datasets/lmsys/lmsys-chat-1m, retrieved 2026-08-19] [src: https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md, retrieved 2026-08-19]
- Published vendor benchmark shapes are configuration-specific. They are evidence for method and sensitivity, not transferable GPU capacity promises. [src: https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html, retrieved 2026-08-19]

### Could not verify

- **UNVERIFIED:** per-active-user requests/hour and token distributions for GitHub Copilot, Cursor, Claude Code, Codex, Continue, and Red Hat Developer Lightspeed across comparable production populations.
- **UNVERIFIED:** a universal peak-active-to-total-user ratio for any listed use case.
- **UNVERIFIED:** a universal acceptable TTFT, tokens/s/user, prefix-cache hit rate, burst multiplier, or capacity-headroom percentage; these are product SLO/business-risk decisions.
- **UNVERIFIED:** a universal legal definition of model “origin” or a mapping from country-of-origin restrictions to model repositories; obtain customer legal/security policy and record the rule applied.
- **UNVERIFIED:** prices and cost comparisons; no price is included because region, contract, support, power, and retrieval date must be fixed in a separate current-price exercise.
