# Use-case profiles and concurrency defaults

Use these as first-pass calculator inputs. `A:` means **assumption; replace with measured p50/p95/p99 telemetry before purchase**. `UNVERIFIED` means no primary-source fact was established. Treat prefill:decode as the ISL:OSL token ratio, not compute time. Treat concurrency as in-flight model sequences, not logged-in humans.

## Workload profiles

| Use case | `size.py` key | ISL / OSL per model call | Context / work unit | Turns, calls, rate | SLO / deadline | Prefill:decode | Burst / prefix-cache potential |
|---|---|---|---|---|---|---|---|
| Internal chatbot / Q&A | `internal-chatbot` | A: `1,000 / 250` tokens; public-chat mean anchor `69.5 / 214.5` | A: `4k–8k` tokens/session | A: `4` turns; `4` req/active-user-h | A: TTFT `≤2 s`; `≥20 tok/s/user` | A: `4:1` | A: office-hour burst; `20–50%` exact-prefix token hit potential |
| RAG knowledge assistant | `rag` | A: `6,000 / 300` after retrieval | A: `16k–32k`/session | A: `5` turns; `3` req/active-user-h | A: TTFT `≤3 s`; `≥20 tok/s/user` | A: `20:1` | A: meeting/login burst; `10–40%`; retrieved chunks vary |
| Customer support bot | `customer-support` | Published anchor `256 / 256`; A: default `1,000 / 300`; A: `256–2,000 / 128–400` envelope | A: `4k–8k`/contact | A: `8` turns; `8` req/active-user-h | Published anchor: TTFT p90 `≤2 s`, e2e `<20 s`; A: `≥20 tok/s/user` | Anchor `1:1`; A: up to `5:1` | A: flash-event risk; `40–70%` with stable policies/workflow prefix |
| IDE inline completion / FIM | `ide-fim` | A: `1,500 / 64` | A: `2k–8k` stateless; include prefix and suffix | A: `1` call/suggestion; `120` req/active-developer-h (UNVERIFIED planning midpoint; debounced products span ~30–300/h — measure) | A: TTFT `≤300 ms`; `≥50 tok/s/user`; cancel stale calls | A: `24:1` | A: keystroke/cancellation burst; `30–70%` repo/file prefix reuse |
| Developer chat / explain | `developer-chat` | A: `6,000 / 500` | A: `16k–64k`/session | A: `6` turns; `4` req/active-developer-h | A: TTFT `≤2 s`; `≥25 tok/s/user` | A: `12:1` | A: workday burst; `20–60%` stable repo instructions/files |
| Agentic coding | `agentic-coding` | A: `32,000 / 1,000` per inference pass | A: `100k–200k` logical task context through compaction | A: `15–60` calls/task; `0.5` tasks/active-developer-h; A: `2` parallel paths | A: TTFT `≤5 s`; `≥15 tok/s/path`; task `10–60 min` | A: `32:1` | A: task-start/test-failure burst; `60–95%` within append-only thread |
| Agentic workflow / MCP | `agentic-workflow` | A: `16,000 / 1,000` per call | A: `32k–128k`/task | A: `6–30` calls/task; `1` task/active-user-h; A: `3` parallel paths | A: TTFT `≤5 s`; `≥15 tok/s/path`; task `5–30 min` | A: `16:1` | A: event burst; `30–80%` if tools/system prefix remain fixed |
| Document summarisation / extraction | `summarization` | Published anchor `2,000 / 200`; A: `8,000 / 500` enterprise | A: `8k–64k`/document or chunk group | A: `1` call/item unless map-reduce; use documents/h | A: `10,000` documents in `2 h` | Anchor `10:1`; A: `16:1` | A: scheduled batch; `20–80%` when schema/instructions precede document |
| Classification / routing | `classification` | A: `512 / 16`; emit structured label only | A: `≤2k`/event | `1` call/event; use events/s | A: e2e `≤250 ms` synchronous or clear queue in `1 h` | A: `32:1` | A: event burst; `80–99%` stable rubric/schema prefix |
| Embeddings + vector search | `embeddings` | A: query `32–128`; ingestion `256–1,024`; no autoregressive OSL | Model limit: e5 `512`; BGE-M3 `8,192` | `1` embedding/query or chunk; A: `10` searches/active-user-h | A: query embedding + lookup `≤100 ms`; ingestion `≤4 h` | Prefill-only | Query burst + ingestion waves; autoregressive prefix cache N/A |
| Image / vision understanding | `image` | A: `1–4` images + `256–2,000` text-equivalent input / `200` output; Gemma 3 anchor `256` tokens/image | A: `2k–16k`/request/session | A: `1–4` turns; `2` req/active-user-h | A: TTFT `≤5 s`; `≥15 tok/s/user` | A: `5:1` + vision encoder | A: upload burst; `10–40%`; image content varies |
| Speech, short | `speech` | Whisper input anchor: `30 s` windows; A: `15 s` clip / `50–100` text output tokens | One audio clip/window; A: `4–12` utterances/session | A: `120` chunks/active-stream-h for `30 s` windows | A: real-time factor `≤0.5`; streaming partial `≤1 s` | N/A | A: call-start burst; text KV prefix cache N/A |
| Fine-tuning | `finetune` sub-command | A: training sequence `2k–8k`; no TTFT/OSL | Dataset tokens × epochs; record batch, accumulation, checkpoints | `1` job; A: `4` jobs/night | A: overnight `≤8 h` | N/A | Scheduled jobs; prefix cache N/A; isolate from latency-critical inference |

### Accepted `size.py` aliases

| Canonical key | Aliases |
|---|---|
| `internal-chatbot` | `chat`, `internal-chat`, `qa` |
| `rag` | `rag-assistant`, `rag-knowledge-assistant` |
| `customer-support` | `support`, `customer-support-bot` |
| `ide-fim` | `code-completion`, `inline-completion`, `fim` |
| `developer-chat` | `coding-chat`, `developer` |
| `agentic-workflow` | `agent`, `agentic` |
| `summarization` | `batch`, `summarisation` |
| `embeddings` | `embedding-search`, `embedding` |
| `image` | `vision` |
| `speech` | `short-speech` |

## Peak concurrent / total population defaults

Never override an observed timestamped trace with this table.

| Use case | Peak-active inputs | A: residence `W` | A: raw in-flight / total population | Interpretation before headroom |
|---|---|---:|---:|---|
| Internal chatbot | A: `10%`; `4 req/h` | `12 s` | `0.13%` | A: `13` per `10,000` |
| RAG assistant | A: `10%`; `3 req/h` | `18 s` | `0.15%` | A: `8` per `5,000` |
| Customer support | A: `15%`; `8 req/h` | `14.75 s` | `0.49%` | A: `98` per `20,000`; test flash events separately |
| IDE FIM | A: `25%`; `120 req/h` (range 30–300) | `1.56 s` | `1.3%` | A: `5.2` per `400`; also test cancellation load |
| Developer chat | A: `15%`; `4 req/h` | `21.96 s` | `0.37%` | A: `1.5` per `400` |
| Agentic coding | A: `15%`; `0.5 tasks/h`; `30 calls/task`; `2x` burst fan-out | `55 s/call` | `6.88%` | A: `27.5` model calls per `400` |
| Agentic workflow | A: `10%`; `1 task/h`; `12 calls/task`; `3x` burst fan-out | `30 s/call` | `3.00%` | A: `6` calls per `200` |
| Embedding search | A: `10%`; `10 req/h` | `0.10 s` | `0.0028%` | Size vector DB separately |
| Image understanding | A: `5%`; `2 req/h` | `10 s` | `0.028%` | A: `0.56` per `2,000`; HA minimum may govern |
| Short speech chunks | A: `5%` streaming; `120 chunks/h` | `3 s/chunk` | `0.50%` | A: `5` active computations per `1,000` |
| Summarization | Use item arrival rate and deadline | A: `45 s/item` | N/A | Size from items in work, not human ratio |
| Classification, ingestion, fine-tuning | N/A | N/A | N/A | Use item arrival rate and deadline, not human ratio |

## Model-class defaults

Select the smallest model that passes the named capability/quality gate.

| Use case | A: first-pass class | Test before accepting |
|---|---|---|
| Internal Q&A | Dense instruction `7B–14B`; `20B–70B` only if evaluation requires | Instructions, safety, languages; tools optional |
| RAG assistant | Generator `8B–32B` + embedder `0.1B–0.6B` + optional reranker | Grounding, citations, multilingual retrieval, structured output |
| Customer support | `8B–32B` + smaller router + embedding/reranking when RAG | CRM/order/ticket tool schemas, refusals, PII, languages |
| IDE FIM | Specialized code/FIM `1B–7B`; `15B–22B` only for proven quality gain | FIM template, repo languages, TTFT; tools not required |
| Developer chat | Code-instruct `8B–32B`; served context `16k–64k` | Code reasoning, repo languages, structured diffs |
| Agentic coding | Reasoning/code `20B–120B` total or MoE; served context `32k–128k+` | Tool calls, structured output, code eval, compaction, parallel harness |
| Agentic workflow | `8B–70B` | Tool selection/arguments, termination, task success, parallelism |
| Batch summary/extraction | `3B–14B` bounded extraction; `20B–70B` difficult reasoning/synthesis | Context, schema validity, factuality |
| Classification/routing | Encoder/specialist `0.1B–1B`; generative `1B–8B` only for open-set reasoning | Accuracy, calibration, structured label |
| Embeddings | Encoder `0.1B–0.6B`; A: CPU low-QPS, GPU ingestion/high-QPS | Domain/language retrieval, dimension, sequence limit, vector DB |
| Vision | Multimodal `4B–12B`; larger only if visual eval requires | Image count/resolution/tokens, OCR/charts, languages |
| Speech | A: Whisper `small`/`turbo` throughput; `large` if accuracy eval requires | WER by language/accent, diarization, timestamps, streaming |
| Fine-tuning | Start LoRA/QLoRA on chosen inference model; full SFT only if adapters fail eval | Dataset, sequence, batch, epochs, checkpoints; memory anchor: `7–8B` LoRA `40 GB`, `13B` `80 GB`, `70B` `2×80 GB` |

## Why agentic coding is heavier

- Count repeated inference/tool iterations: one human turn can contain many model calls and potentially hundreds of tool calls.
- Count growing history: append messages and tool results to later calls; use exact-prefix caching and compaction.
- Count tool definitions/results: observed MCP definitions/results can consume `50k+` tokens; one five-server example consumed about `55k` before optimization.
- Count separate parallel contexts: agents used about `4x` chat tokens and multi-agent systems about `15x` in Anthropic telemetry.
- Count long horizons and fan-out: agents run minutes/hours; OpenAI's 99th-percentile internal users generated `60+` hours of parallel agent turns/day.

## Concurrency equations

```text
lambda_peak = N_total * active_fraction_peak * requests_per_active_user_hour / 3600
C_raw       = lambda_peak * W_seconds
C_plan      = ceil(C_raw * H_burst)

lambda_peak = requests_per_day / active_seconds_per_day * peak_to_mean_multiplier

lambda_calls = N_total * active_fraction_peak * tasks_per_active_user_hour
               * model_calls_per_task / 3600
C_agent_raw  = lambda_calls * W_model_call_seconds * fanout_burst_factor

W_stream ≈ TTFT + (OSL - 1) / user_TPS
```

Use `A: H_burst=1.30` only as first-pass uncertainty/burst reserve. Calculate N+1/zone failure capacity separately. Do not double-count fan-out or diurnal multipliers already present in an observed peak trace. Count tool wait in application-task concurrency, not GPU concurrency, after the model request has completed.

| Family | A: worked example | A: result before → after `1.30` reserve |
|---|---|---|
| Chat | `10,000 × .10 × 4 req/h × 12 s / 3,600` | `13.33 → 18` in-flight |
| RAG | `5,000 × .10 × 3 req/h × 18 s / 3,600` | `7.5 → 10` |
| IDE completion | `400 × .25 × 120 req/h × 1.56 s / 3,600` | `5.2 → 7` |
| Agentic coding | `400 × .15 × .5 tasks/h × 30 calls/task × 55 s × 2 fan-out / 3,600` | `27.5 → 36` model calls |
| Agentic workflow | `200 × .10 × 1 task/h × 12 calls/task × 30 s × 3 fan-out / 3,600` | `6 → 8` model calls |
| Batch | `(10,000 documents / 7,200 s) × 45 s/item` | `62.5 → 82` items in work |
| Embeddings | `5,000 × .10 × 10 req/h × .10 s / 3,600` | `0.139 → 1` throughput slot; apply HA separately |

The calculator's GPU count is the plan; confirm it by benchmarking the exact checkpoint/engine/hardware at the profile's ISL/OSL before purchase.

## Telemetry → calculator inputs

| Calculator input / validation | vLLM Prometheus metric | Use |
|---|---|---|
| `--concurrent` | `vllm:num_requests_running` + `vllm:num_requests_waiting` | Sum across replicas; use the p95 of the combined gauge during the peak window. |
| ISL / OSL: `--input-tokens`, `--output-tokens` | `vllm:request_prompt_tokens`, `vllm:request_generation_tokens` histograms | Use p50 for the base case and p95 for the high case; retain p99 for validation. |
| `--prefix-hit` | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` counters | Use `rate(hits) / rate(queries)` over the same peak window. |
| TTFT / TPOT | `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` histograms | Compare p95/p99 with `--ttft-slo-s` and `--tpot-slo-ms`; TPOT ms = histogram seconds × `1,000`. |

Aggregate replicas by service. Compute p95 within each rolling one- and five-minute window. Select the highest window p95 in the representative trace as the peak. Record its timestamp; avoid all-day averages.

## Red flags and required corrections

| Red flag | Corrective action |
|---|---|
| Total users treated as concurrent | Derive in-flight sequences from arrival rate × residence time. |
| All-day average used for capacity | Size/test one- and five-minute peaks; keep warm capacity for replica-start delay. |
| Constant-concurrency test only | Add arrival-rate overload tests; observe queue growth. |
| Advertised context treated as free | Size KV cache and prefill; set served max context deliberately. |
| RAG chunks omitted from ISL | Count system, history, query, every retrieved chunk, and output allowance. |
| Embedder/reranker/vector DB omitted | Size and autoscale every RAG stage independently. |
| Quantization assumed free | Benchmark accuracy and speed on the target task/hardware. |
| One giant model used for every stage | Use separately scalable FIM, embedder, reranker, router, speech/vision models where appropriate. |
| Chat ratios applied to agents | Count calls/task, full per-pass ISL/OSL, fan-out, cache hits, and task-start burst. |
| Whole agent wall time counted as GPU sequence | Count model-call residence for GPUs; task residence for sandboxes/CPU/storage. |
| Prefix hit rate guessed | Measure exact-prefix cached tokens; tool/model/sandbox changes can invalidate hits. |
| Only aggregate TPS reported | Report TPS/user, TPS/system, TTFT, TPOT/ITL, queue, and errors at peak. |
| Weight fit called a capacity result | Add KV, runtime reserve, concurrency, and latency proof. |
| Training co-located with interactive inference | Isolate or quota training; include gradients, optimizer states, activations, checkpoints. |
| One synthetic length / forced EOS only | Sweep ISL, OSL, concurrency, request rate, normal EOS, and cache states. |
| Availability left implicit | State normal reserve and N+1/node/zone failure capacity separately. |

## Sources

- https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html
- https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html
- https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html
- https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html
- https://docs.vllm.ai/en/v0.12.0/design/metrics/
- https://docs.vllm.ai/en/v0.10.1/features/automatic_prefix_caching.html
- https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383
- https://huggingface.co/datasets/lmsys/lmsys-chat-1m
- https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/
- https://developer.nvidia.com/blog/deploying-retrieval-augmented-generation-applications-on-nvidia-gh200-delivers-accelerated-performance/
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html/working_with_autorag/autorag-configuration-parameters_autorag
- https://huggingface.co/intfloat/multilingual-e5-large
- https://huggingface.co/BAAI/bge-m3
- https://www.anthropic.com/engineering/multi-agent-research-system
- https://www.anthropic.com/engineering/advanced-tool-use
- https://openai.com/index/unrolling-the-codex-agent-loop/
- https://openai.com/index/how-agents-are-transforming-work/
- https://huggingface.co/docs/transformers/model_doc/starcoder2
- https://huggingface.co/ibm-granite/granite-3.3-8b-instruct
- https://huggingface.co/openai/gpt-oss-20b
- https://ai.google.dev/gemma/docs/core/model_card_3
- https://ai.google.dev/gemma/docs/gemma-3n/model_card
- https://github.com/openai/whisper/blob/main/README.md
- https://docs.nvidia.com/nemo-platform/documentation/customizer-reference/manage-customization-jobs/training-configuration
- https://huggingface.co/docs/peft/main/developer_guides/memory_efficient_training
- https://huggingface.co/docs/transformers/v4.53.3/quantization/selecting
