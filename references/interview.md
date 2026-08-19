# Minimum sizing interview

Use `A:` for every assumed default; repeat each assumption back to the user. Use `UNVERIFIED` when no primary-source fact is available.

## Interview control

- Ask related questions in rounds; never ask more than about `4` questions in one round.
- Round 1: workload, demand evidence, peak pattern, context. Round 2: output, SLO, capability, deployment. Round 3: origin, license, platform, hardware. Round 4: availability/growth, pipeline/training scope, budget.
- Skip a question when telemetry or policy already answers it. Prefer measured timestamped traces and p50/p95/p99 token distributions over human estimates.
- After every round, state the captured answer and every `A:` default you will use; invite correction before calculating.
- If the user is not available to confirm, proceed with A: defaults and list them — never stall.
- Do not silently convert total seats into concurrency. Return a range and confidence flag when key traffic inputs remain assumed.

## Questions, choices, defaults, and effects

| # | Ask | Multiple-choice options | Default if unknown | Why it changes hardware |
|---:|---|---|---|---|
| 1 | What is the primary workload? | Internal chat; RAG; support; IDE FIM; developer chat; coding agent; other agent; batch generation/extraction; classification; embeddings/search; vision; speech; fine-tuning; mixed | A: internal chatbot/Q&A; mark low confidence | Selects profile, latency class, traffic unit, model class, and auxiliary services. |
| 2 | What demand evidence exists? | Timestamped trace; measured peak RPS/concurrency; daily active users + req/user; only total seats/users; batch count + deadline | A: total population × selected profile's active fraction/rate; mark both assumed | Sets arrival rate and in-flight sequence count; prevents seats from being treated as concurrency. |
| 3 | Which peak must survive? | Smooth business hours; shift/meeting burst; public/marketing flash; scheduled batch; unknown; measured one-/five-minute peak | A: business-hours profile + `1.30` uncertainty/burst reserve; scenario-test public spikes | Sets warm replicas, queue, autoscaling ceiling, and reserve. |
| 4 | What complete prompt/context occurs at p50/p95/p99? | `≤8k`; `8k–32k`; `32k–128k`; `>128k`; unknown | A: served max-model-len 16k chat, 32k RAG/developer chat, 128k agentic (profile defaults in size.py) | Changes KV-cache memory, prefill compute, max batch/concurrency, TP/context parallelism, and GPU count. Include system, history, RAG, tools/results, code, and images. |
| 5 | How much output occurs at p50/p95/p99? | Label/JSON `<64`; short `64–256`; answer/code `256–1k`; long `>1k`; unknown | A: profile OSL | Changes residence time, decode throughput, TPS/user, and KV growth. |
| 6 | Which service objective applies? | Inline TTFT `≤300 ms`; interactive `≤2 s`; relaxed `≤5 s`; async deadline; hard real-time/voice | A: TTFT `≤2 s`, `≥20 tok/s/user`; state as assumed | Trades latency-optimized extra GPU capacity against throughput packing. |
| 7 | Which capability/quality gate must pass? | Evaluated checkpoint; simple transform/classify; enterprise QA/RAG; code; vision/audio; reasoning; tool calling/agentic; multilingual | A: smallest validated `8B`-class text instruction model, then evaluate | Selects architecture, parameter class, modality, context, and dedicated submodels. |
| 8 | Where may inference and data run? | On-prem; cloud; hybrid/burst; disconnected/air-gapped | A: on-prem/self-managed for this Red Hat-first workflow | Changes buy/rent, available accelerators, autoscaling, storage/mirroring, egress, and network. |
| 9 | Are model/developer origins restricted? | No restriction; US-only; EU-only; approved-country list; no Chinese-origin; named-vendor allowlist | A: no origin restriction, subject to legal/security approval | Removes candidates before benchmarking and may force a larger/slower replacement. Policy: origin = HQ of the developing org unless the customer defines it otherwise. |
| 10 | What license/access restrictions apply? | Any commercially usable; Apache/MIT/BSD only; no gated downloads; no custom/community license; named allowlist | A: commercially usable and internally redistributable; gated only if credentials can be managed | Changes model shortlist, registry mirroring, air-gap feasibility, and sometimes model size. |
| 11 | Which serving platform is required? | RHOAI/llm-d; Red Hat AI Inference on RHEL; vanilla Kubernetes/vLLM; bare metal/Podman; managed endpoint | A: RHOAI + vLLM; use llm-d only when scale/long-context behavior justifies it | Determines supported accelerators, operators, routing/cache features, autoscaling, and deployment unit. |
| 12 | What hardware is owned or preferred? | Exact inventory/SKU/count/HBM/interconnect; NVIDIA; AMD; Intel Gaudi; CPU only; no preference | A: no sunk-hardware constraint; compare supported data-center accelerators | Bounds model fit, precision/kernel support, TP, host RAM, interconnect, and reuse. |
| 13 | What availability and growth horizon applies? | Dev only; production no HA; N+1; multi-zone/site; demand at `12/24/36` months | A: production uses at least two replicas/N+1 and a `24`-month demand view | Adds failure-domain capacity, replicas, load balancing, spare power/rack/network, and expansion path. |
| 14 | Which retrieval/training components are in scope? | None; online RAG; RAG + bulk ingestion; LoRA/QLoRA; full SFT; mixed simultaneous workloads | A: RAG includes embedding/vector search + optional reranker; no fine-tuning unless requested | Adds auxiliary services, vector storage, ingestion throughput, training memory/checkpoints, and isolation. |
| 15 | What budget/power/rack boundary is real? | Fixed capex; monthly opex; fixed GPU inventory; rack/power limit; performance-first; unknown | A: present good/better/best; leave cost `UNVERIFIED` until current region/vendor quotes exist | Chooses quantization, model tier, accelerator generation, utilization target, cloud burst, or SLO/quality trade-off. |

## Restate before calculating

Use this compact confirmation:

```markdown
I will size `<use case>` for `<demand basis>` at `<peak pattern>`.
Measured inputs: `<list>`.
A: assumed inputs: `<ISL/OSL, active ratio, rate, SLO, headroom, growth>`.
Policy gates: `<deployment, residency/origin, license, platform, vendor>`.
Included pipeline stages: `<generator, embedder, reranker, vector DB, training, other>`.
I will report normal and failure capacity separately. Correct any assumption before I continue.
```

## Questions to skip

- Skip project/sponsor names, UI framework, bot persona, color scheme, and launch-event date; they do not change the resource model.
- Skip total employee login count when timestamped peak requests and token lengths exist.
- Skip exact prompt prose before a tokenizer/export exists; ask for token percentiles and prefix stability.
- Skip favorite model brand until residency, origin, license, capability, and quality gates are known.
- Skip “Do you want AI?” and generic maturity questions once the workload is defined.
- Skip department name as a load proxy; ask whether traffic is inline, interactive, agentic, streaming, or batch.

## Sources

- https://docs.nvidia.com/nim/benchmarking/llm/latest/overview.html
- https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html
- https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/parameters.html
- https://docs.nvidia.com/nim/large-language-models/1.0.0/optimization.html
- https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md
- https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index
- https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.3/html/working_with_accelerators/working-with-hardware-profiles_accelerators
- https://developer.nvidia.com/blog/enabling-horizontal-autoscaling-of-enterprise-rag-components-on-kubernetes/
- https://huggingface.co/docs/peft/main/developer_guides/memory_efficient_training
- https://huggingface.co/ibm-granite/granite-3.3-8b-instruct
- https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct
- https://huggingface.co/blog/starcoder2
- https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/
