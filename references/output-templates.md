# Sizing output templates

Fill every placeholder. Mark provenance as `measured`, `source-derived`, `A:` (assumption), or `UNVERIFIED`. Never publish a context-free GPU count.

## Quick Reference sheet

Keep to one or two pages; lead with deployable hardware, then prove the peak envelope.

```markdown
# <use case> — Quick Reference

## 1. GPUs first — State normal and failure-capacity GPUs before narrative.

| Item | Recommended | Alternate | Provenance |
|---|---|---|---|
| GPU count: normal / N+1 | <n / n> | <n / n> | <...> |
| GPU SKU / model / HBM | <exact SKU / GB> | <...> | <...> |
| Per-node shape | <GPUs/node × nodes> | <...> | <...> |
| Generator model @ revision | <...> | <...> | <...> |
| Replicas; TP / PP / DP | <...> | <...> | <...> |
| Precision; served context | <...; tokens> | <...> | <...> |
| Engine / version | <RHAI/vLLM/llm-d + version> | <...> | <...> |

## 2. CPU, RAM, storage, network — Give per-node and cluster resources for every pipeline stage.

| Resource | Per node | Cluster | Consumer / why |
|---|---:|---:|---|
| CPU / host RAM | <cores / GiB> | <...> | <tokenization, routing, tools, KV offload, DB> |
| Local NVMe / shared storage | <TB / performance> | <...> | <weights, cache, datasets, checkpoints> |
| East-west / north-south network | <GbE/RDMA/topology> | <...> | <TP/PP, P/D, WEP, storage, API> |
| Auxiliary services | <resource each> | <replicas> | <embedder, reranker, DB, guardrail, speech/vision, sandboxes> |

## 3. Concurrency envelope at peak — Report humans, arrivals, sequences, latency, and throughput together.

Reserves included: the calculator GPU count includes the `1.30` burst reserve and `0.20` headroom; it excludes rolling-update `+100%` and N+1 node capacity.

| Metric | Normal peak | Failure | SLO | Provenance |
|---|---:|---:|---:|---|
| Total / peak-active users; arrivals | <n / n; req/s> | <...> | <...> | <...> |
| In-flight sequences; requests/replica | <n; n> | <...> | <...> | <...> |
| ISL / OSL p50, p95, p99 | <...> | <...> | <...> | <...> |
| TTFT p95/p99; TPOT p95/p99 | <ms; ms/token> | <...> | <...> | <...> |
| Output tok/s/user; tok/s/system | <...; ...> | <...> | <...> | <...> |
| Queue/error p95; prefix cached tokens/rate | <...; ...> | <...> | <...> | <...> |
| Agent calls/task; fan-out | <...; ...> | <...> | <...> | <...> |

## 4. Model picks and why — Name the smallest accepted model per role and one decision-specific reason.

| Role | Pick | One-line why | Quality gate | License / origin / access |
|---|---|---|---|---|
| Generator | <...> | <...> | <...> | <...> |
| Embedder / reranker | <.../N/A> | <...> | <retrieval eval> | <...> |
| Router / classifier | <.../N/A> | <...> | <accuracy/calibration> | <...> |
| Vision / speech / guardrail | <.../N/A> | <...> | <task eval> | <...> |

## 5. Assumptions and exclusions — Expose every default that can change GPU, SLO, or cost.

| Assumption / exclusion | Value | Sensitivity | Owner / validation date |
|---|---|---|---|
| A: <...> | <...> | <...> | <...> |
| UNVERIFIED: <...> | <...> | <...> | <...> |

## 6. What saturates first — Name the bottleneck, evidence, threshold, and expansion action.

- First bottleneck: <HBM/KV, prefill, decode, queue, CPU, NVMe, fabric, embedder, reranker, vector DB>.
- Evidence and trigger: <benchmark/metric; threshold + duration>.
- Next action: <replica/GPU/context/cache/pipeline change>.

## 7. Validation gate — Give the exact reproducible test required before purchase or acceptance.

- Command/config and replay: <engine flags; dataset; tokenizer>.
- Acceptance: <TTFT/TPOT/e2e/TPS/error/queue/quality thresholds>.
- Matrix: <ISL/OSL, concurrency, request rate, EOS, cache, normal + failure>.
```

## Right-Sizing Report

Use this as the auditable design and calculation trail behind the Quick Reference.

```markdown
# <engagement>-sizing-report.md

## 1. Executive decision — State recommendation, alternate, delivered envelope, boundary, and top risk.

| Recommendation | Alternate | Delivers | Cost/growth boundary | Top risk |
|---|---|---|---|---|
| <...> | <...> | <capacity, SLO, availability> | <...> | <...> |

## 2. Requirements and policy gates — Record workload, deployment, policy, availability, growth, and budget constraints.

| Requirement / gate | Decision | Provenance | Hardware consequence |
|---|---|---|---|
| <...> | <...> | <measured/source/A:/UNVERIFIED> | <...> |

## 3. Model selection and why — Give a per-model rationale tied to evaluation, constraints, and resources.

| Role | Model @ revision | Precision / context | Per-model rationale | Gate/result | License / origin / access |
|---|---|---|---|---|---|
| Generator | <...> | <...> | <one concise rationale blurb> | <...> | <...> |
| Embedder | <.../N/A> | <...> | <one concise rationale blurb> | <...> | <...> |
| Reranker | <.../N/A> | <...> | <one concise rationale blurb> | <...> | <...> |
| Router/classifier | <.../N/A> | <...> | <one concise rationale blurb> | <...> | <...> |
| Vision/speech/guardrail | <.../N/A> | <...> | <one concise rationale blurb> | <...> | <...> |

Rejected: <model — quality, policy, latency, memory, or access reason>.

## 4. Workload evidence — Document trace/tokenizer/cleaning plus token, arrival, burst, cache, and task distributions.

| Metric | p50 | p95 | p99 / peak | Provenance |
|---|---:|---:|---:|---|
| ISL / OSL; arrivals/s | <...> | <...> | <...> | <...> |
| Prefix cached tokens/rate; cancellation | <...> | <...> | <...> | <...> |
| Session turns or calls/task; fan-out/duration | <...> | <...> | <...> | <...> |

## 5. Concurrency — Show Little's-law arithmetic; separate model-call residence from tool wait.

~~~text
lambda_peak = <N × active fraction × req/h ÷ 3600, or observed peak>
C_raw       = <lambda_peak × residence seconds>
C_plan      = <ceil(C_raw × A: burst reserve)>
C_failure   = <capacity with one replica/node/zone unavailable>
~~~
| Scenario | Arrivals | Residence | Raw | Reserve | Planned | Notes |
|---|---:|---:|---:|---:|---:|---|
| Low / base / high / failure | <...> | <...> | <...> | <...> | <...> | <...> |

## 6. GPU memory and compute — Account for weights, KV, runtime reserve, context, parallelism, replicas, and failure.

| Component | Per replica | Cluster | Method / evidence |
|---|---:|---:|---|
| Weights; KV at planned concurrency | <GiB; GiB> | <...> | <...> |
| Runtime/activation reserve | <GiB> | <GiB> | <...> |
| GPUs normal/failure; TP/PP/DP | <...> | <...> | <...> |

Fine-tuning: <parameters, gradients, optimizer, activations, batch/accumulation, checkpoints, isolation>.

## 7. CPU, RAM, storage, network — Convert the GPU design into deployable node and cluster requirements.

| Resource | Per node | Cluster | Consumer / rationale |
|---|---:|---:|---|
| CPU/RAM; local/shared storage | <...> | <...> | <...> |
| East-west/north-south fabric | <...> | <...> | <...> |
| Embedder/reranker/vector DB/tools | <...> | <...> | <...> |

## 8. Benchmark method and results — Pin every version, flag, topology, replay, warm-up, EOS, cache, and failure state.

| Config | Workload | Concurrency/RPS | TTFT p95/p99 | TPOT p95/p99 | TPS user/system | Queue/error | Quality | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---|
| <...> | <ISL/OSL/cache> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |

## 9. Deployable architecture — Specify platform objects, routing, queues, scaling, placement, observability, security, and failure domains.

- Deployment/placement: <RHOAI/llm-d, RHEL AI, Kubernetes, bare metal; hardware profiles>.
- Routing and scaling: <cache/P-D/WEP; running/waiting/KV/TTFT metrics; min/max replicas>.
- Operations: <observability; security; disconnected operation; failure domains>.

## 10. Growth path — Tie `12/24/36`-month demand to triggers and topology-safe increments.

| Horizon / trigger | Demand | Capacity action | Rack/power/network/storage impact | Lead time / availability status |
|---|---:|---|---|---|
| Now / 12 / 24 / 36 months | <...> | <...> | <...> | <quote lead time / catalog status> |

## 11. Cost (indicative) — Keep prices `UNVERIFIED` until region, date, contract, support, power, and utilization are attached.

| Option | Capex | Monthly opex | Power/support | Utilization | Basis/date | Confidence |
|---|---:|---:|---|---:|---|---|
| Good / better / best | <...> | <...> | <...> | <...> | <...> | <...> |

Sensitivity: <traffic, ISL, OSL, cache, model, quantization, growth, energy>.

## 12. Assumptions & validation plan — Assign each assumption/gap an effect, test, owner, gate, and due date.

| Assumption / gap | Value | Effect if wrong | Validation | Owner / due | Status |
|---|---|---|---|---|---|
| A: <...> | <...> | <...> | <pilot/load/quality test> | <...> | Open |
| UNVERIFIED: <...> | <...> | <...> | <source/quote/policy> | <...> | Open |

Plan: <pilot sequence; acceptance criteria; expansion triggers; rollback>.

## Appendix — Attach sources, calculations, raw results, exact commands, and model cards/configs.
```

## Sources

- https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html
- https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/sizing-guidelines.html
- https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/performance-and-scale-methodology.html
- https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index
- https://docs.redhat.com/en/documentation/red_hat_ai_inference_server/3.4/html-single/vllm_server_arguments/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.3/html/working_with_accelerators/working-with-hardware-profiles_accelerators
- https://docs.vllm.ai/en/latest/features/per_request_metrics/
- https://docs.vllm.ai/en/v0.12.0/design/metrics/
- https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383
