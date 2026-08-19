# 15-developer Qwen3.8-27B on RHOAI (PoC) — Quick Reference

All GPU counts, tok/s, host BOM and $ from `scripts/size.py` (traces in `sizing/`). Indicative cost dated **2026-08-19**. This is a **Dev/PoC, one-replica** design; production replica-HA is called out separately and is **not** inside the recommended GPU count.

## 1. GPUs first — State normal and failure-capacity GPUs before narrative.

| Item | Recommended | Alternate | Provenance |
|---|---|---|---|
| GPU count: PoC (normal) / production replica-HA | **1 / 2** | 1× H200 (BF16, no quant) / 2× H200 | `sizing/agent-qwen27b-fp8-128k.md`, `sizing/agent-qwen27b-fp8-ha-replica.md` |
| GPU SKU / model / HBM | NVIDIA **H100 80GB** SXM5 or PCIe (HBM3 / HBM2e) | H200 141GB SXM (HBM3e); budget: RTX PRO 6000 96GB + FP8 | `references/gpu-catalog.md` |
| Per-node shape | **1 GPU used now**; buy a **2× H100-80GB PCIe** worker so replica-HA is a second pod, not a second chassis | 1× H200 on a 1–2 GPU PCIe/SXM node | `size.py host` `sizing/host-2xH100-PCIe.md` |
| Generator model @ revision | `Qwen/Qwen3.8-27B-FP8` (base `Qwen/Qwen3.8-27B`, Hub lastModified 2026-08-14) | Native BF16 `Qwen/Qwen3.8-27B` on 1× H200 or 2× H100 TP2 | `models/qwen3.8-27b-fp8.json`, `models/qwen3.8-27b.json` |
| Replicas; TP / PP / DP | PoC: **1 replica, TP=1, PP=1**; production: 2 replicas, TP=1 | BF16-on-H100: TP=2 on 2 GPUs (prefer NVLink) | calculator `auto` TP |
| Precision; served context | **FP8 weights / FP16 KV**; `--max-model-len 128000` | BF16 weights (no quant); or FP8 weights + FP8 KV for extra KV slots | user: 64k–128k agent context; profile default 128k |
| Engine / version | RHOAI 3.4 + Red Hat AI Inference 3.4.1 (`registry.redhat.io/rhaii/vllm-cuda-rhel9:3.4.1`, vLLM v0.18.0); KServe Raw `InferenceService` | llm-d not required at 1 replica | `references/redhat-ai-stack.md` |

**Do not buy L40S-48GB for this model at 128k.** BF16 needs TP=2 over PCIe and modeled decode is **11.1 tok/s/user** (below the 15 tok/s floor). FP8+KV-FP8 fits 1× L40S but modeled decode is **13.3 tok/s/user**, still under SLO (`sizing/agent-qwen27b-bf16-128k.md`, `sizing/agent-qwen27b-fp8-kvfp8-128k.md`).

## 2. CPU, RAM, storage, network — Give per-node and cluster resources for every pipeline stage.

GPU-worker figures from `size.py host` (`references/node-and-network.md` §1 / §3). Platform nodes are **separate** from GPU count.

| Resource | Per GPU worker (recommended 2× H100-80GB PCIe) | Cluster | Consumer / why |
|---|---:|---|---|
| CPU / host RAM | Floor **12 physical cores / 320 GB**; target 24–32 cores | Same (1 GPU worker) | Host RAM ≥ 2× GPU HBM (`node-and-network.md` §1); 6 physical cores/GPU floor, 12–16/GPU target. vLLM pod: ≥2×(2+N) vCPU; RH 1-GPU examples 2–6 CPU / 16–32 GiB for 8B — 27B FP8 weight load needs a higher pod limit (UNVERIFIED exact; start **8 CPU / 64 GiB** limit). |
| Local NVMe / shared storage | **1 TB min / 2 TB target** NVMe; plus cluster S3 | S3 required by RHOAI 3.4; OCI ModelCar or PVC for weights | ≥2× largest artifact (BF16 55.6 GB; keep BF16 + FP8). Cold start >10B: hours + minutes unless ModelCar/PVC (`redhat-ai-stack.md` §3). |
| East-west / north-south network | **2× 100 GbE**; **no RDMA** | Front-end 25–100 GbE to API | TP=1, single-node replicas: `node-and-network.md` §3 pattern (a). IB/RoCE only if you later add multi-node TP or llm-d P/D. |
| Auxiliary services | None sized | — | No RAG / embedder / reranker / fine-tune in scope. |
| RHOAI / OCP platform (not GPUs) | — | **3** control-plane (min 4 CPU / 16 GB / 100 GB); **2** RHOAI workers × 8 CPU / 32 GiB; optional 3 infra × 4 CPU / 24 GB | `redhat-ai-stack.md` §3. List as separate BOM lines. |
| GPU-worker IT power | **910 W** (2× H100 PCIe, TDP×1.30) | + platform nodes (not in `size.py host`) | `sizing/host-2xH100-PCIe.md`. 1× H100 SXM share of DGX 8-GPU node = 1275 W (`host-1xH100.md`). |

1-GPU minimum (if they refuse a 2-GPU chassis): 6 physical cores floor / 12–16 target, **160 GB** host RAM, 1–2 TB NVMe, 2× 100 GbE, 1275 W IT (`sizing/host-1xH100.md`).

## 3. Concurrency envelope at peak — Report humans, arrivals, sequences, latency, and throughput together.

Reserves included: calculator GPU count includes the `1.30` burst reserve and `0.20` headroom; it excludes rolling-update `+100%` and N+1 node capacity. PoC `--ha-mode none --replicas-min 1`.

Same replica serves **developer chat and coding agents**. Sized to the **agentic-coding** envelope (it dominates).

| Metric | Normal peak (PoC, 1 replica) | Failure (0 replicas) | SLO | Provenance |
|---|---:|---:|---|---|
| Total / peak-active users; arrivals | 15 seats; **A:** 15% active; **A:** 0.5 tasks/active-dev-h | PoC has **no** HA — replica down = outage | — | seats measured; active fraction/rate **A:** profile |
| In-flight **model calls** (not humans) | raw **1.03** → burst **2** → planned **3** | 0 | — | Little's law; `workload.concurrency_note` in `agent-qwen27b-fp8-128k.json` |
| Requests/replica; memory slots | 3 planned; **5** KV slots on 1× H100 FP8 | — | — | `users_per_replica_memory=5` |
| ISL / OSL p50, p95, p99 | **A:** 32,000 / 1,000 per agent call (profile; not measured) | same | — | `use-case-profiles.md` agentic-coding |
| TTFT p95 (modeled); TPOT (modeled) | **0.52 s**; **20.9 ms/token** | n/a | TTFT **≤5 s**; ≥15 tok/s/path | `modeled_ttft_s_at_batch`, `modeled_tpot_ms_at_batch` — UNVERIFIED until load test |
| Output tok/s/user; tok/s/system | **47.7** / **95.5** (H100 FP8, MBU=0.50) | n/a | ≥15 tok/s/user | sensitivity 0.35/0.65 MBU: 37 / 67 single-stream tok/s, still 1 GPU |
| Queue/error p95; prefix cached tokens/rate | UNVERIFIED (no trace) | — | — | **A:** prefix-hit 0.775 (prefill compute only) |
| Agent calls/task; fan-out | **A:** 30 calls/task; **2×** fan-out | same | — | profile |
| Developer-chat on same replica | planned **2** in-flight (raw 0.055) | — | TTFT ≤2 s; ≥25 tok/s | `sizing/chat-qwen27b-fp8.md` — absorbed by the agent replica |

## 4. Model picks and why — Name the smallest accepted model per role and one decision-specific reason.

| Role | Pick | One-line why | Quality gate | License / origin / access |
|---|---|---|---|---|
| Generator (customer-specified) | `Qwen/Qwen3.8-27B-FP8` | Customer named Qwen3.8-27B; official FP8 fits **1× H100 at 128k** with 5 KV slots vs 3 planned; hybrid 16 full-attn / 48 linear layers keeps KV at 8.39 GB/request (full-attn layers only). | SWE-bench / in-repo agent tasks; **FP8 accuracy vs BF16** before locking the quant | Apache-2.0 · Qwen/CN · ungated |
| Generator (no-quant) | `Qwen/Qwen3.8-27B` BF16 | Same checkpoint; 55.6 GB weights. 1× H200 or 2× H100 TP2. | same, skip quant eval | Apache-2.0 · Qwen/CN · ungated |
| US-origin runner-up | `google/gemma-4-31B-it` | Apache-2.0, US, 30.7B, tools=true, 262k. **Heavier KV** (21.8 GB/request) → 2× H100 even at 15 users. Only if origin policy changes. | same | Apache-2.0 · Google/US · ungated |
| Coding specialist (not requested) | `Qwen/Qwen3-Coder-Next` | Catalog coding-chat primary (80B/3.9B MoE, tools=true) but **4× H100 BF16** at 128k — worse BOM than the 27B they asked for. | — | Apache-2.0 · Qwen/CN |
| Embedder / reranker | N/A | No RAG in scope | — | — |
| Router / classifier | N/A | Single model | — | — |
| Vision / speech / guardrail | N/A | 27B is a VLM (`image-text-to-text`) but this engagement is text agents/chat | — | — |

RedHatAI siblings (`RedHatAI/Qwen3.8-27B`, `-INT4`, `-NVFP4`) exist and are Apache-2.0; they are **not** on the RHAIS 3.0 validated-models table (`model-catalog.md` §RedHatAI). Origin of quantised copies follows the **upstream** org (Qwen/CN), not the RedHatAI uploader.

## 5. Assumptions and exclusions — Expose every default that can change GPU, SLO, or cost.

| Assumption / exclusion | Value | Sensitivity | Owner / validation date |
|---|---|---|---|
| A: workload mix | Mixed chat + agents, **no FIM on this model**; size to agentic-coding | FIM on 27B would miss the ≤300 ms TTFT class; a small FIM model is a later add | Confirmed this interview |
| A: seats → concurrency | 15 seats, no telemetry | 2–3× seats still fits 1× H100 FP8 until ~45 seats (KV 5 slots) | Measure `vllm:num_requests_running+waiting` |
| A: active fraction / rate / calls / fan-out / W | 15%; 0.5 tasks/h; 30 calls/task; 2×; 55 s | Linear in GPU in-flight count | Peak 1- and 5-min traces |
| A: ISL / OSL / served context | 32k / 1k; **128k** max-model-len | 64k BF16 already fits 1× H100; 262k native window is **not** what we size | Tokenizer histograms |
| A: SLO | TTFT ≤5 s; ≥15 tok/s/user (agentic) | L40S / RTX PRO BF16 fail the 15 tok/s floor | Load test |
| A: HA | PoC **1 replica**; production default would be 2 | GPU count 1 → 2 with no other change (FP8) | Confirm before prod |
| A: FP8 is free on quality | Official `Qwen3.8-27B-FP8` | If eval fails: 1× H200 or 2× H100 BF16 | Task eval vs BF16 |
| A: decode MBU 0.50 / MFU 0.40 / prefill MFU 0.40 | UNVERIFIED planning defaults | H100 FP8 stays 1 GPU at MBU 0.35 and 0.65 | `vllm bench serve` |
| A: 48 Mamba/linear KV states omitted | `kv_formula` note | Understates HBM; hybrid still far cheaper than dense 27B | Profile / vLLM logs |
| A: no origin/licence restriction | Qwen/CN Apache-2.0 OK | US-only → Gemma 4 31B, **2 GPUs** | Legal |
| A: no RAG, no fine-tune | excluded | Would add embedder GPU and/or TrainJob isolation | — |
| UNVERIFIED: OpenShift / colo / support $ | quote fields = 0 | Raises on-prem TCO | Red Hat quote |
| UNVERIFIED: Qwen3.8-27B not RHAIS-3.0-table validated | RedHatAI copies exist | Serving is Enabled, not Validated | GuideLLM + lm-eval on target GPU |

## 6. What saturates first — Name the bottleneck, evidence, threshold, and expansion action.

- First bottleneck: **GPU HBM / KV pool** (`binding_constraint: memory` on every compared SKU). Prefill TTFT and decode SLO are not binding at 15 developers.
- Evidence and trigger: 1× H100 FP8 has **5** 128k-resident slots vs **3** planned in-flight. Occupancy → 5 concurrent 128k sequences, or `vllm:gpu_cache_usage_perc` sustained >0.80, or `vllm:num_requests_waiting` p95 > 2 for 5 min.
- Next action: (1) `--kv-cache-dtype fp8` (10 slots on the same GPU), (2) second replica on the spare H100 (production HA), (3) H200 if they refuse quant, (4) llm-d P/D only if long-ISL TTFT fails the load test.

## 7. Validation gate — Give the exact reproducible test required before purchase or acceptance.

- Command/config and replay: vLLM v0.18 / RHAII 3.4.1; `--max-model-len 128000 --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --enable-prefix-caching --max-num-seqs 6` plus auto tool choice (parser string: confirm against vLLM 0.18 Qwen3.5 family — UNVERIFIED here). Replay **ISL 32k / OSL 1k**, concurrency **3** (planned) and **5** (memory ceiling), prefix-cache on and off, `Qwen/Qwen3.8-27B-FP8` and BF16 side-by-side on the same prompts.
- Acceptance: TTFT p95 **≤5 s**; decode **≥15 tok/s/user** at concurrency 3; error rate <1%; no OOM at 5× 128k sequences; FP8 quality within agreed delta of BF16 on the team's agent/chat eval.
- Matrix: 6k/500 (developer-chat), 32k/1k (agent), 64k and 128k max-model-len, concurrency 1/3/5, prefix-hit 0 and ~0.8, Recreate rollout, one-replica failure (expected full outage on PoC).
