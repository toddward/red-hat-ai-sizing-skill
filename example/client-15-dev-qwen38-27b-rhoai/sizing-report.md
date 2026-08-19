# client-15-dev-qwen38-27b-rhoai — sizing-report.md

15 developers, mixed **developer chat + coding agents** (no FIM on this model), hosting **Qwen3.8-27B** on **on-prem RHOAI**. All GPU, tok/s, host and $ figures are from `scripts/size.py` (JSON/MD traces in `sizing/`) or a quoted rule. Indicative cost dated **2026-08-19**.

## 1. Executive decision — State recommendation, alternate, delivered envelope, boundary, and top risk.

| Recommendation | Alternate | Delivers | Cost/growth boundary | Top risk |
|---|---|---|---|---|
| **1× H100-80GB** serving `Qwen/Qwen3.8-27B-FP8`, TP=1, `--max-model-len 128000`, **1 replica** (PoC). Buy a **2× H100-80GB PCIe** worker so production replica-HA is a second pod on the same node. | **1× H200-141GB** native BF16 (skip quant) **or** 2× H100 TP2 BF16. Budget: 1× RTX PRO 6000 96GB + FP8 (meets 15 tok/s; GDDR7, no NVLink). | 3 planned in-flight agent calls (15 seats, profile Little's law); modeled TTFT 0.52 s / 47.7 tok/s/user on H100 FP8; 5 KV slots at 128k. | GPU-only on-prem planning default **$25k/H100**; 1 GPU 3-yr TCO **$819/mo** at 30% util (excludes host, OpenShift, colo, support). 2-GPU node **$1,639/mo**. | No measured trace: seats ≠ concurrency. FP8 quality unproven on their code/agent eval. PoC has **zero** HA. |

## 2. Requirements and policy gates — Record workload, deployment, policy, availability, growth, and budget constraints.

| Requirement / gate | Decision | Provenance | Hardware consequence |
|---|---|---|---|
| Workload | Mixed developer-chat + agentic-coding; **no FIM** on this 27B | measured (interview) | Size to `agentic-coding`; chat is absorbed |
| Demand evidence | 15 developer **seats** only | measured; concurrency **A:** | Little's law + 1.30 burst + 0.20 headroom → 3 in-flight |
| Peak pattern | **A:** business hours + 1.30 burst | **A:** | Warm 1 replica; no flash-event case |
| Context | 64k–128k agent / long files; served **128k** | measured band; 128k = profile default | KV 8.39 GB/request at FP16; 128k is `--max-model-len`, not the 262k native window |
| Output | **A:** 1,000 tokens/agent call; 500 chat | **A:** profile | Residence / decode |
| SLO | **A:** agent TTFT ≤5 s, ≥15 tok/s/path; chat TTFT ≤2 s, ≥25 tok/s | **A:** | Rules out L40S (and RTX PRO at BF16) |
| Capability | Customer named Qwen3.8-27B; tools required | measured | Inspect `supports_tools_hint=true`; 27.8B dense hybrid |
| Where it runs | On-prem, local RHOAI | measured | Buy NVIDIA DC SKUs; no cloud-burst required |
| Origin | **A:** no restriction | **A:** (they picked Qwen/CN) | CN Apache-2.0 admissible |
| Licence | Apache-2.0 on this model; **A:** commercially usable | inspect `license=apache-2.0` | Ungated; no HF token for pull |
| Platform | RHOAI 3.4 + vLLM (RHAII 3.4.1) | measured | KServe Raw InferenceService; llm-d not justified at 1 replica |
| Hardware owned | None; NVIDIA DC SKUs | measured | Compare H100 / H200 / L40S / B200 / RTX PRO / H100 PCIe |
| Availability | **Dev/PoC, 1 replica** | measured | `--ha-mode none --replicas-min 1`; production would be 2 GPUs |
| Growth | **A:** 24-month view; 2–3× seats called out as path | **A:** | 30 seats still 1 GPU FP8; ~45 seats hits 5-slot KV ceiling |
| Pipeline extras | No RAG, no fine-tune | **A:** | No embedder / TrainJob GPUs |
| Budget | **A:** good / better / best; no cap | **A:** | §11 |

## 3. Model selection and why — Give a per-model rationale tied to evaluation, constraints, and resources.

Live survey (2026-08-19):

```bash
python3 scripts/hf_lookup.py survey --search "Qwen/Qwen3.8-27B" --limit 15
python3 scripts/hf_lookup.py survey --author RedHatAI --search Qwen3.8-27B --limit 20
python3 scripts/hf_lookup.py survey --task text-generation --search Qwen3-Coder --limit 15
python3 scripts/hf_lookup.py survey --search gemma-4-31B --limit 10
python3 scripts/hf_lookup.py inspect <id> --check-tools --format json
```

Official Hub ids: `Qwen/Qwen3.8-27B` (1,006,235 downloads, lastModified 2026-08-14), `Qwen/Qwen3.8-27B-FP8` (1,063,646 downloads). RedHatAI: `RedHatAI/Qwen3.8-27B`, `-INT4`, `-NVFP4` (no RedHatAI FP8; use the official FP8). Profiles in `models/`.

| Role | Model @ revision | Precision / context | Per-model rationale | Gate/result | License / origin / access |
|---|---|---|---|---|---|
| Generator | `Qwen/Qwen3.8-27B-FP8` (base `Qwen/Qwen3.8-27B`) | FP8 / served 128k (native 262,144) | Pick Qwen/Qwen3.8-27B as the default general instruct and vision model. It is Apache-2.0, ungated, 27.8B dense with hybrid linear+full attention and a 262k native window (YaRN to 1M on the card), and it was the Aug 2026 Hub-trending 30B-class checkpoint. The vendor card reports 61.7 SWE-bench Pro and 73.0 Terminal Bench 2.1 (Terminus) versus other open 30B-class models; serve the official FP8 or RedHatAI NVFP4/INT4 siblings on one GPU. For **this** engagement the official FP8 is the hardware win: 29.17 GB weights, 1× H100, 5 KV slots at 128k vs 3 planned. Inspect: `supports_tools_hint=true`, 16 full-attn + 48 linear layers (KV only on the 16). | Agent tool-calls + repo coding eval; **FP8 vs BF16 quality** | Apache-2.0 · Qwen/CN · gated=no |
| Generator (no-quant) | `Qwen/Qwen3.8-27B` | BF16 / 128k | Same card. 55.56 GB weights. 1× H100 does **not** fit 128k BF16 without TP=2 (or KV-FP8, which is tight: 3/3 slots). | Skip quant eval | Apache-2.0 · Qwen/CN |
| US-origin runner-up | `google/gemma-4-31B-it` | BF16 / 128k | Pick google/gemma-4-31B-it when the user requires US origin for general chat or vision. It is Apache-2.0, ungated, 30.7B dense hybrid SWA+full with a 256k window (config 262144), and multimodal. RedHatAI publishes FP8-dynamic, FP8-block, and NVFP4 variants. Here origin is unrestricted, and Gemma's KV is 21.8 GB/request → **2× H100**. | same | Apache-2.0 · Google/US |
| Coding specialist (rejected as primary) | `Qwen/Qwen3-Coder-Next` | BF16 / 128k | Pick Qwen/Qwen3-Coder-Next for coding chat and agentic coding. It is Apache-2.0, ungated, 80B/3B hybrid MoE, 256k context, non-thinking, and ships a qwen3_coder tool-call parser for vLLM/SGLang (inspect tools hint=true). Calculator: **4× H100** at 128k BF16. Customer asked for the 27B. | — | Apache-2.0 · Qwen/CN |
| Embedder / reranker / router / vision / speech | N/A | — | No RAG, no FIM tier, no ASR. The 27B is a VLM (`pipeline_tag=image-text-to-text`) but this engagement is text. | — | — |

Rejected: L40S as the GPU (SLO), serving the 262k native window (KV cost), Coder-Next as the first model (4 GPUs), Gemma as primary (2 GPUs, origin not required), community GGUF/abliterated re-uploads from the text-generation survey.

INT4 (`RedHatAI/Qwen3.8-27B-INT4`) puts the 27B on 1× L40S at 20.9 tok/s — only if they insist on L40S **and** pass an INT4 quality gate. NVFP4 is Blackwell-only; inspect `params_total_B=19.87` disagrees with the 27.8B card — treat as UNVERIFIED and do not size procurement to it.

## 4. Workload evidence — Document trace/tokenizer/cleaning plus token, arrival, burst, cache, and task distributions.

No timestamped vLLM trace and no tokenizer export. Everything below except seat count is **A:**.

| Metric | p50 | p95 | p99 / peak | Provenance |
|---|---:|---:|---:|---|
| Seats | 15 | 15 | 15 | measured |
| ISL / OSL (agent call) | **A:** 32,000 / 1,000 | — | — | agentic-coding profile |
| ISL / OSL (developer chat) | **A:** 6,000 / 500 | — | — | developer-chat profile |
| Served context | 128,000 | 128,000 | 262,144 native (not served) | interview 64k–128k; we serve 128k |
| Arrivals (agent calls/s) | — | — | **A:** 0.03125 | 15 × 0.15 × 0.5 × 30 / 3600 |
| Prefix hit | **A:** 0.775 | — | — | profile; affects prefill FLOPs only |
| Calls/task; fan-out | **A:** 30; 2 | — | — | profile |
| Chat req/active-dev-h | **A:** 4 | — | — | profile |

## 5. Concurrency — Show Little's-law arithmetic; separate model-call residence from tool wait.

Agentic coding (`references/use-case-profiles.md`; calculator `raw_concurrent`):

```text
lambda_peak = 15 × 0.15 × 0.5 tasks/h × 30 calls/task / 3600 = 0.03125 calls/s
C_raw       = 0.03125 × 55 s × 2 fan-out                     = 1.03125
C_burst     = ceil(1.03125 × 1.30)                           = 2     # size.py
C_plan      = ceil(2 × 1.20 headroom)                        = 3     # planned_concurrent
C_failure   = 0   # PoC, one replica, ha-mode none
```

Developer-chat on the same replica: raw 0.0549 → burst 1 → planned 2. Negligible next to agents. GPU concurrency is **in-flight model sequences**, not 15 humans. Tool/sandbox wait is not GPU occupancy.

| Scenario | Arrivals | Residence | Raw | Reserve 1.30 | Planned +0.20 | Notes |
|---|---:|---:|---:|---:|---:|---|
| Base (15 seats, profile) | 0.03125 /s | 55 s | 1.03 | 2 | **3** | Binding input to `size.py` |
| Chat only | ~0.0025 /s | 22 s | 0.055 | 1 | 2 | Same replica |
| 30 seats (2×) | 0.0625 /s | 55 s | 2.06 | 3 | 4 | Still ≤5 H100-FP8 slots |
| 45 seats (3×) | 0.09375 /s | 55 s | 3.09 | 5 | 6 | **Exceeds 5 slots** → 2nd replica |
| Production HA | 0.03125 /s | 55 s | 1.03 | 2 | 3 | 2 replicas / 2 GPUs (`production_ha`) |
| Node-down HA | same | same | same | same | 3 | 3 GPUs / 2 nodes (`node_ha`) |

## 6. GPU memory and compute — Account for weights, KV, runtime reserve, context, parallelism, replicas, and failure.

Weights: 27.781B × 1.05 B/param (FP8) = **29.17 GB**; BF16 = **55.56 GB**. KV (GQA, 4 KV heads, head_dim 256, **16 full-attn layers**): `2*4*256*2*(16*128000)` = **8.39 GB/request** FP16; 4.19 GB FP8 KV. 48 linear/Mamba states **omitted** (UNVERIFIED). Usable = 0.90 × GPU HBM.

| Component | Per replica (H100 FP8, 128k) | Cluster (PoC 1 replica) | Method / evidence |
|---|---:|---:|---|
| Weights; KV at planned concurrency | 29.17 GB; 3 × 8.39 = 25.2 GB | same | `size.py`; KV pool 42.83 GB |
| Runtime/activation reserve | 8.00 GB (the 0.10 of 80 GB outside gpu-mem-util) | 8 GB | `overhead_gb_per_replica` |
| Memory slots / SLO users | 5 / 5 | 5 | `users_per_replica_memory` |
| GPUs normal/failure; TP/PP/DP | **1 / 0**; TP1/PP1 | 1 GPU worker | `--ha-mode none` |
| Modeled TTFT / tok/s/user / system tok/s | 0.518 s / 47.7 / 95.5 | same | MBU 0.50 UNVERIFIED |
| vLLM args | `--max-model-len 128000 --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --enable-prefix-caching --max-num-seqs 6` | — | `recommended_vllm_args` |

Compare (agentic-coding, 15 users, 128k, 1 replica, `--ha-mode none`):

| Config | GPUs | TP | tok/s/user | TTFT s | Memory slots | Notes |
|---|---:|---:|---:|---:|---:|---|
| H100 BF16 | 2 | 2 | 50.4 | 0.55 | 10 | NVLink preferred for TP2 |
| H100 BF16 + KV FP8 | 1 | 1 | 27.5 | 1.04 | **3** (tight vs planned 3) | Cheapest lever if they refuse weight quant |
| **H100 FP8 (rec.)** | **1** | **1** | **47.7** | **0.52** | **5** | Official `Qwen3.8-27B-FP8` |
| H100 FP8 + KV FP8 | 1 | 1 | 50.8 | 0.52 | 10 | Next KV lever |
| H100 INT4 | 1 | 1 | 79.1 | 0.52 | 6 | Quality gate |
| H200 BF16 | 1 | 1 | 37.2 | 1.05 | 8 | No quant |
| H200 FP8 | 1 | 1 | 67.1 | 0.52 | 11 | Extra headroom |
| H100 PCIe FP8 | 1 | 1 | 28.8 | 0.67 | 5 | Meets SLO; practical PoC SKU |
| B200 FP8 | 1 | 1 | 114 | 0.23 | 15 | Overkill for 15 seats |
| RTX PRO 6000 FP8 | 1 | 1 | 22.8 | 1.02 | 6 | Meets 15 tok/s; MBU 0.35 → 17.5 |
| RTX PRO 6000 BF16 | 1 | 1 | **12.7** | 2.05 | 3 | **Fails 15 tok/s** |
| L40S BF16 | 2 | 2 | **11.1** | 1.76 | 3 | **Fails SLO; TP over PCIe** |
| L40S FP8+KV FP8 | 1 | 1 | **13.3** | 1.39 | 3 | **Fails 15 tok/s** |
| L40S INT4 | 1 | 1 | 20.9 | 1.38 | 3 | Only if INT4 eval passes |
| Gemma-4-31B BF16 H100 | 2 | 2 | 40.5 | 0.61 | 3 | US-origin cost |
| Coder-Next BF16 H100 | 4 | 4 | 197 | 0.04 | 5 | Rejected vs 27B |

Sensitivity (H100 FP8, decode MBU 0.35 / 0.50 / 0.65): **1 GPU / 1 replica** in all three; single-stream 36.8 / 52.1 / 67.3 tok/s.

Fine-tuning: **out of scope**.

## 7. CPU, RAM, storage, network — Convert the GPU design into deployable node and cluster requirements.

| Resource | Per node | Cluster | Consumer / rationale |
|---|---:|---|---|
| GPU worker (recommended buy) | 2× H100-80GB PCIe; **320 GB** RAM min; **12** physical cores floor / **24–32** target; **1 TB** NVMe min / **2 TB** target; **2× 100 GbE**; **no RDMA**; **910 W** IT | 1 GPU worker | `sizing/host-2xH100-PCIe.md`. RAM ≥ 2× 160 GB HBM (`node-and-network.md` §1). Serve replica 1 on GPU 0; GPU 1 idle until HA or Recreate. |
| GPU worker (literal 1-GPU min) | 1× H100-80GB; **160 GB** RAM; 6 / 12–16 cores; 1–2 TB NVMe; 2× 100 GbE; 1275 W (DGX-share) | 1 | `sizing/host-1xH100.md` |
| H200 no-quant alt | 1× H200-141GB; **282 GB** RAM; 6 / 12–16 cores; 1–2 TB NVMe; 2× 100 GbE; 1275 W | 1 | `sizing/host-1xH200.md` |
| vLLM pod (K8s) | ≥6 vCPU (2×(2+1)); RAM limit **UNVERIFIED** for 27B — RH 8B examples 16–32 GiB; start **64 GiB** so 29 GB FP8 weights load | 1 pod PoC | `redhat-ai-stack.md` §3, §7 |
| Model storage | S3 (required) + OCI ModelCar or RWX PVC > model bytes | shared | BF16 55.6 GB + FP8 29.2 GB; 2× cache floor already in NVMe rule |
| OCP control plane | 4 CPU / 16 GB / 100 GB | **3** nodes | OCP 4.20 min; 24-worker table not needed |
| RHOAI platform | 8 CPU / 32 GiB | **2** workers | RHOAI 3.4 install min |
| Infra (optional) | 4 CPU / 24 GB | 0–3 | monitoring/ingress/registry |
| Fabric | No IB/RoCE | — | TP=1, single node. Add ≥200 Gb/s RDMA/GPU only for later P/D or multi-node TP |

## 8. Benchmark method and results — Pin every version, flag, topology, replay, warm-up, EOS, cache, and failure state.

No on-hardware run. Rows are **analytic** (`status: analytic planning estimate`; `assumption_status: UNVERIFIED throughput factors; benchmark before purchase`).

| Config | Workload | Concurrency/RPS | TTFT p95/p99 | TPOT p95/p99 | TPS user/system | Queue/error | Quality | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---|
| H100 FP8 TP1 (modeled) | 32k/1k, 128k max, prefix 0.775 | 3 planned / ~0.093 /s at batch | 0.52 s / UNVERIFIED | 20.9 ms / UNVERIFIED | 47.7 / 95.5 | UNVERIFIED | UNVERIFIED | planning only |
| H100 BF16 TP2 (modeled) | same | 3 | 0.55 s | — | 50.4 / — | UNVERIFIED | n/a (ref) | planning only |
| L40S FP8+KV FP8 (modeled) | same | 3 | 1.39 s | — | **13.3** / — | — | — | **fail** 15 tok/s |
| Pilot (required) | same + 6k/500 chat | 1, 3, 5; prefix 0 and on | measure | measure | measure | measure | FP8 vs BF16 eval | **gate** |

## 9. Deployable architecture — Specify platform objects, routing, queues, scaling, placement, observability, security, and failure domains.

- Deployment/placement: RHOAI 3.4, OCP 4.19.9+/4.20+, NVIDIA GPU Operator + NFD, Hardware Profile `nvidia.com/gpu`. Single-model serving = **KServe RawDeployment** `InferenceService` + vLLM `ServingRuntime`. Image `registry.redhat.io/rhaii/vllm-cuda-rhel9:3.4.1`. Taint/toleration `nvidia.com/gpu`. Do **not** enable llm-d (prefix-aware routing / P/D) until >1 replica with shared prefixes or TTFT fails; llm-d needs OCP ≥4.20 + Gateway API + RHCL + LWS.
- Routing and scaling: `minReplicas: 1`, `maxReplicas: 1` for PoC. **Recreate** (not RollingUpdate) so rollout does not need +100% GPUs. Production: `minReplicas: 2`, KEDA on `vllm:num_requests_waiting` target 2 (`redhat-ai-stack.md` §4).
- Serving flags: `--max-model-len 128000 --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --enable-prefix-caching --max-num-seqs 6`; `--enable-auto-tool-choice` and a Qwen3.5-family tool-call parser (exact parser name UNVERIFIED — confirm on vLLM 0.18 / RHAII 3.4). Optional later: `--kv-cache-dtype fp8`.
- Storage: S3 connection for the platform; ship weights as **OCI ModelCar** (`oci://`) to avoid multi-hour cold start of a >10B artifact.
- Operations: OpenShift user-workload monitoring (`vllm:num_requests_running`, `waiting`, `time_to_first_token_seconds`, `gpu_cache_usage_perc`). Air-gap: mirror `Qwen/Qwen3.8-27B-FP8` (ungated Apache-2.0). Failure domain: **one replica = one GPU = full outage** on PoC. Qwen3.8-27B is **not** on the RHAIS 3.0 validated-models table — treat as Enabled, not Validated.

Minimal predictor sketch (GPU count and memory are the 27B envelope, not the 8B RH example):

```yaml
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    model:
      modelFormat: {name: vLLM}
      runtime: vllm-runtime
      storageUri: oci://.../qwen3.8-27b-fp8
      resources:
        requests: {cpu: "4", memory: 32Gi, nvidia.com/gpu: "1"}
        limits:   {cpu: "8", memory: 64Gi, nvidia.com/gpu: "1"}
```

## 10. Growth path — Tie `12/24/36`-month demand to triggers and topology-safe increments.

| Horizon / trigger | Demand | Capacity action | Rack/power/network/storage impact | Lead time / availability status |
|---|---|---|---|---|
| Now (PoC) | 15 seats, 3 in-flight | 1× H100 FP8, 1 replica, Recreate | 1 GPU worker, 910 W if 2× PCIe chassis / 1275 W if 1× SXM share; 2× 100 GbE | H100 end-of-sale phase; still the common on-prem SKU. H200 shipping. |
| FP8 eval fails | same | Switch to 1× H200 BF16 **or** TP=2 on the second H100 (NVLink/NVL bridge) | Same node if 2× H100 NVL; else H200 chassis | Same |
| Production HA | same load | Second replica on the spare GPU (`production_ha` → 2 GPUs) | No new node if 2× PCIe was bought | Replica HA, not node HA |
| Survive node loss | same | `--ha-mode node` → **3 GPUs / 2 nodes** | Second GPU worker + still no RDMA at TP=1 | Quote second node |
| 12 mo, ~30 seats | planned ~4 in-flight | Still 1× H100 FP8 for **load**; HA still 2 | None | Recalc if ISL p95 >> 32k |
| 24 mo, ~45 seats **or** `gpu_cache_usage_perc` >0.80 | planned ~6 in-flight | 2nd replica (KV) or `--kv-cache-dtype fp8` first | Second GPU already in 2-GPU node | Cheapest lever first |
| 36 mo / long-ISL TTFT miss | larger ISL, more agents | H200/B200, or llm-d P/D over RDMA | Then add ≥200 Gb/s RoCE/IB per GPU | Do not pre-buy fabric |

H100 SXM is in end-of-sale; PCIe H100 LTB dates UNVERIFIED. If procurement lead time is long, **H200** is the cleaner buy (1 GPU BF16 at 128k, more KV).

## 11. Cost (indicative) — Keep prices `UNVERIFIED` until region, date, contract, support, power, and utilization are attached.

`size.py cost`, dated **2026-08-19**. On-prem uses gpu.calc planning default **$25,000 per H100** / **$32,000 per H200**, PUE 1.54, $0.0871/kWh. **Excludes** host chassis not in the GPU line, OpenShift, colo, support, NVIDIA list. OpenShift AI Accelerator sub is a **quote field**. Street H100 25k–40k; 8-GPU node 250k–350k.

| Option | Capex (GPU planning default) | Monthly opex (on-prem TCO) | Power/support | Utilization | Basis/date | Confidence |
|---|---:|---:|---|---:|---|---|
| Good — 1× H100 PoC | $25,000 | **$819** (3-yr) / **$542** (5-yr @ 60% in the 5-yr run) | 1.275 kW IT + PUE; support $0 | 30% billed-work (3-yr run) | `sizing/cost-1xH100-3yr-u30.md`, `cost-1xH100-5yr-u60.md`; 2026-08-19 | UNVERIFIED (planning default) |
| Better — 2× H100 (HA-ready node) | $50,000 | **$1,639** (3-yr @ 30%) / **$1,083** (5-yr @ 60%) | 2.55 kW IT | 30% / 60% | `cost-2xH100-3yr-u30.md`, `cost-2xH100-5yr-u60.md` | UNVERIFIED |
| Best — 1× H200 no-quant | $32,000 | **$1,014** (3-yr @ 30%) / **$658** (5-yr @ 60%) | 1.275 kW IT | 30% / 60% | `cost-1xH200-3yr-u30.md`, `cost-1xH200-5yr-u60.md` | UNVERIFIED |

Cloud comparison (1× H100, 30% uptime, same date): AWS p5.48xlarge **$6.88/GPU-hr**, OD **$1,507/mo** ([DoiT](https://www.doit.com/compute/compute/aws/us-east-1/p5.48xlarge)); Lambda $3.99 → $874/mo; RunPod Secure $3.29 → $721/mo. On-prem vs AWS OD crossover **u\*** = **16.3%**. Reserved cloud bills 24/7 so 1-yr reserved ($3,214/mo AWS) can exceed 30% OD.

On-prem $/1M output tokens (1× H100, tok/s=95, serve_util=0.7): **$4.69** (3-yr @ 30%). Analytic tok/s, not measured.

RTX PRO 6000: calculator has **no** on-prem GPU capex row; cloud e.g. Nebius $1.80/GPU-hr, OD $394/mo at 30% (`cost-1xRTXPRO-3yr-u30.md`). Street card ~$13.8k–$15k in `gpu-catalog.md` — UNVERIFIED as list, not passed through `size.py cost`.

Sensitivity: traffic, ISL, OSL, cache, FP8 vs BF16, growth to 2 replicas, energy, OpenShift quote.

## 12. Assumptions & validation plan — Assign each assumption/gap an effect, test, owner, gate, and due date.

| Assumption / gap | Value | Effect if wrong | Validation | Owner / due | Status |
|---|---|---|---|---|---|
| A: agentic mix + 128k | interview | If chat-only, 1× L40S might work; if FIM, add a small model | Confirm IDE vs agent traces | Client / before PO | Open |
| A: Little's-law seats | 15 × profile | 45 seats needs 2nd replica | `vllm:num_requests_running+waiting` p95, 1- and 5-min windows | Platform / week 1 of pilot | Open |
| A: ISL 32k / OSL 1k | profile | Bigger ISL → fewer KV slots | Histograms `vllm:request_prompt_tokens` / `generation_tokens` | App / pilot | Open |
| A: FP8 quality = BF16 | official FP8 | Fail → 1× H200 or 2× H100 BF16 | Side-by-side eval on their repos/tools | DevEx / before freeze | Open |
| UNVERIFIED: MBU 0.50 | default | tok/s band 37–67; GPU count unchanged on H100 FP8 | `vllm bench serve` ISL 32k OSL 1k c=3 and c=5 | Perf / before PO | Open |
| UNVERIFIED: linear-layer KV omitted | 48 layers | HBM higher than modeled | `gpu_cache_usage_perc` vs predicted 3×8.39 GB | Perf / pilot | Open |
| A: PoC no HA | 1 replica | Outage on GPU/node/rollout | Accept Recreate; schedule for replica-HA | Stakeholder | Open |
| UNVERIFIED: not RHAIS-3.0-table validated | RedHatAI copies only | Support/perf claims limited | GuideLLM + lm-eval on the target GPU | Red Hat SA | Open |
| UNVERIFIED: $25k/H100, $0 OpenShift | planning default | TCO wrong | Vendor + Red Hat quote | Procurement | Open |
| UNVERIFIED: tool-call parser name | Qwen3.5 family | Tools fail | vLLM 0.18 parser list / one golden tool trace | Platform | Open |

Plan: (1) stand up 1× GPU on RHOAI with ModelCar FP8; (2) quality eval FP8 vs BF16; (3) load test 32k/1k at c=3 and c=5; (4) only then PO the second GPU / H200; (5) production = second replica, still Recreate or +1 GPU if RollingUpdate.

## Appendix — Attach sources, calculations, raw results, exact commands, and model cards/configs.

Commands (workspace `scripts/size.py`, profiles under `client-15-dev-qwen38-27b-rhoai/models/`):

```bash
python3 scripts/size.py inference --profile models/qwen3.8-27b-fp8.json --gpu H100-80GB \
  --use-case agentic-coding --total-users 15 --ha-mode none --replicas-min 1 \
  --context 128000 --weight-precision fp8 \
  --compare-gpus H100-80GB,H200-141GB,L40S-48GB,B200-180GB,RTX-PRO-6000-96GB,H100-PCIe-80GB \
  --format json --explain
python3 scripts/size.py host --gpu H100-PCIe-80GB --gpus 2 --nodes 1 --largest-model-gb 56 --multi-node no
python3 scripts/size.py cost --gpu H100-80GB --gpus 1 --years 3 --utilization 0.3 --tok-s 95
```

Saved traces: `sizing/agent-qwen27b-*.md|json`, `chat-qwen27b-fp8.*`, `host-*.md`, `cost-*.md`. Inspect JSON: `models/qwen3.8-27b.json`, `qwen3.8-27b-fp8.json`, `qwen3.8-27b-int4.json`, `qwen3.8-27b-nvfp4.json`, `qwen3-coder-next.json`, `gemma-4-31b-it.json`.

Sources: `references/use-case-profiles.md`, `interview.md`, `model-catalog.md` (retrieved 2026-08-19), `gpu-catalog.md`, `node-and-network.md`, `redhat-ai-stack.md`, `cost-model.md`, Hub cards https://huggingface.co/Qwen/Qwen3.8-27B and https://huggingface.co/Qwen/Qwen3.8-27B-FP8.
