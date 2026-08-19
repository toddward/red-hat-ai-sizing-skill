# Red Hat AI stack reference (RHOAI / RHAII / llm-d) — as of 2026-08-19

Use this to phrase recommendations in Red Hat terms while staying correct for vanilla Kubernetes + vLLM. Anchor version: **RHOAI 3.4 (latest GA)**; 3.5 is Early Access only. Everything marked UNVERIFIED was not found in Red Hat docs — do not invent values.

## 1. Product landscape (Aug 2026)

| Product | State | Key facts |
|---|---|---|
| OpenShift AI (RHOAI) Self-Managed | **3.4 GA 2026-05-14**, full support to 2026-11-16; 3.3 GA 2026-03-05 (to 2026-10-05); 2.25 EUS (GA 2025-10-23, EUS to 2027-04-26); 3.5 EA1/EA2 unsupported, EA→GA needs fresh install | OCP 4.19.9+/4.20/4.21/4.22; llm-d needs OCP ≥4.20. Cadence: EA1→EA2→GA, GA every ~2 months, 7-mo full support, EUS every 3 GAs. Upgrades GA→GA single-step only. Components 3.4: KServe 0.17.0, llm-d 0.7.1 GA, Red Hat AI Inference 3.4.0 (vLLM v0.18.0 CUDA/ROCm/Power/Z/Spyre; Gaudi v0.17.1), Kubeflow Trainer v2 2.1.0 GA, KFTO v1 deprecated, KubeRay 1.4.2, Llama Stack Operator TP 0.9.0, MaaS GA 0.1.1, MLflow GA 3.10.1, TrustyAI 1.37.0, LMEval 0.4.8, DSP 2.16.0/Argo 3.7.3, Feature Store 0.62.0. Single-model serving = **KServe RawDeployment only** (Serverless deprecated 2.25, ModelMesh deprecated 2.19, both must be migrated before 3.0). Ray-based multi-node vLLM template deprecated (3.4 uses native vLLM multiprocessing). Accelerator Profiles → **Hardware Profiles**. 3.5 EA1 renames Llama Stack → **OGX**. |
| Red Hat AI Inference (ex-RHAIIS) | **3.4.1** (vLLM v0.18.0; Model Optimization Toolkit = LLM Compressor v0.10.0.2) | Container-only: `registry.redhat.io/rhaii/vllm-cuda-rhel9:3.4.1`, `vllm-rocm-rhel9`, `vllm-cpu-rhel9`, `vllm-spyre-rhel9` (x86/ppc64le/s390x), `model-opt-cuda-rhel9`; TP: `vllm-tpu` (v0.13.0), `vllm-neuron` (v0.13.0), `vllm-gaudi` (v0.17.1). Runs on OCP, RHEL+Podman, any CNCF K8s 1.33+ (llm-d on AKS/CoreWeave/OCP 4.19+). In RHAII 3.4.0 llm-d = TP; P/D disaggregation + wide-EP = Dev Preview; CPU inference GA. ROCm image sets `VLLM_ROCM_USE_AITER=1`. |
| RHEL AI | 3.4 bootc images (`rhelai3/bootc-cuda-rhel9:3.4.0`, `bootc-rocm`, `bootc-{aws,azure,gcp}-cuda`, `disk-image-cuda`; `bootc-gaudi` TP) | = RHAII 3.4 + Model Optimization Toolkit (not on ROCm). No upgrade path 1.5→3.x. Positioned as "generative AI inference platform for Linux"; ≥1 TB extra disk recommended. |
| llm-d (upstream) | CNCF Sandbox (2026-03); v0.9.0 2026-08-17, v0.8.1 06-26, v0.7.0 05-12, v0.5.0 02-04 | RHOAI 3.4 ships 0.7.1. v0.9.0: EPP v0.10.0, disagg sidecar v0.10.0, kv-cache v0.9.0, WVA v0.9.0, batch-gateway v0.5.0, latency-predictor 0.9.0, vLLM v0.26.0, GAIE v1.5.0, Istio 1.29.4, CUDA 12.9.1 images (driver ≥525.60.13 <580). Themes: prefix-cache + load-aware routing (predicted-latency GA v0.7), tiered KV offload, P/D disaggregation, wide-EP, flow control, SLO autoscaling, Batch API. Accelerators: NVIDIA, AMD ROCm, TPU v6e/v7, Intel XPU, CPU (≥64 cores/64 GB per replica). |
| Validated models programme | RedHatAI HF org **761 models**; LLM Compressor 0.13.0 (2026-08-11) | Levels: **Validated** (GuideLLM perf + lm-eval accuracy per OCP/RHOAI/RHAII combo, min-vRAM + validated GPU configs published) vs **Enabled** (modelcar ships, not fully benchmarked: embeddings, guard models). Formats: HF, OCI artifact (RHOAI), ModelCar (RHEL AI). AMD GPUs: FP8 + GGUF variants only. Dashboard "Performance Insights": scenarios Chatbot/RAG/Long RAG/Code Fixing, TTFT/ITL/E2E/TPS at P50–P99, Max RPS (token lengths UNVERIFIED). |

## 2. Hardware support matrix (RHAII 3.4 / RHOAI 3.4)

| Vendor | Supported accelerators | Required operators / stack | Limits & notes |
|---|---|---|---|
| NVIDIA (GA) | T4; A2/A10/A16/A30/A40/A100; L4/L20/L40/L40S; H100/H200/H20/GH200; GB200/GB300/B200/B300, RTX PRO 6000/4500 Blackwell Server Ed. | NFD Operator + `NodeFeatureDiscovery`; NVIDIA GPU Operator + `ClusterPolicy` (CUDA 13.0 toolkit, works with 12.9 drivers; GPU Operator ≥24.3; KMM pulled in); Hardware Profile; resource `nvidia.com/gpu` | Data-center GPUs only. INT8 W8A8: T4→Hopper, **not Blackwell** (use FP8/NVFP4). FP8 W8A8: Ada/Hopper/Blackwell (T4/Ampere weight-only FP8 via Marlin). NVFP4: Blackwell only. FP8 MLA models crash on cc<8.9. B300/GB300 NVSwitch need OFED for Fabric Manager. **MIG**: GPU Operator `ClusterPolicy.spec.mig.strategy` single (exposed as `nvidia.com/gpu`) or mixed (`nvidia.com/mig-1g.5gb` …); node label `nvidia.com/mig.config` (profiles e.g. A100-80GB `all-1g.10gb|2g.20gb|3g.40gb|7g.80gb`); RHOAI-specific MIG sizing UNVERIFIED. **Time-slicing**: `time-slicing-config` ConfigMap in `nvidia-gpu-operator`; shared memory, no isolation, OOM risk grows with replicas. |
| AMD (GA) | Instinct MI210, MI300X, MI325X, MI350X, MI355X | NFD + AMD GPU Operator (6.2) (+KMM drivers); ROCm 7.1 (MI350X/MI355X), 6.3.4 (others); Hardware Profile; resource `amd.com/gpu` | INT8 W8A8 all; INT4 + FP8 MI300X+ (MI210 no FP8/opt INT4); no NVFP4; LLM Compressor unsupported; validated models FP8/GGUF only. |
| Intel Gaudi 3 | Gaudi 3 (TP in RHAII 3.4; RHOAI "supports up to Gaudi 3") | Intel Gaudi Base Operator (version must match image); custom workbench image; Hardware Profile per device; vllm-gaudi 0.16.0, Gaudi SW 1.23.0 | `VLLM_SKIP_WARMUP="true"` to skip warm-up in non-prod; K8s resource name in RHOAI docs UNVERIFIED. |
| Other | Google TPU v4/v5e/v5p/v6e (TP); IBM Spyre Power/Z GA, x86 TP; AWS Inf2/Trn (Dev Preview); CPU x86 AVX2/AVX512/AMX GA (min 16 GB RAM, 32 GB rec.; "best … under 3B params") | IBM Spyre Operator; vllm-neuron plugin | — |
| RDMA/GPUDirect | NVIDIA only ("Pascal or later"), RoCE TP | NVIDIA Network Operator (MOFED), SR-IOV Network Operator (bare metal) or host-device NetworkAttachmentDefinition (IBM Cloud); `ClusterPolicy` driver.rdma + optional gdrcopy | "accelerators within the same cluster only"; ≥100 Gbps NICs recommended, up to 400 Gbps. |

## 3. Cluster sizing facts

**OpenShift base** (OCP 4.20): 3 control plane + ≥2 compute (0-compute compact cluster allowed; 1 compute unsupported). Minimums: control plane 4 CPU/16 GB/100 GB/300 IOPS (etcd p99 fsync ≤10 ms); compute 2 CPU/8 GB/100 GB. Control-plane sizing: 24 workers→4 cores/16 GB; 120→8/32 GB; 252→16/64 GB (24/128 GB with OVN-K); 501→16/96 GB. Infra nodes (3 recommended; monitoring+ingress+registry): 27 workers→4/24 GB; 120→8/48 GB; 252→16/128 GB; 501→32/128 GB. OLM memory 0.8–1.7 GB @500 ns.

**RHOAI platform** (RHOAI 3.4 install guide; re-check per release): minimum **2 workers × 8 CPU / 32 GiB** to install; SNO 32 CPU/128 GiB; distributed-workloads infra **+1.6 vCPU / 2 GiB**; default dynamic StorageClass; S3 required (model serving, pipelines); model registry needs MySQL/PostgreSQL + S3; ODH must not be installed. Namespaces `redhat-ods-operator`, `redhat-ods-applications`, `rhods-notebooks`; default workbench PVC 20Gi.

| Component (deployment in `redhat-ods-applications`) | CPU/RAM overhead | Note |
|---|---|---|
| Whole platform (dashboard, KServe, pipelines, registry, TrustyAI, Kueue …) | budget = 2×(8 CPU/32 GiB) (RHOAI 3.4 minimum) | Red Hat publishes **no per-component table** — UNVERIFIED |
| kserve-controller-manager | req 100m/200Mi, lim 100m/300Mi | upstream ODH default (indicative) |
| odh-model-controller | req 10m/64Mi, lim 500m/2Gi | upstream ODH default (indicative) |
| Kueue/KubeRay/Training Operator controllers | 1.6 vCPU / 2 GiB total | RHOAI doc |
| llm-d prerequisites | cert-manager, Red Hat Connectivity Link, Leader Worker Set Operator, Gateway API `Gateway openshift-ai-inference` in `openshift-ingress`, LoadBalancer (MetalLB on bare metal); no OSSM v2 | OCP ≥4.20 |

**GPU worker pod shapes (documented examples, no canonical table):** InferenceService granite/vLLM 1 GPU: cpu 1→6, mem 8Gi→24Gi; LLMInferenceService Qwen3-8B-FP8 1 GPU: cpu 2→4, mem 16Gi→32Gi; OLS example Qwen3-8B on 1×L4 (g6.4xlarge): cpu 3→4, mem 8→14 GiB. vLLM rule: ≥2+N physical cores per server (N GPUs), i.e. ≥2×(2+N) vCPU with SMT; DP: A+DP+N(+1). Rolling update needs **~200% of pod requests** transiently; Recreate ≤100% (default for llm-d). KServe `progress-deadline` default 10 min — raise for large models.

**Pod requests vs node sizing (reconcile, do not double-count):** the 8–32 GiB / 2–6 CPU figures above are *per-pod Kubernetes requests/limits* for one vLLM container, not node specs. Size the *node* from `node-and-network.md` (host RAM ≥ 2× total GPU memory, ≥ 6 physical cores/GPU, NVMe ≥ 2× largest model artifact); e.g. an 8×H100 node carries ~2 TB host RAM even though 8 single-GPU pods request only 8×32 GiB = 256 GiB — the remainder covers weight staging/pinned buffers, page cache, KV/CPU offload and OS. Set pod limits high enough for weight loading (Red Hat examples: 16Gi req/32Gi lim for one 8B-FP8 pod); multi-GPU pod RAM scaling is UNVERIFIED — use node RAM as the envelope and pod limits as the sub-budget.

**What the cluster BOM counts:** control-plane (3), infra (0–3) and the RHOAI platform workers (2 × 8 CPU/32 GiB) **are part of the cluster BOM** — list them as separate line items from GPU worker nodes, never fold them into the GPU count. The cost-model note "control-plane and infra nodes are included — do not count" refers only to **OpenShift subscriptions** (they need no extra subscription), not to hardware, power or rack space.

**Model storage:** S3 (required platform-wide; `storage.key/path`), URI, **OCI ModelCar `oci://`** (fastest cold start, shared image layers; registry can convert S3→ModelCar job), **PVC `pvc://`** (RWX + `Filesystem` volumeMode required for multi-node; size > model files), `hf://` (llm-d). Cold-start expectations: <3B (<6 GiB) up to 10 min download + 30 s load; 3–10B (6–20 GiB) up to 30 min + 1 min; >10B (>20 GiB) hours + minutes. Mitigate with ModelCar or PVC cache shared across replicas. Read-throughput (GB/s) requirements UNVERIFIED. Training: RWX provisioner (e.g. ODF); checkpoints PVC or S3 (background upload).

**Networking (multi-node):** Gateway API data path for llm-d; RoCE + GPUDirect RDMA (TP) for P/D disaggregation (NIXL KV transfer), wide-EP (NVSHMEM/DeepEP, `PeerMappingOverride=1`), multi-node TP, training: ≥100 Gbps NICs, SR-IOV (`SriovNetworkNodePolicy isRdma: true`) or NAD (`"isRdma": true, "mtu": 9000`), pod requests e.g. `rdma/roce: "1"`, `NCCL_IB_GDR_LEVEL` 0–5; tune PFC, ECN (RoCEv2), dedicated VLAN, MTU 9000; FP8/INT8 cuts bandwidth need.

## 4. Serving runtime knobs

| Field / flag | Value / meaning |
|---|---|
| `ServingRuntime` (serving.kserve.io/v1alpha1) | `containers[0].command: [python,-m,vllm.entrypoints.openai.api_server]`, `args: [--port=8080, --model=/mnt/models, --served-model-name={{.Name}}]`, `env HF_HOME=/tmp/hf_home`, annotation `opendatahub.io/recommended-accelerators: '["nvidia.com/gpu"]'`, `supportedModelFormats: [{name: vLLM, autoSelect: true}]`, `multiModel: false` |
| `InferenceService` (v1beta1) | `spec.predictor.model.{modelFormat.name: vLLM, runtime: vllm-runtime, storage.key/path | storageUri, resources.requests/limits incl. nvidia.com/gpu}`, `minReplicas/maxReplicas`, `tolerations`; extra vLLM flags via dashboard "Additional serving runtime arguments" |
| `--gpu-memory-utilization` | default **0.9** (vLLM v0.18 / RHAII); 0.85 for headroom; "use the largest value that is stable" |
| `--max-model-len` | auto from config (`-1`/`auto` = max that fits); Red Hat examples 6144 (Llama-3/OLS), 6448, 15344, 10000, 16384 |
| `--tensor-parallel-size` / `--pipeline-parallel-size` / `--data-parallel-size` / `--enable-expert-parallel` | 1 / 1 / 1 / False; TP intra-node (NVLink), PP ≥2 across nodes, EP for MoE |
| `--kv-cache-dtype` | vLLM v0.18 choices exactly: `auto` (= model dtype), `bfloat16`, `float16`, `fp8` (= `fp8_e4m3`), `fp8_e4m3`, `fp8_e5m2` (CUDA/ROCm), `fp8_ds_mla` (DeepSeek MLA), `fp8_inc` (Gaudi). **There is no int8 KV-cache dtype in vLLM** — any "int8 KV" option is a calculator abstraction, not a runtime flag. |
| `--enable-prefix-caching` | on by default in V1 (llm-d prefix-cache scorer relies on it) |
| `--max-num-seqs`, `--max-num-batched-tokens` | engine defaults; chunked prefill on; >8192 batched tokens for throughput, ~2048 for ITL; RH "4 key args" = tp, gpu-mem-util, max-model-len, max-num-batched-tokens |
| Speculative decoding | `--speculative-config` / Eagle3 draft (RedHatAI `*-speculator.eagle3`, Speculators lib TP in RHEL AI 3.4) |
| Other | `--distributed-executor-backend=mp`, `--disable-uvicorn-access-log`, `--enable-auto-tool-choice --tool-call-parser=<p> --reasoning-parser --chat-template`, `--cpu-offload-gb` (0) |
| Multi-node vLLM (TP) | `InferenceService` + `vllm-multinode-runtime`: `workerSpec.tensorParallelSize` (GPUs/node ≥1), `workerSpec.pipelineParallelSize` (total nodes ≥2); 1 head pod; RWX PVC or OCI |
| llm-d `LLMInferenceService` (v1alpha1) | `spec.replicas`, `model.uri` (`hf://|s3://|pvc://|oci://`), `model.name`, `router {route:{}, gateway:{}, scheduler:{}}`, `template.containers[name=main].args/resources`; upstream: `baseRefs` (LLMInferenceServiceConfig), `parallelism.{tensor,data,dataLocal,expert}`, `prefill`, `worker`, `scaling`. EPP default weights queue-scorer 2 / prefix-cache-scorer 3 |
| Autoscaling | No Knative scale-to-zero in Raw mode. KEDA (CMA) on InferenceService (TP): annotation `serving.kserve.io/autoscalerClass: keda`, `spec.predictor.autoscaling.metrics[].external {backend: prometheus, serverAddress: https://thanos-querier.openshift-monitoring.svc:9092, query: vllm:num_requests_waiting, target {type: Value, value: 2}}`; windows 1–2 min TTFT/ITL, 4–5 min e2e; `scaleDown.stabilizationWindowSeconds: 300`. llm-d WVA (`VariantAutoscaling`, min 1/max 2 default): kvCacheThreshold 0.80, queueLengthThreshold 5, kvSpareTrigger 0.10, queueSpareTrigger 3; HPA stabilization 240 s, 10 pods/150 s; one stack per namespace; upstream llm-d v0.5 adds scale-to-zero |
| Caching | OCI ModelCar (pre-fetched image), PVC shared across replicas, prefix caching, llm-d tiered KV offload (CPU/disk) |
| Hardware Profile | CR with resource identifier/default/min/max, node selectors, tolerations, optional Kueue LocalQueue + priority |

Minimal InferenceService skeleton:
```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata: {name: granite, annotations: {openshift.io/display-name: granite}, labels: {opendatahub.io/dashboard: 'true'}}
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    model:
      modelFormat: {name: vLLM}
      runtime: vllm-runtime
      storage: {key: aws-connection-my-storage, path: models/granite-7b-instruct/}   # or storageUri: oci://... | pvc://...
      resources: {requests: {cpu: '1', memory: 8Gi}, limits: {cpu: '6', memory: 24Gi, nvidia.com/gpu: '1'}}
    tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
```
**When to use llm-d:** >1 replica with shared prefixes (prefix-cache-aware routing gave **3× output tok/s and 2× lower TTFT vs round-robin in one published setup only — Llama 3.1 70B on 4×MI300X TP4, Tesla/Red Hat, llm-d.ai blog; not a general factor, do not apply it to sizing without a load test**), long-context/multi-turn KV reuse, large MoE (P/D, wide-EP over RDMA), priority/flow control or MaaS governance, SLO autoscaling. Use plain InferenceService for single-replica or classic predictive models; llm-d needs OCP ≥4.20 + Gateway API + RHCL + LWS.

## 5. Published Red Hat sizing/benchmark numbers (sourced only)

| Workload | GPU | Precision | Result | Concurrency/TTFT |
|---|---|---|---|---|
| MLPerf v6.0 GPT-OSS-120B (vLLM+llm-d on RHOAI) | 8×B200 | MXFP4 native | Offline 93,070.70 tok/s; Server 71,588.13 tok/s | P99 TTFT <3 s (tuned 3.4→2.1 s), P99 TPOT <80 ms |
| same | 8×H200 | — | Offline 28,680; Server 24,103.19 tok/s | same SLO |
| same | 8×MI350X (ROCm 7.0) | — | Offline 64,293.30; Server 58,373.27 tok/s | — |
| MLPerf Llama-2-70B | 8×MI350X | — | Offline 91,933.10; Server 89,019.65 tok/s | — |
| MLPerf Qwen3-VL-235B-A22B | 8×B200 / 8×H200 | — | 79.04 / 18.02 samples/s offline; 67.86 / 11.05 server | — |
| MLPerf Whisper-Large-v3 | 8×H200 / 2×L40S | — | 36,395.70 / 3,646.91 tok/s offline | — |
| gpt-oss-120B + Eagle3 spec-dec (RHD 2026-04) | 1×H200-PCIe-141GB, TP1/TP2 | MXFP4 | ShareGPT peak 2,024→2,574 output tok/s (+27%); geomean 970.9→1171.7 tok/s | c=1–200; TTFT P95 7.31→6.52 s; ITL P95 13.7→12.0 ms; −19.4% $/M tok (SWE-bench) |
| Qwen3-Coder-30B-A3B (RHD 2025-10) | 1×L40S vs 4×L40 | AWQ W4A16 vs BF16 | ~8,056 vs ~6,032 tok/s max | max-model-len 16,000; HumanEval 0.933 vs 0.930 |
| Llama 3.1 70B (Tesla/RH, llm-d) | 4×MI300X TP4 | BF16, gpu-mem 0.90, max-len 65536 | 3× output tok/s, 2× TTFT vs round-robin | — |
| llm-d v0.5 wide-EP | 16 prefill + 16 decode B200 | — | ~50k out tok/s (~3.1k/decode GPU) | 1k/1k |
| llm-d v0.5 Qwen3-32B | 16×H100 (8 pods TP2) | — | 4.5–11k out tok/s | P50 TTFT 136–157 ms; 6k/1.2k/1k |
| llm-d v0.5 Llama-3.1-70B KV offload | 4×H100 + IBM Storage Scale | — | ~185k tok/s sustained, 13.9× @250 users | 16K repeated prompts |
| SDG (RHOAI 3.4) gpt-oss-120b | 4×H100 | — | 266 docs: 15.1 h/13.0 h (N=50 summaries), 0.35–0.44 h single-summary flows | gains flatten beyond concurrency 50 |
| Legacy 2024-01 (pre-vLLM) Llama-2 7B/13B/70B | 1×A10G / 4×A10G / 8×A100-40 | FP16 | 161 / 203 / 155 tok/s | c=10; historical only |

**Red Hat rule-of-thumb (RHOAI 3.4 docs):** weights ≈ 2N bytes at 16-bit (8B≈16 GB, 70B≈140 GB); 1–8B → 24 GB GPU for few users; <20B → ≥48 GB; 20–34B → ≥80 GB single GPU; 70B → multi-GPU TP (NVLink); 405B → quantize + PP across GPUs/2 servers; RAG/summarization → bigger GPU (48/80 GB) or TP for KV headroom. Validated min-vRAM anchors: 8B BF16 19 GB, 8B FP8 11 GB, 8B W4A16 6 GB, 24B BF16 56 GB / FP8 30 GB, 70B BF16 163 GB / FP8 84 GB / W4A16 46 GB, gpt-oss-20b 16 GB, gpt-oss-120b 76 GB, Llama-4 Scout 250 GB / FP8 132 GB, Maverick FP8 480 GB, DeepSeek-R1 W4A16 428 GB, Kimi-K2 W4A16 629 GB, Qwen3.5-397B FP8 466 GB, Nemotron-3-Super-120B NVFP4 93 GB, embeddings 1 GB (L4).

**AI-assisted dev / agentic references:** OpenShift Lightspeed — BYO model on RHOAI single-model serving (vLLM ≥0.8.4), x86_64 only; example Qwen3-8B on 1×L4, `--max-model-len=6144 --enable-auto-tool-choice --tool-call-parser=granite`, provider `rhoai_vllm`; for MCP cluster-interaction the same article states "Generally, larger models with more parameters are better at this" and that smaller models "may struggle to correctly select the appropriate tool" (no size threshold published; Qwen3-8B used as the example). Developer Lightspeed for RHDH 1.9 — BYO via Llama Stack (OpenAI, RHOAI, RHEL AI, Ollama, vLLM, Gemini); no GPU sizing published. Ansible Lightspeed — IBM watsonx Code Assistant (cloud or Cloud Pak for Data); service needs 5 GB RAM/1 CPU/40 GB. Llama Stack/OGX on RHOAI (TP): `LlamaStackDistribution` requests 250m/500Mi, limits 4 CPU/12Gi; inference `remote::vllm` (`VLLM_URL`), embeddings sentence-transformers, vector Milvus/pgvector/Qdrant/FAISS; RAG example llama-3.2-3b + Milvus + Docling; MaaS GA for quotas. Validated pattern "AI Generation with LLM and RAG" (RHOAI + vLLM/NIM + EDB/Elastic); 7B on g5.2xlarge, g5.12xlarge for TP (wording UNVERIFIED). Catalog H200 vLLM recipes (8K prefill/1K gen; GPT-OSS 120B, Llama-3 70B, DeepSeek R1) values UNVERIFIED.

## 6. Fine-tuning on RHOAI 3.4

- Stack: **Kubeflow Trainer v2** (`TrainJob` + `ClusterTrainingRuntime` training-hub/torch-distributed, CUDA/ROCm/CPU; needs JobSet Operator) GA; KFTO v1 `PyTorchJob` deprecated; KubeRay 1.4.2 (Ray 2.53.0 images); Red Hat build of Kueue (`kueue` Unmanaged) for quotas (example ClusterQueue 9 CPU/36 GiB/5 GPUs); CodeFlare Operator removed. **Training Hub**: SFT (instructlab.training, FSDP), OSFT (mini-trainer), LoRA/QLoRA (Unsloth; GPT-OSS QLoRA only); architectures Llama 3, Qwen 2.5/3, Granite 3/4, Phi 3/4, Mistral, GPT-OSS. SDG Hub for synthetic data; MLflow tracking.
- Memory heuristics (docs): OSFT ≈ 3·r·SFT (r = unfreeze rank ratio; equal at r=1/3); LoRA → ~¼ SFT as `lora_r`→0 (FP16), QLoRA Float4 but FP16 model briefly on GPU; OSFT ~2× time per phase. Memory estimator in training_hub (SFT/OSFT).
- Storage/network: RWX PVC provisioner (ODF) for datasets/models/checkpoints; checkpoints PVC or S3; RDMA PyTorchJob + RoCE ≥100 Gbps for multi-node.
- Published examples: OSFT Qwen2.5-1.5B — 2 nodes × 2 L40/L40S (4 GPUs), 4 CPU/32 GiB per node; SFT Qwen2.5-1.5B (batch 128, 64k tokens/GPU, nproc 2) — 2 nodes × 2 GPUs (Ampere+), 4 CPU/64 GiB per node, validated 1.5B/7B/14B on 4×A100-80; KFTO SFT/LoRA example — 8 workers × (1 GPU, 4 CPU, 64 GiB); SDG gpt-oss-120b on 4×H100 (see §5).

## 7. Calculator-ready defaults

| Input | Default | Basis |
|---|---|---|
| gpu_memory_utilization | 0.90 (0.85 with co-location/headroom) | vLLM v0.18 / RHAII / llm-d guide |
| KV dtype | `auto` (model dtype); `fp8`/`fp8_e4m3`/`fp8_e5m2` on Ada/Hopper/Blackwell/MI300+, `fp8_inc` on Gaudi; no int8 KV dtype exists | vLLM v0.18; RH quant matrix |
| vLLM pod CPU | ≥2×(2+N_gpu) vCPU; RH examples 2–6 CPU limit per 1-GPU pod | vLLM docs; RHOAI examples |
| vLLM pod RAM | 16–32 GiB limit per 1-GPU pod (examples); multi-GPU scaling UNVERIFIED | RHOAI examples |
| Platform overhead | RHOAI 3.4: 2 workers × 8 CPU/32 GiB + 1.6 vCPU/2 GiB (distributed workloads); OCP 4.20: 3 control plane ≥4 CPU/16 GB (scale per §3); optional 3 infra 4 CPU/24 GB | RHOAI 3.4 install guide; OCP 4.20 docs |
| Rollout headroom | +100% GPUs (rolling) or 0 (Recreate) | RHOAI deploying models |
| Model storage | OCI ModelCar for cold start; S3 mandatory; RWX PVC for multi-node/training | RHOAI docs |
| Multi-node | TP intra-node, PP ≥2 nodes; RoCE ≥100 Gbps for P/D, wide-EP, training | RHOAI docs |
| Autoscale signal | `vllm:num_requests_waiting` (KEDA) or WVA kv 0.80 / queue 5 | RHOAI docs |
| Min vRAM anchors | §5 list (validated models doc) | Red Hat AI 3 validated models |
| Cold start | <6 GiB: ≤10 min + 30 s; 6–20 GiB: ≤30 min + 1 min; >20 GiB: hours + minutes | RHOAI docs |

## 8. Glossary (neutral ↔ RHOAI)

| Neutral K8s / vLLM | RHOAI / OpenShift |
|---|---|
| Deployment + `vllm serve` | `InferenceService` (KServe Raw/"Standard") + vLLM `ServingRuntime` ("Model deployment") |
| llm-d stack | `LLMInferenceService` + `LLMInferenceServiceConfig` ("Distributed Inference with llm-d") |
| vLLM image | `registry.redhat.io/rhaii/vllm-cuda-rhel9` / `quay.io/modh/vllm` (Red Hat AI Inference) |
| Node pool | `MachineSet` (HCP `NodePool`); GPU taint `nvidia.com/gpu` |
| GPU node selector/toleration set | Hardware Profile |
| Device plugin | NVIDIA GPU Operator `ClusterPolicy` + NFD / AMD GPU Operator / Gaudi Base Operator / Spyre Operator |
| Ingress / Gateway API | Route / Gateway `openshift-ai-inference` (`openshift-ingress`) |
| HPA / KEDA | Custom Metrics Autoscaler `ScaledObject`; WVA `VariantAutoscaling` |
| Multus / SR-IOV / RDMA | SR-IOV Network Operator, NVIDIA Network Operator, NetworkAttachmentDefinition |
| Kueue | Red Hat build of Kueue (`ClusterQueue`/`LocalQueue`) |
| Training Operator / TrainJob / Ray | Training Operator (deprecated) / Kubeflow Trainer v2 `TrainJob` / KubeRay via CodeFlare SDK |
| Jupyter pod / PVC | Workbench in Data Science Project (20Gi default) |
| S3 bucket | Connection (ODF/MinIO/AWS) |
| OCI image with weights | ModelCar (`oci://`) |
| Kubeflow Pipelines | AI pipelines (DSP 2.16 / Argo 3.7.3) |
| Llama Stack | Llama Stack Operator (3.4) → OGX (3.5) |
| Prometheus | OpenShift (User Workload) Monitoring; `thanos-querier.openshift-monitoring.svc:9092`; `vllm:*`, `kserve_vllm:*` |
| Model hub / registry | AI Hub model catalog / Kubeflow Model Registry |
| API gateway + quotas | MaaS (Kuadrant / Red Hat Connectivity Link) |
| Namespace | Project |

## Sources (retrieved 2026-08-19)
- https://access.redhat.com/support/policy/updates/rhoai-sm/lifecycle
- https://access.redhat.com/articles/rhoai-supported-configs-3.x
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploying_models/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_accelerators/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/customize_models_for_gen_ai_and_agentic_ai_applications/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_openshift_ai/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_llama_stack/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_the_model_catalog/index
- https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index
- https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/validated_models/index
- https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index
- https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/vllm_server_arguments/index
- https://docs.redhat.com/en/documentation/red_hat_enterprise_linux_ai/3.4/html-single/release_notes/index
- https://docs.redhat.com/en/documentation/openshift_container_platform/4.20/html-single/installing_on_bare_metal/index
- https://docs.redhat.com/en/documentation/openshift_container_platform/4.20/html-single/scalability_and_performance/index
- https://docs.redhat.com/en/documentation/red_hat_openshift_lightspeed/1.0/html-single/about/index
- https://docs.redhat.com/en/documentation/red_hat_developer_hub/1.9/html-single/interacting_with_red_hat_developer_lightspeed_for_red_hat_developer_hub/index
- https://docs.redhat.com/en/documentation/red_hat_ansible_lightspeed_with_ibm_watsonx_code_assistant/2.x_latest/html-single/red_hat_ansible_lightspeed_with_ibm_watsonx_code_assistant_user_guide/index
- https://docs.nvidia.com/datacenter/cloud-native/openshift/latest/mig-ocp.html
- https://docs.vllm.ai/en/v0.18.0/configuration/engine_args.html ; https://docs.vllm.ai/en/v0.18.0/configuration/optimization.html
- https://github.com/llm-d/llm-d (README, releases v0.9.0, docs/getting-started/accelerators.md)
- https://llm-d.ai/blog/llm-d-v0.5-sustaining-performance-at-scale ; https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm
- https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-configuration
- https://github.com/vllm-project/llm-compressor ; https://huggingface.co/api/organizations/RedHatAI/overview
- https://www.redhat.com/en/blog/red-hat-ai-tops-mlperf-inference-v60-vllm-qwen3-vl-whisper-and-gpt-oss-120b ; https://www.redhat.com/en/blog/red-hat-and-nvidia-setting-standards-high-performance-ai-inference
- https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss
- https://developers.redhat.com/articles/2025/10/06/optimize-and-deploy-llms-production-openshift-ai
- https://developers.redhat.com/articles/2025/11/05/use-openshift-lightspeed-locally-served-llms
- https://www.redhat.com/en/blog/evaluating-llm-inference-performance-red-hat-openshift-ai (2024, legacy)
- https://validatedpatterns.io/patterns/rag-llm-gitops/
- Upstream ODH manifests: https://raw.githubusercontent.com/opendatahub-io/kserve/master/config/manager/manager.yaml ; https://raw.githubusercontent.com/opendatahub-io/odh-model-controller/main/config/manager/manager.yaml
