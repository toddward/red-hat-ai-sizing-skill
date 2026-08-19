# Brief 04 — Red Hat AI stack: OpenShift AI, vLLM, llm-d, Red Hat AI Inference — sizing and platform facts

Report date: 2026-08-19. All retrievals on 2026-08-19 unless stated. Primary sources are Red Hat product docs (docs.redhat.com, access.redhat.com), upstream GitHub/llm-d/vLLM/KServe docs, and first-party Red Hat benchmark posts. Version anchor: **RHOAI 3.4 is the latest GA** (3.5 is Early Access only) — all "current" statements refer to 3.4 unless noted.

---

## 1. Current product landscape (Aug 2026)

### 1.1 Red Hat OpenShift AI (RHOAI) Self-Managed — version and lifecycle

| Version | Release type | GA date | Full support | EUS | OCP compatibility |
|---|---|---|---|---|---|
| 3.5 | Early Access (EA1, EA2) — "not supported by Red Hat in any way", no upgrade path EA→GA (fresh install) | docs last updated 2026-07-17 | n/a | n/a | — |
| **3.4** | GA (stable-3.x, stable-3.4) | **2026-05-14** | 2026-05-14 → 2026-11-16 | N/A | 4.21, 4.20, 4.19 (supported-configs: 4.19.9+, 4.20, 4.21, 4.22) |
| 3.3 | GA/stable | 2026-03-05 | 2026-03-05 → 2026-10-05 | N/A | 4.21, 4.20, 4.19 |
| 2.25 | stable + **EUS** | 2025-10-23 | 2025-10-23 → 2026-05-25 | 2026-05-26 → 2027-04-26 | 4.16–4.21 |

[src: https://access.redhat.com/support/policy/updates/rhoai-sm/lifecycle, retrieved 2026-08-19] [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]

Release cadence rules (quoted): "Early Access releases … last for one month"; "GA releases … include Full Support for seven months. Red Hat issues a GA release every two Early Access releases. 3.4.EA1 => 3.4.EA2 => 3.4GA"; "EUS releases … Full Support for seven months followed by Extended Update Support for eleven months. Red Hat issues an EUS release every three GA releases." Upgrades supported only GA→GA single-step (3.4.0→3.4.1→3.5.0). 2.x→3.x migration: "OpenShift AI 3.3 (latest) is the first 3.x release to support migration from OpenShift AI 2.25.4 (and later)". [src: https://access.redhat.com/support/policy/updates/rhoai-sm/lifecycle, retrieved 2026-08-19]

Supported platforms: OCP on x86_64, ppc64le, s390x, aarch64; bare metal, SNO, HCP on bare metal, IBM Cloud, OpenStack, AWS, GCP, Azure, vSphere, Nutanix, Oracle Cloud, IBM Power, IBM Z; also OSD, ROSA (classic + HCP), ARO, OKE. Not MicroShift. [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

#### RHOAI 3.4 component versions (x86_64)

| Component | 3.4 status | Version |
|---|---|---|
| Dashboard | GA | 2.0.0 |
| Data science pipelines / Argo Workflows | GA | 2.16.0 / v3.7.3 |
| **Distributed Inference with llm-d** (requires OCP ≥4.20) | **GA** | **0.7.1** |
| Feature Store | GA | 0.62.0 |
| **KServe** | GA | **0.17.0** |
| **Red Hat AI Inference** (vLLM runtime) | GA | **3.4.0** |
| Kubeflow v1 Training Operator | Deprecated | 1.9.0 |
| **Kubeflow Trainer v2** | GA | 2.1.0 |
| KubeRay | GA | 1.4.2 |
| Llama Stack Operator | TP | 0.9.0 |
| LMEval | GA | 0.4.8 |
| MaaS (Models-as-a-Service) | GA | 0.1.1 |
| MLflow | GA | 3.10.1 |
| AI Hub | GA | 0.3.9 |
| TrustyAI | GA | 1.37.0 |
| Workbenches | GA | 1.10.0 |
| IBM Spyre Operator (s390x only) | GA | 1.2.1 |

[src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

vLLM versions shipped in RHOAI: 3.4 → vLLM CUDA v0.18.0, ROCm v0.18.0, Power/Z v0.18.0, Spyre (ppc64le/x86/s390x) v0.18.0, **Gaudi v0.17.1**, OVMS v2026.1.0. (3.3 shipped v0.13.0.) [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19] Cross-check: Red Hat AI product compatibility table lists RHOAI 3.4 = vLLM v0.18.0 + LLM Compressor v0.10.0.1. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

Platform-level statement on accelerators: "Red Hat OpenShift AI does not directly support any specific accelerators. To use accelerator functionality in OpenShift AI, the relevant accelerator Operators are required." [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

Deprecated/removed items relevant to sizing (all from the 3.5 release notes, which cumulatively list 3.x support removals):
- **ModelMesh (multi-model serving) deprecated since 2.19**; **KServe Serverless deprecated since 2.25**; "If you are upgrading to Red Hat OpenShift AI 3.0, all workloads that use the retired Serverless or ModelMesh modes must be migrated before upgrading." → in 3.x the single-model platform is **KServe RawDeployment ("Standard") only**.
- **Ray-based multi-node vLLM template**: TP in 3.3; "Starting with Red Hat OpenShift AI 3.4, Ray will be removed from the vLLM multi-node ServingRuntime and multi-node inference will rely on native vLLM multiprocessing support."
- Kubeflow Training Operator v1 deprecated since 2.25 (replaced by Kubeflow Trainer v2); CodeFlare Operator and AppWrapper removed in 3.0; TGIS and caikit-nlp removed in 3.0; Accelerator Profiles and Container Size selector deprecated in 3.0 (replaced by **Hardware Profiles**); OVMS CUDA plugin deprecated.
- In 3.5 EA1 **Llama Stack is renamed "OGX"** ("OGX (which replaces Llama Stack)"). OGX Responses API GA on 3.5 EA2. 
[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]

3.4 GA and 3.5 EA features relevant to sizing/serving: MaaS GA (subscriptions, token quotas, Kuadrant/Red Hat Connectivity Link), migration guide InferenceService→LLMInferenceService (https://access.redhat.com/articles/7141739, subscriber-only), llm-d Prometheus metrics documented, OCI ModelCar conversion job from the dashboard, MLServer runtime GA; TP: workload variant autoscaler for llm-d, priority flow control for llm-d, Gateway discovery, vLLM-on-MaaS, **"Recommended vLLM runtime configurations in model catalog"** (validated YAML recipes by Red Hat PSAP, initially NVIDIA H200, workload profile 8K prefill / 1K generation, models GPT-OSS 120B, Llama 3-70B, DeepSeek R1), metrics-based autoscaling (KEDA); 3.5 EA2: batch inference via OpenAI `/v1/batches` on llm-d, model catalog shows cold-start load time and minimum vRAM per GPU config, validated tool-calling vLLM args, Docling GPU images. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]

### 1.2 Red Hat AI Inference (formerly Red Hat AI Inference Server, RHAIIS)

- Renamed in 3.4.0: "Red Hat AI Inference Server (RHAIIS) is evolving in capabilities, and is now called Red Hat AI Inference." Current: **3.4.1** (packages upstream **vLLM v0.18.0**; Model Optimization Toolkit = **LLM Compressor v0.10.0.2**). [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- GA images (registry.redhat.io/rhaii/): `vllm-cuda-rhel9:3.4.1`, `vllm-rocm-rhel9:3.4.1`, `vllm-spyre-rhel9:3.4.1` (s390x, ppc64le, x86_64), `model-opt-cuda-rhel9:3.4.1`, `vllm-cpu-rhel9:3.4.1`. TP images: `vllm-tpu-rhel9:3.4.0` (bundles vLLM v0.13.0), `vllm-neuron-rhel9:3.4.0` (v0.13.0), `vllm-gaudi-rhel9:3.4.0` (v0.17.1). [same src]
- Where it runs: "Red Hat AI Inference can be deployed in OpenShift Container Platform clusters, on standalone Red Hat Enterprise Linux (RHEL) hosts with Podman, or integrated with Red Hat OpenShift AI"; "Red Hat AI Inference is available only as a container image." Distributed inference (llm-d) "on OpenShift Container Platform 4.19 or later, or on any CNCF-certified managed Kubernetes 1.33 or later, including Azure Kubernetes Service (AKS) and CoreWeave Kubernetes Service." [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- In RHAII 3.4.0 "Distributed Inference with llm-d" is **Technology Preview**; P/D disaggregation and wide expert parallelism are **Developer Preview**. CPU inference is GA ("Intel Xeon and AMD EPYC"). [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- Version history (product → vLLM → LLM Compressor): 3.4.0 → v0.18.0 → v0.10.0.1; 3.3 → v0.13.0 → v0.9.0.1; 3.2.5 → v0.11.2 → v0.8.1; 3.2.0 → v0.9.2 → none. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]
- Notable 3.4.1 defaults: ROCm container sets `VLLM_ROCM_USE_AITER=1`; CPU container sets `LD_PRELOAD=/usr/lib64/libomp.so`. Known issue: FP8 MLA models crash on compute capability <8.9 (A100 etc.); llm-d EndpointPicker bypassed when multiple HTTPRoutes share a wildcard Gateway listener (Istio 1.26; fixed upstream in 1.29). [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]

### 1.3 RHEL AI — status

- RHEL AI 3.4 = bootc images packaging Red Hat AI Inference 3.4 (vLLM v0.18.0) + Model Optimization Toolkit v0.10.0.1. GA images: `rhelai3/bootc-cuda-rhel9:3.4.0`, `bootc-aws-cuda`, `bootc-azure-cuda`, `bootc-gcp-cuda`, `bootc-rocm-rhel9:3.4.0`, `bootc-azure-rocm`, `disk-image-cuda-rhel9:3.4.0`; TP: `bootc-gaudi-rhel9:3.4.0`. "There is no direct upgrade path from Red Hat Enterprise Linux AI 1.5 to Red Hat Enterprise Linux AI 3.0." ROCm image "does not include Red Hat AI Model Optimization Toolkit, which is not supported for AMD ROCm." Systemd quadlet renamed `rhaiis`→`rhaii`. [src: https://docs.redhat.com/en/documentation/red_hat_enterprise_linux_ai/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- Positioning in 3.x: "a generative AI inference platform for Linux environments" (the InstructLab-centric 1.x positioning is gone from the 3.4 notes; InstructLab training is now via Training Hub on RHOAI — see §6). [same src]
- RHEL AI cloud sizing table (aggregate GPU memory per instance family; "recommended minimum additional disk storage for all platforms is 1 TB"): AWS — GB200 384 GB (P6e), B200 192 GB (P6), RTX PRO 6000 Blackwell SE 96 GB (G7e), H100 80 GB (P5), L40S 48 GB (G6e), A100 40 GB (P4d), L4 24 GB (G6); IBM Cloud gx3 — H200 141 GB, H100 80 GB, A100 80 GB, L40S 48 GB, L4 24 GB. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

### 1.4 llm-d

- Definition: "llm-d is a high-performance distributed inference serving stack optimized for production deployments on Kubernetes." CNCF Sandbox since 2026-03 ("founded by Red Hat, Google Cloud, IBM Research, CoreWeave, and NVIDIA"). [src: https://raw.githubusercontent.com/llm-d/llm-d/main/README.md, retrieved 2026-08-19]
- Releases (GitHub API): v0.9.0 2026-08-17; v0.8.1 2026-06-26; v0.8.0 2026-06-24; v0.7.0 2026-05-12; v0.6.0 2026-04-03; v0.5.1 2026-03-05; v0.5.0 2026-02-04; v0.4.0 2025-11-26. [src: https://api.github.com/repos/llm-d/llm-d/releases, retrieved 2026-08-19] RHOAI 3.4 ships **llm-d 0.7.1** (GA). [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]
- Four "well-lit path" themes (README): Intelligent Routing (prefix-cache + load-aware balancing, predicted-latency scheduling GA in v0.7), Advanced KV-Cache Management (tiered offloading to CPU/disk, precise global indexing), Serving Large Models (prefill/decode disaggregation, wide expert-parallelism), Operational Excellence (flow control, SLO-aware autoscaling), Batch Processing (OpenAI Batch API). [src: https://raw.githubusercontent.com/llm-d/llm-d/main/README.md, retrieved 2026-08-19]
- v0.9.0 component set: `llm-d-router-endpoint-picker v0.10.0`, `llm-d-router-disagg-sidecar v0.10.0`, `llm-d-kv-cache v0.9.0`, `llm-d-inference-sim v0.10.2`, `llm-d-cuda/-rocm/-xpu/-cpu/-aws(EFA) v0.9.0`, `llm-d-workload-variant-autoscaler v0.9.0`, `llm-d-batch-gateway v0.5.0`, `llm-d-latency-predictor 0.9.0`, `mooncake-master-store v0.8.0`, vLLM **v0.26.0**, `gateway-api-inference-extension v1.5.0`, Istio 1.29.4, CUDA 12.9.1 images (13.0.2 planned; driver ≥525.60.13 <580 for CUDA 12.9.1). [src: https://api.github.com/repos/llm-d/llm-d/releases/tags/v0.9.0, retrieved 2026-08-19] [src: https://raw.githubusercontent.com/llm-d/llm-d/main/docs/getting-started/accelerators.md, retrieved 2026-08-19]
- Accelerators (upstream): NVIDIA (default; any GPU via device plugin/DRA), AMD ROCm, Google TPU (v6e, v7 on GKE), Intel XPU (Max 1550, BMG), Rebellions NPU, CPU ("4th Gen Intel Xeon … or later … Each replica requires a minimum of 64 CPU cores and 64GB RAM"). [src: https://raw.githubusercontent.com/llm-d/llm-d/main/docs/getting-started/accelerators.md, retrieved 2026-08-19]
- Red Hat's description of what llm-d does in RHAII 3.4: "A prefix cache aware scheduler routes requests to the replica most likely to have relevant KV cache entries… evaluates GPU utilization, queue depth, cache residency, and load distribution"; "Prefill-decode disaggregation (Developer Preview)"; "Wide expert parallelism (Developer Preview)". [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- Endpoint Picker (EPP) in RHOAI: Flow Control layer (priority queue via `InferenceObjective`, saturation detection) + Scheduling layer (plugins). Default scheduler profile "balances requests across replicas by combining queue depth, for example with a `weight` value of `2`, and a prefix cache hit scoring, for example with a `weight` value of `3`"; default plugins `queue-scorer`, `prefix-cache-scorer`. Libraries: NCCL, **NIXL** (KV transfer), NVSHMEM/DeepEP (wide EP). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19]

### 1.5 Red Hat AI validated models, RedHatAI HF org, LLM Compressor

- RedHatAI Hugging Face org: **761 models**, 2 datasets (API count). [src: https://huggingface.co/api/organizations/RedHatAI/overview, retrieved 2026-08-19]
- Two support levels: **Validated** (GuideLLM perf + lm-eval accuracy "across specific OpenShift Container Platform, Red Hat OpenShift AI, and Red Hat AI Inference version combinations") and **Enabled** (ships as modelcar, "architecturally supported but have not completed the full validation pipeline" — embeddings, guard models, etc.). Formats: HF download, OCI artifact images (for RHOAI), ModelCar images (for RHEL AI/Podman). "AMD GPUs support only FP8 and GGUF quantization variant models." [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/validated_models/index, retrieved 2026-08-19]
- LLM Compressor (upstream, vllm-project/llm-compressor): latest release 0.13.0 (2026-08-11); supports W8A8 (int8/fp8), W4AFP8, NVFP4/MXFP4/MXFP8, W4A16, W8A16; compressed-tensors format; REAP MoE expert pruning. [src: https://raw.githubusercontent.com/vllm-project/llm-compressor/main/README.md, retrieved 2026-08-19] [src: https://api.github.com/repos/vllm-project/llm-compressor/releases, retrieved 2026-08-19] Productized as "Red Hat AI Model Optimization Toolkit" (`rhaii/model-opt-cuda-rhel9`), v0.10.0.x in 3.4; not supported on ROCm. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/release_notes/index, retrieved 2026-08-19]
- RHOAI workbench "Jupyter | PyTorch LLM Compressor | CUDA | Python 3.12" (2025.2: CUDA 12.9, PyTorch 2.7, LLM-Compressor 0.9). [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

#### Validated model matrix — minimum vRAM and validated GPU configs (subset, all rows from the Red Hat AI 3 validated models doc)

"Min. vRAM (GB)" is Red Hat's column; "Supported GPUs" lists validated count×type combinations. Use as calculator anchors for weights+KV at Red Hat's benchmark settings (settings not published on this page).

| Model (HF id) | Status | Min vLLM | Min RHOAI | Min vRAM (GB) | Validated GPU configs |
|---|---|---|---|---|---|
| RedHatAI/granite-3.1-8b-instruct | Validated | v0.8.4 | 2.21 | 19 | 1×A100-40/80, 1×H100, 1×H200, 1×L4, 2×…, 4×…, 8×A100 |
| RedHatAI/granite-3.1-8b-instruct-fp8-dynamic | Validated | v0.8.4 | 2.21 | 11 | 1×H200 |
| RedHatAI/granite-3.1-8b-instruct-quantized.w4a16 | Validated | v0.8.4 | 2.21 | 6 | 1×H200 |
| RedHatAI/granite-4.0-h-tiny-FP8-dynamic | Validated | v0.13.0 | 3.3.0 | 9 | 1×B200, 1×H100, 1×H200, 1×L4 |
| RedHatAI/granite-4.0-h-small-FP8-dynamic | Validated | v0.13.0 | 3.3.0 | 38 | 1×A100-80, 1×B200, 1×H100, 1×H200 |
| RedHatAI/Llama-3.1-8B-Instruct | Validated | v0.8.4 | 2.21 | 19 | 1×A100-40/80, 1×H100, 1×H200, 1×L4 … 8×A100 |
| RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic | Validated | v0.8.4 | 2.21 | 11 | 1×H200 |
| RedHatAI/Llama-3.3-70B-Instruct | Validated | v0.8.4 | 2.21 | 163 | 2×H200, 4×A100-80, 4×H100, 8×A100-40, 8×H100 |
| RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic | Validated | v0.8.4 | 2.21 | 84 | 1×H200, 2×H100, 4×A100-40/80, 4×H100, 8×A100, 8×H100 |
| RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16 | Validated | v0.8.4 | 2.21 | 46 | 1×H100, 2×H100, 4×A100-40, 4×H100, 8×… |
| RedHatAI/Llama-3.3-70B-Instruct-quantized.w8a8 | Validated | v0.8.4 | 2.21 | 84 | 2×H100, 4×A100-40/80, 4×H100, 8×… |
| RedHatAI/Llama-4-Scout-17B-16E-Instruct | Validated | v0.8.4 | 2.21 | 250 | 4×A100-80, 4×H100, 4×H200, 8×H100 |
| RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic | Validated | v0.8.4 | 2.21 | 132 | 2×H100, 2×H200, 4×H100, 8×H100, 8×L4 |
| RedHatAI/Llama-4-Maverick-17B-128E-Instruct | Validated | v0.8.4 | 2.21 | 924 | 8×H200 |
| RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8 | Validated | v0.8.4 | 2.21 | 480 | 4×H200, 8×H100 |
| RedHatAI/Mistral-Small-3.1-24B-Instruct-2503 | Validated | v0.8.4 | 2.21 | 56 | 1×A100-80, 1×H100, 1×H200, 2×…, 4×L4 … |
| RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic | Validated | v0.8.4 | 2.21 | 30 | 1×A100-80, 1×H100, 1×H200, 2×L4 … |
| RedHatAI/Mistral-Large-3-675B-Instruct-2512 | Validated | v0.11.2 | 3.2 | 784 | 8×B200, 8×H200 |
| RedHatAI/Mistral-Large-3-675B-Instruct-2512-NVFP4 | Validated | v0.11.2 | 3.2 | 464 | 4×B200, 4×H200, 8×A100-80, 8×H100 … |
| RedHatAI/Mixtral-8x7B-Instruct-v0.1 | Validated | v0.8.4 | 2.21 | 108 | 1×H200, 2×A100-80, 2×H100, 4×…, 8×L4 |
| RedHatAI/gpt-oss-20b | Validated | v0.10.1.1 | 2.25 | 16 | 1×A100-40, 1×B200, 1×H100, 1×H200, 1×L4 … |
| RedHatAI/gpt-oss-120b | Validated | v0.10.1.1 | 2.25 | 76 | 1×B200, 1×H100, 1×H200, 2×…, 4×A100-40, 4×L4, 8×L4 … |
| RedHatAI/Qwen2.5-7B-Instruct | Validated | v0.8.4 | 2.21 | 18 | 1×A100, 1×H100, 1×H200, 1×L4 … |
| RedHatAI/Qwen3-8B-FP8-dynamic | Validated | v0.10.0 | 2.24 | 11 | 1×A100-40, 1×H100, 1×H200, 1×L4 … 8×L4 |
| RedHatAI/Qwen3-Next-80B-A3B-Instruct-FP8 | Validated | v0.13.0 | 3.3.0 | 95 | 1×B200, 2×A100-80, 2×B200, 2×H200, 4×… |
| RedHatAI/Qwen3-Coder-480B-A35B-Instruct-FP8 | Validated | v0.10.1.1 | 2.25 | 555 | 4×B200, 4×H200 |
| RedHatAI/Qwen3.5-122B-A10B-FP8-dynamic | Validated | v0.17.1 | 3.4.0-ea.2 | 148 | 2×A100-80, 2×H100, 4×…, 8×… |
| RedHatAI/Qwen3.5-397B-A17B-FP8-dynamic | Validated | v0.17.1 | 3.4.0-ea.2 | 466 | 4×H200, 8×A100-80, 8×H100 |
| RedHatAI/DeepSeek-R1-0528-quantized.w4a16 | Validated | v0.10.0 | 2.24 | 428 | 4×B200, 4×H200, 8×B200, 8×H100, 8×H200 |
| RedHatAI/Kimi-K2-Instruct-quantized.w4a16 | Validated | v0.10.0 | 2.24 | 629 | 4×B200, 8×B200, 8×H200 |
| RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-FP8 | Validated | v0.17.1 | 3.4.0-ea.2 | 148 | 1×H200, 2×H100, 2×H200, 4×… |
| RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | Validated | v0.17.1 | 3.4.0-ea.2 | 93 | 1×H200, 2×H100, 2×H200 |
| RedHatAI/MiniMax-M2.5 | Validated | v0.14.1 | 3.4.0-ea.1 | 265 | 2×B200, 4×A100-80, 4×B200, 4×H100, 4×H200 |
| RedHatAI/phi-4 | Validated | v0.8.4 | 2.21 | 34 | 1×A100, 1×H100, 1×H200, 2×L4 … |
| RedHatAI/Devstral-Small-2-24B-Instruct-2512 | Validated | v0.14.1 | 3.4.0-ea.1 | 30 | 1×A100-80, 1×B200, 1×H100, 1×H200, 4×L4 … |
| RedHatAI/Ministral-3-3B-Instruct-2512 | Validated | v0.14.1 | 3.4.0-ea.1 | 6 | 1×L4 … |
| RedHatAI/SmolLM3-3B-FP8-dynamic | Validated | v0.10.1.1 | 2.25 | 5 | 1×A100-40, 1×L4 … |
| RedHatAI/Qwen3-Embedding-8B | Enabled | v0.11.2 | 3.2 | 17 | 1×L4 |
| RedHatAI/granite-embedding-english-r2 / all-MiniLM-L6-v2 / nomic-embed-text-v1.5 | Enabled | v0.11.2 | 3.2 | 1 | 1×L4 |
| RedHatAI/Llama-Guard-4-12B / ibm-granite/granite-guardian-3.2-5b | Enabled | v0.11.2 | 3.2 | 28 / 14 | 1×H200 |
| google/gemma-3-27b-it (enabled) | Enabled | v0.11.2 | 3.2 | 64 | 1×H200 |

[src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/validated_models/index, retrieved 2026-08-19] (Full table has 81 rows; GPU lists abbreviated with "…" where long.)

Model catalog performance data: the RHOAI dashboard "Performance Insights" tab exposes per-hardware benchmark data filterable by Scenario (**Chatbot, RAG, Long RAG, Code Fixing**), latency metric (E2E, TTFT, TPS, ITL; percentile e.g. P90) and Max RPS; defaults Scenario=Chatbot, TTFT P90, Max RPS=1. Token lengths of those scenarios are **UNVERIFIED** (not in the doc; not in current HF model cards). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_the_model_catalog/index, retrieved 2026-08-19]

---

## 2. Hardware support matrix

### 2.1 Red Hat AI Inference 3.4 supported accelerators (applies to the vLLM runtime in RHOAI 3.4)

| Image | Accelerators | Requirements | Status | LLM Compressor |
|---|---|---|---|---|
| `rhaii/vllm-cuda-rhel9:3.4.0` (vLLM v0.18.0) | NVIDIA data-center: Turing T4; Ampere A2, A10, A16, A30, A40, A100; Ada L4, L20, L40, L40S; Hopper H100, H200, H20, GH200; Blackwell GB200, GB300, B200, B300, RTX PRO 6000 Blackwell Server Edition, RTX PRO 4500 Blackwell Server Edition | CUDA Toolkit 13.0 (compatible with 12.9 drivers; forward compat), NVIDIA Container Toolkit 1.14, NVIDIA GPU Operator 24.3, Python 3.12 | GA | supported |
| `rhaii/vllm-rocm-rhel9:3.4.0` | AMD Instinct MI210, MI300X, MI325X, MI350X, MI355X | ROCm 7.1 (MI350X/MI355X), ROCm 6.3.4 (MI210/MI300X/MI325X), AMD GPU Operator 6.2, PyTorch 2.10 | GA (x86) | not supported |
| `rhaii/vllm-gaudi-rhel9:3.4.0` (vLLM v0.17.1) | Intel Gaudi 3 | Gaudi Software Suite 1.23.0, vllm-gaudi plugin 0.16.0 | **TP** | not supported |
| `rhaii/vllm-tpu-rhel9:3.4.0` | Google TPU v4, v5e, v5p, v6e (Trillium) | Python 3.12 | **TP** | not supported |
| `rhaii/vllm-spyre-rhel9:3.4.0` | IBM Spyre for Power (ppc64le) GA; IBM Spyre for Z (s390x) GA; IBM AIU (x86) TP | vllm-spyre 1.6.1/1.2.0/1.0.2, Spyre Enablement Stack 1.1.1 | GA/GA/TP | not supported |
| `rhaii/vllm-neuron-rhel9:3.4.0` | AWS Inferentia2 (Inf2), Trainium (Trn1, Trn1n, Trn2) | AWS Neuron SDK 2.x, vllm-neuron plugin | **Dev Preview** | not supported |
| `rhaii/vllm-cpu-rhel9:3.4.0` | Intel Xeon / AMD EPYC: AVX2 min (Haswell+/Excavator+), AVX512 (Skylake-X+/Zen 4+), AMX (Sapphire Rapids+) | Python 3.12, **min 16 GB RAM (32 GB recommended)**; "CPU inference is best suited for smaller models, typically under 3 billion parameters" | GA (x86) | not supported |

Notes: "Red Hat AI Inference supports data center grade AI accelerators only." "NVIDIA T4 and A100 accelerators do not support FP8 (W8A8) quantization." B300/GB300 NVSwitch systems need OFED/MOFED for Fabric Manager. [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

Quantization-format × accelerator support (same source):

| Format | NVIDIA | AMD |
|---|---|---|
| INT8 W8A8 | T4 (cc 7.5), A10/A30/A40/A100 (8.0), L4/L40/L40S (8.9), H100/H200/GH200 (9.0). **Blackwell does NOT support INT8 in vLLM** ("use FP8 or NVFP4") | MI210, MI300X/MI325X, MI350X/MI355X |
| INT4 W4A16 | Ampere, Ada, Hopper, Blackwell (10.0); not optimized on T4 | MI300X+ (MI210 lacks optimized kernels) |
| FP8 W8A8 | Ada, Hopper, Blackwell; T4/Ampere only weight-only FP8 (W8A16 via Marlin) | MI300X, MI325X, MI350X, MI355X (not MI210) |
| NVFP4 | Blackwell only | none |

[src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

### 2.2 RHOAI accelerator enablement — required operators

| Accelerator | Required operators / components (RHOAI 3.4 docs) | Resource name | Notes |
|---|---|---|---|
| NVIDIA GPU | **Node Feature Discovery (NFD) Operator** + `NodeFeatureDiscovery` instance; **NVIDIA GPU Operator** + `ClusterPolicy`; Kernel Module Management (KMM) appears as installed dependency; Hardware Profile in RHOAI | `nvidia.com/gpu` (or `nvidia.com/mig-*`) | ServingRuntime "vLLM NVIDIA GPU ServingRuntime for KServe" |
| AMD GPU | NFD + **AMD GPU Operator** (+ KMM for drivers); Hardware Profile | `amd.com/gpu` | ROCm workbench/serving images; "vLLM AMD GPU ServingRuntime for KServe" |
| Intel Gaudi | **Intel Gaudi Base Operator** (version must match workbench image); custom workbench image required; Hardware Profile per device; AWS DL1 supported | (habana.ai/gaudi) UNVERIFIED resource name in RHOAI docs | "Red Hat supports Intel Gaudi devices up to Intel Gaudi 3"; vLLM Gaudi runtime is TP in RHAII 3.4; `VLLM_SKIP_WARMUP="true"` to skip warm-up |
| IBM Spyre | **IBM Spyre Operator**; Hardware Profile | — | x86_64 TP (3.4); s390x GA (3.0); Power GA (3.3) |
| RDMA / GPUDirect | NVIDIA Network Operator (MOFED), SR-IOV Network Operator (bare metal) or NetworkAttachmentDefinitions (IBM Cloud) | `rdma/roce` etc. | "Red Hat supports remote direct memory access (RDMA) for NVIDIA GPUs only" (since 2.19) |

[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_accelerators/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index, retrieved 2026-08-19]

Documented limits: "In OpenShift AI, Red Hat supports the use of accelerators within the same cluster only." Operator dependency list for RHOAI 3.x (need OKE exception): JobSet, openshift-custom-metrics-autoscaler (KEDA), cert-manager, Leader Worker Set, Red Hat Connectivity Link, Kueue (RHBOK), SR-IOV, GPU Operator, OpenTelemetry, Tempo, Cluster Observability, IBM Spyre. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19]

### 2.3 GPU sharing: time-slicing and MIG

- Time-slicing (RHOAI doc): configured via `time-slicing-config` ConfigMap in the GPU Operator namespace (`nvidia-gpu-operator`); "All workloads share GPU memory"; "does not provide strict resource isolation like MIG"; "Increasing replicas might increase the risk of Out of Memory (OOM) errors". [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_accelerators/index, retrieved 2026-08-19]
- MIG (NVIDIA GPU Operator on OpenShift): strategies `single` (MIG instances exposed as `nvidia.com/gpu`) or `mixed` (exposed as `nvidia.com/mig-1g.5gb`, `mig-2g.10gb`, …); set via `ClusterPolicy.spec.mig.strategy`; profile chosen by node label `nvidia.com/mig.config` (default `all-disabled`); example profiles A100-40GB `all-1g.5gb|2g.10gb|3g.20gb|7g.40gb`, A100-80GB `all-1g.10gb|2g.20gb|3g.40gb|7g.80gb`, `all-balanced`; page documents A100/A30 and H100 examples. [src: https://docs.nvidia.com/datacenter/cloud-native/openshift/latest/mig-ocp.html, retrieved 2026-08-19] RHOAI-specific MIG sizing guidance: **not published** (UNVERIFIED beyond "Time-slicing differs from Multi-Instance GPU (MIG) partitioning. While MIG provides memory and fault isolation…").

---

## 3. Cluster sizing facts

### 3.1 OpenShift base

| Item | Value | Source |
|---|---|---|
| Minimum hosts (bare metal UPI) | 1 temporary bootstrap + 3 control plane + ≥2 compute (3-node compact cluster with 0 compute allowed; 1 compute not supported) | OCP 4.20 bare-metal install |
| Minimum per-machine | Bootstrap 4 CPU/16 GB/100 GB/300 IOPS; **Control plane 4 CPU/16 GB/100 GB/300 IOPS**; Compute 2 CPU/8 GB/100 GB/300 IOPS; "1 CPU = 1 physical core when SMT off"; etcd needs "10 ms p99 fsync" | same |
| Control-plane sizing by cluster size (tested on AWS r5.4xlarge): | 24 compute nodes → 4 cores/16 GB; 120 → 8 cores/32 GB; 252 → 16 cores/64 GB (24 cores/128 GB with OVN-Kubernetes); 501 → 16 cores/96 GB | OCP 4.20 scalability guide |
| Infra-node sizing (Monitoring+Ingress+Registry moved off): | 27 workers → 4 cores/24 GB; 120 → 8/48 GB; 252 → 16/128 GB; 501 → 32/128 GB; "three infrastructure nodes are recommended per cluster" | same |
| OLM memory on control plane | 500 namespaces: 0.823 GB idle / 1.7 GB with 5 user operators; 1000 ns: 1.2/2.5 GB; 4000 ns: 3.8/7.6 GB | same |

[src: https://docs.redhat.com/en/documentation/openshift_container_platform/4.20/html-single/installing_on_bare_metal/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/openshift_container_platform/4.20/html-single/scalability_and_performance/index, retrieved 2026-08-19]

### 3.2 RHOAI platform minimums and component overhead

- "A minimum of 2 worker nodes with at least 8 CPUs and 32 GiB RAM each is required to install the Operator." "For single-node OpenShift clusters, the node must have at least 32 CPUs and 128 GiB RAM." "Additional resources are required depending on your workloads." Open Data Hub must not be installed. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19]
- Distributed workloads infra (Kueue/Ray/Training Operator controllers): "In addition to the base OpenShift AI resources, you need 1.6 vCPU and 2 GiB memory to deploy the distributed workloads infrastructure." [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_openshift_ai/index, retrieved 2026-08-19]
- Per-component CPU/RAM for dashboard, KServe, pipelines, model registry, TrustyAI, Kueue etc.: **Red Hat does not publish a table** — only deployment names for customization (`rhods-dashboard`, `kserve-controller-manager`, `odh-model-controller`, `kuberay-operator`, `kueue-controller-manager`, `notebook-controller-deployment`, `odh-notebook-controller-manager`, `model-registry-operator-controller-manager`, `data-science-pipelines-operator-controller-manager`, `kubeflow-training-operator`) in namespace `redhat-ods-applications`. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_openshift_ai/index, retrieved 2026-08-19] Upstream (Open Data Hub) defaults as indicative only: kserve-controller-manager requests 100m CPU/200Mi, limits 100m/300Mi [src: https://raw.githubusercontent.com/opendatahub-io/kserve/master/config/manager/manager.yaml, retrieved 2026-08-19]; odh-model-controller requests 10m/64Mi, limits 500m/2Gi [src: https://raw.githubusercontent.com/opendatahub-io/odh-model-controller/main/config/manager/manager.yaml, retrieved 2026-08-19]. Treat the 2×(8 CPU/32 GiB) minimum as the platform budget; per-component breakdown **UNVERIFIED**.
- Namespaces: `redhat-ods-operator`, `redhat-ods-applications`, `rhods-notebooks`. Default workbench PVC size 20Gi (`notebookController.pvcSize: "20Gi"`). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19] [src: https://raw.githubusercontent.com/opendatahub-io/odh-dashboard/main/manifests/rhoai/odhdashboardconfig/odhdashboardconfig.yaml, retrieved 2026-08-19]
- Component prerequisites (3.4 install guide): KServe → cert-manager; **llm-d → cert-manager + Red Hat Connectivity Link Operator + Leader Worker Set Operator** (+ OCP ≥4.20, Gateway API `GatewayClass`/`Gateway` named `openshift-ai-inference` in `openshift-ingress`, LoadBalancer service or MetalLB on bare metal, OSSM v2 must not be installed); Kueue workloads → Red Hat build of Kueue Operator + cert-manager; Llama Stack → Llama Stack Operator, OSSM 3.x, cert-manager, GPU nodes, NFD, NVIDIA GPU Operator, S3; Model registry → MySQL 5.x+/8.x recommended (or PostgreSQL) + S3; MaaS → Red Hat Connectivity Link (Kuadrant; "included in Red Hat AI SKUs for MaaS use cases only"). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19] [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

### 3.3 Worker-node shapes for GPU inference (documented examples)

Red Hat does not publish a canonical GPU-node shape table; documented examples give the CPU/RAM per vLLM pod:

| Context | GPU | CPU req/limit | Memory req/limit | Source |
|---|---|---|---|---|
| InferenceService example (granite, vLLM) | 1× `nvidia.com/gpu` | 1 / 6 | 8Gi / 24Gi | RHOAI 3.4 "Configuring your model-serving platform" |
| LLMInferenceService example (Qwen3-8B-FP8) | 1× `nvidia.com/gpu` | 2 / 4 | 16Gi / 32Gi | RHOAI 3.4 llm-d guide |
| OpenShift Lightspeed BYO-model example (Qwen3-8B on AWS g6.4xlarge, 1× L4) | 1× L4 | 3 / 4 | 8Gi / 14Gi | Red Hat Developer article |
| RHOAI training examples | see §6 | 4 CPU/node | 32–64 GiB/node | RHOAI 3.4 distributed workloads |

[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19] [src: https://developers.redhat.com/articles/2025/11/05/use-openshift-lightspeed-locally-served-llms, retrieved 2026-08-19]

vLLM's own CPU rule (upstream, v0.18 docs): per server "at minimum: 1 API server process, 1 engine core process, N GPU worker processes" → "The minimum is 2 + N physical cores … If your system has hyperthreading enabled … you need 2 x (2 + N) minimum vCPUs"; with data parallel: `A + DP + N + (1 if DP > 1)` physical cores. [src: https://docs.vllm.ai/en/v0.18.0/configuration/optimization.html, retrieved 2026-08-19] Red Hat CPU-inference images: min 16 GB RAM, 32 GB recommended (single model server) [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]; llm-d CPU path: 64 cores / 64 GB per replica [src: https://raw.githubusercontent.com/llm-d/llm-d/main/docs/getting-started/accelerators.md, retrieved 2026-08-19].

Rolling-update headroom: "Plan for approximately 200% of the pod requests as headroom during the transition because parallel instances exist briefly"; Recreate "Consumption does not exceed 100%"; for llm-d "the system defaults to the Recreate strategy". Cluster-wide default strategy is settable in Settings → Cluster settings. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploying_models/index, retrieved 2026-08-19]

### 3.4 Storage

- Cluster must have "a default storage class that supports dynamic provisioning." S3-compatible object storage is **required** for "Single-model serving platform, for storing and deploying models" and "AI pipelines"; usable by workbenches and Kueue workloads. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/installing_and_uninstalling_openshift_ai_self-managed/index, retrieved 2026-08-19]
- Model storage options: S3 bucket, URI, **OCI container image (ModelCar)** ("Reduce startup times by avoiding downloading the same model multiple times… Improve model performance by allowing pre-fetched images"), **PVC** (`pvc://<claim>/<path>`); for multi-node vLLM "PVC set up and configured for ReadWriteMany (RWX) access mode", storage class with `Filesystem volumeMode`, "storage size must be larger than the size of the model files on disk"; for Trainer/KFTO fine-tuning "a dynamic storage provisioner that supports ReadWriteMany (RWX) … such as Red Hat OpenShift Data Foundation". Model registry can convert S3/URI → ModelCar OCI image via a background Job (3.4). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploying_models/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19]
- LLMInferenceService `model.uri` schemes: `s3://`, `pvc://`, `oci://`, `hf://`. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]
- Documented cold-start expectations (model size → footprint → cold start): "Small (<3B): <6 GiB; up to 10 minutes to download and 30 seconds to load"; "Medium (3B–10B): 6–20 GiB; up to 30 minutes to download and 1 minute to load"; "Large (>10B): >20 GiB; up to several hours to download and minutes to load". Mitigations: embed model in image (ModelCar), cache on PVC shared across replicas. KServe default `progress-deadline` 10 minutes may need raising for large models. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19] Read-throughput requirements (GB/s) for model loading: **not published by Red Hat — UNVERIFIED**.
- Checkpointing (Trainer v2): PVC or S3 ("With S3, checkpoints are uploaded in the background without pausing training"). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]
- RHEL AI: "recommended minimum additional disk storage for all platforms is 1 TB". [src: https://docs.redhat.com/en/documentation/red_hat_ai/3/html-single/supported_product_and_hardware_configurations/index, retrieved 2026-08-19]

### 3.5 Networking for multi-node inference/training

- Gateway API is the llm-d data path (Gateway `openshift-ai-inference`, HTTPRoute, EPP ext-proc); "By default, the Inference Gateway uses type: `LoadBalancer`" → MetalLB on bare metal. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]
- RoCE/GPUDirect RDMA (TP in 3.4): "High-performance distributed LLM deployments require low-latency, high-bandwidth GPU-to-GPU communication across pods"; "up to 400 Gbps"; used for P/D disaggregation (KV transfer via NIXL), Wide EP (NVSHMEM/DeepEP), multi-node TP, distributed training. Prerequisites: NVIDIA GPUs "Pascal architecture or later" with GPUDirect RDMA, "high-speed network interfaces that support RoCE: 100 Gbps or higher recommended"; NFD, GPU Operator `ClusterPolicy` with `driver.rdma.enabled`, `useHostMofed: false` (NVIDIA Network Operator manages MOFED), optional `gdrcopy`, DeepEP needs `PeerMappingOverride=1`; secondary networks via **SR-IOV Network Operator** (`SriovNetworkNodePolicy` with `isRdma: true`, `SriovNetwork`) on bare metal or host-device `NetworkAttachmentDefinition` (`"isRdma": true, "mtu": 9000`) on IBM Cloud (one pod per interface per node; example uses 8 secondary NICs); pod requests e.g. `rdma/roce: "1"`; `NCCL_IB_GDR_LEVEL` 0–5. Tuning: PFC, ECN (RoCE v2), dedicated VLAN, MTU 9000; "FP8 or INT8 quantization reduces memory usage and bandwidth requirements". [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19]
- Multi-node KFTO PyTorchJob with RDMA documented (§5.4–5.5 of the same guide). [same src]

---

## 4. Serving runtimes and sizing-relevant knobs

### 4.1 Serving platforms in RHOAI 3.4

| Path | API | Deployment mode | Status | Notes |
|---|---|---|---|---|
| Model serving platform (single-model, KServe) | `ServingRuntime` + `InferenceService` (serving.kserve.io/v1beta1) | **RawDeployment ("Standard") only** | GA | Runtimes: vLLM NVIDIA GPU / AMD GPU / Intel Gaudi / CPU (Power,Z) / Spyre ×3, OVMS, Caikit-TGIS, Caikit Standalone, MLServer (GA 3.4); tested-and-verified: NVIDIA Triton. All "Raw" mode, REST default; SNO supported |
| Distributed Inference with llm-d | `LLMInferenceService` (serving.kserve.io/v1alpha1 in docs; v1alpha2 appears in the vLLM-args example) + `LLMInferenceServiceConfig` | LeaderWorkerSet / Deployments behind Gateway API | GA (0.7.1) on OCP ≥4.20 | Replaces custom ServingRuntime with `LLMInferenceServiceConfig` presets |
| Multi-node vLLM (TP+PP across nodes) | `InferenceService` with `workerSpec` + `vllm-multinode-runtime` | Raw | **TP** | "Only one head pod"; RWX PVC or OCI model |
| NVIDIA NIM platform | InferenceService with NIM runtime | Raw | GA | — |
| MaaS | Gateway + Kuadrant policies over llm-d/vLLM deployments | — | GA (3.4) | token quotas, rate limits |

[src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]

Runtime auto-selection: dashboard matches the Hardware Profile's accelerator to runtimes; admin option "Use distributed inference with llm-d by default when deploying generative models". [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploying_models/index, retrieved 2026-08-19]

### 4.2 Exact config fields — KServe ServingRuntime / InferenceService (vLLM)

Documented vLLM ServingRuntime skeleton: `spec.containers[0].command: [python, -m, vllm.entrypoints.openai.api_server]`, `args: [--port=8080, --model=/mnt/models, --served-model-name={{.Name}}]`, `env: HF_HOME=/tmp/hf_home`, image `quay.io/modh/vllm@sha256:…`, annotations `opendatahub.io/recommended-accelerators: '["nvidia.com/gpu"]'`, `prometheus.io/port: "8080"`, `supportedModelFormats: [{name: vLLM, autoSelect: true}]`, `multiModel: false`. InferenceService: `spec.predictor.model.modelFormat.name: vLLM`, `runtime: vllm-runtime`, `storage.key/path` (S3 connection) or `storageUri`, `resources.requests/limits` incl. `nvidia.com/gpu`, `minReplicas/maxReplicas`, `tolerations` (`nvidia.com/gpu NoSchedule Exists`). Additional vLLM flags go into the dashboard "Additional serving runtime arguments" (documented examples: `--distributed-executor-backend=mp`, `--max-model-len=6144` for Llama-3; `--tensor-parallel-size=4 --max-model-len=6448` for granite-20B-code; `--max-model-len=15344` for Mistral-7B). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index, retrieved 2026-08-19]

Multi-node InferenceService fields: `spec.predictor.model.storageUri: pvc://…|oci://…`, `workerSpec.tensorParallelSize` ("how many GPUs are used per node… at least 1"), `workerSpec.pipelineParallelSize` ("total number of nodes, including both the head and worker nodes… at least 2. Do not modify this value in production"). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19]

### 4.3 vLLM engine knobs (values for vLLM v0.18.0 = RHOAI 3.4 / RHAII 3.4)

| Flag | Default (v0.18.0) | Sizing relevance | Source |
|---|---|---|---|
| `--gpu-memory-utilization` | **0.9** ("per-instance limit") | KV budget = util×VRAM − weights − activations; Red Hat: "Use the largest value that is stable"; llm-d doc example 0.85 | vLLM v0.18 docs; RHAII 3.4 server-args |
| `--max-model-len` | auto from model config; `-1`/`auto` picks max that fits | bounds per-request KV; Red Hat examples 6144–16384 | same |
| `--tensor-parallel-size` / `-tp` | 1 | GPUs per replica (intra-node) | same |
| `--pipeline-parallel-size` | 1 | cross-node layer split | same |
| `--data-parallel-size` | 1 | replicas inside one engine (MoE sharding = TP×DP) | same |
| `--enable-expert-parallel` | False | MoE experts across TP group | same |
| `--max-num-seqs` | set in engine config ("default mainly for testing") | concurrent sequences cap | same |
| `--max-num-batched-tokens` | set in engine config; chunked prefill on by default in V1; "recommend setting max_num_batched_tokens > 8192 especially for smaller models on large GPUs"; smaller (e.g. 2048) → better ITL | Red Hat lists it as one of the 4 key args; RHAII example 2048 | vLLM v0.18 optimization; RHAII 3.4 |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | on (V1) | KV reuse; llm-d prefix-cache scorer depends on it | vLLM v0.18; llm-d guide |
| `--kv-cache-dtype` | `auto`; choices `auto, bfloat16, float16, fp8, fp8_ds_mla, fp8_e4m3, fp8_e5m2, fp8_inc` (fp8_inc = Gaudi) | halves KV bytes/token with fp8 | vLLM v0.18 |
| `--cpu-offload-gb` | 0 | "virtual" VRAM extension | vLLM v0.18 |
| `--block-size` | None (backend default) | KV paging granularity | vLLM v0.18 |
| `--async-scheduling` | on | throughput | vLLM v0.18 |
| `--distributed-executor-backend` | mp/ray/uni/external_launcher | Red Hat examples use `mp` | RHOAI config-serving |
| `--disable-uvicorn-access-log` | off | log I/O | RHOAI llm-d guide |
| `--enable-auto-tool-choice --tool-call-parser=<x>`, `--reasoning-parser`, `--chat-template` | — | agentic use; catalog "Validated Arguments" (3.5 EA2) | RHOAI docs |
| `--speculative-config` / Eagle3 (Speculators) | off | TTFT/ITL gain | RHEL AI 3.4 RN; RHD spec-decoding article |

[src: https://docs.vllm.ai/en/v0.18.0/configuration/engine_args.html, retrieved 2026-08-19] [src: https://docs.vllm.ai/en/v0.18.0/configuration/optimization.html, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]

Red Hat's "4 key arguments": `--tensor-parallel-size`, `--gpu-memory-utilization` ("defaults to 0.9"), `--max-model-len`, `--max-num-batched-tokens`. Podman example uses `--shm-size=4GB`. [src: https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.4/html-single/vllm_server_arguments/index, retrieved 2026-08-19]

### 4.4 LLMInferenceService (llm-d) fields

RHOAI example (exact): `apiVersion: serving.kserve.io/v1alpha1`, `kind: LLMInferenceService`, `spec.replicas`, `spec.model.uri: hf://RedHatAI/Qwen3-8B-FP8-dynamic`, `spec.model.name`, `spec.router: {route: {}, gateway: {}, scheduler: {}}` ("leave blank to automatically create one"), `spec.template.containers[name=main].args` (vLLM flags) and `.resources` (`nvidia.com/gpu`). Scheduler config inline (`router.scheduler` with EndpointPickerConfig) or via ConfigMap reference (mutually exclusive). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]
Upstream KServe 0.17 additional fields: `baseRefs` (compose `LLMInferenceServiceConfig`), `parallelism.tensor|data|dataLocal ("GPUs per node")|expert`, `prefill` (separate prefill workload), `worker` (multi-node worker spec), `template` ("Leader pod spec"), `router.route.http.refs|spec`, `router.scheduler` (InferencePool), `scaling` (WVA backend HPA/KEDA; mutually exclusive with `replicas`); example `parallelism: {tensor: 4, data: 8, dataLocal: 4}` with `nvidia.com/gpu: "4"`. Model URIs `hf://`, `s3://`, `pvc://` (RHOAI adds `oci://`). [src: https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-configuration, retrieved 2026-08-19] Red Hat multi-node example: DeepSeek-R1 DP/EP over RDMA/RoCE in red-hat-data-services/kserve `docs/samples/llmisvc/dp-ep/deepseek-r1-gpu-rdma-roce`. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19]

### 4.5 Autoscaling

| Mechanism | Applies to | Status (3.4) | Key fields / defaults |
|---|---|---|---|
| Knative (KPA) scale-to-zero | — | **Not available** ("Knative-based autoscaling is not available in KServe RawDeployment mode") | — |
| KEDA metrics-based (OpenShift Custom Metrics Autoscaler) | `InferenceService` | TP | annotation `serving.kserve.io/autoscalerClass: keda`; `spec.predictor.minReplicas/maxReplicas`; `autoscaling.metrics[].external.metric.backend: prometheus`, `serverAddress: https://thanos-querier.openshift-monitoring.svc:9092`, `query: vllm:num_requests_waiting`, `target.type: Value, value: 2`; guidance: TTFT/ITL SLO metrics for variable sequence lengths, e2e latency for uniform; windows 1–2 min (TTFT/ITL) vs 4–5 min (e2e); `vllm:num_requests_waiting > 0.1` to maximize throughput; `scaleDown.stabilizationWindowSeconds: 300` example |
| Workload Variant Autoscaler (WVA) + KEDA | `LLMInferenceService` | Dev Preview (doc) / TP (3.4 RN) | `VariantAutoscaling` CR (`llmd.ai/v1alpha1`): `scaleTargetRef {kind: Deployment, name}`, `modelID`, `minReplicas` (default 1), `maxReplicas` (default 2); ConfigMap `workload-variant-autoscaler-saturation-scaling-config`: `kvCacheThreshold` **0.80**, `queueLengthThreshold` **5**, `kvSpareTrigger` **0.10**, `queueSpareTrigger` **3**, `enableLimiter` false; inputs `kserve_vllm:kv_cache_usage_perc`, `kserve_vllm:num_requests_waiting` (max over 1-min window); HPA defaults scaleUp/scaleDown stabilization **240 s**, policy 10 pods per 150 s; "one inference stack per namespace"; scales cheapest variant first across accelerator variants |
| Upstream llm-d | — | v0.5 adds "scale-to-zero autoscaling"; v0.9 "SLO-driven autoscaling (KEDA + predicted latency)" | — |

[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19] [src: https://raw.githubusercontent.com/llm-d/llm-d/main/README.md, retrieved 2026-08-19] [src: https://api.github.com/repos/llm-d/llm-d/releases/tags/v0.9.0, retrieved 2026-08-19]

### 4.6 Hardware profiles (how GPUs are requested from the dashboard)

`HardwareProfile` CR: identifiers (resource label/identifier, type, default, min, max "or no maximum"), node selectors, tolerations, optional Kueue `LocalQueue` + workload priority ("Workload allocation strategy": Local queue vs Node selectors and tolerations). Replaces Accelerator Profiles and the Container Size selector. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_accelerators/index, retrieved 2026-08-19] Dashboard "Model server size" presets (Small/Medium/Large CPU/mem values): **UNVERIFIED** (not in 3.4 docs; defaults live in dashboard code).

---

## 5. Red Hat's own sizing guidance and benchmark publications

### 5.1 Documented rule-of-thumb (RHOAI 3.4 "Managing and monitoring models")

Quoted: "a model with `N` parameters in 16-bit precision requires approximately `2N` bytes of GPU memory. For example, an 8-billion-parameter model requires around 16GB of GPU memory, while a 70-billion-parameter model requires around 140GB." Recommended GPU configurations: "Small Models (1B–8B parameters): … a GPU with 24GB of memory is generally sufficient to support a small number of concurrent users"; "Models under 20B parameters require at least 48GB of GPU memory"; "between 20B - 34B parameters require at least 80GB or more of memory in a single GPU"; "Large Models (70B parameters) … distributed across multiple GPUs by using tensor parallelism … works best when GPUs have fast interconnects such as an NVLink"; "Very Large Models (405B parameters) … quantization is recommended … pipeline parallelism across multiple GPUs, or even across two servers". RAG/summarization: "instead of running an 8B model on a single 24GB GPU, deploying it on a larger GPU (e.g., 48GB or 80GB) or across multiple GPUs can improve performance by providing more memory headroom for the KV cache". Metrics defined: TTFT, ITL, TPOT, TPS, RPS, cost per million tokens. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_and_monitoring_models/index, retrieved 2026-08-19]

### 5.2 First-party benchmark numbers

| Publication | Setup | Result | Source |
|---|---|---|---|
| Red Hat MLPerf Inference v6.0 (2026-04-01) | GPT-OSS-120B, 8×B200, vLLM+llm-d on OpenShift AI (first Kubernetes MLPerf submission) | Offline **93,070.70 tok/s**; Server **71,588.13 tok/s**; latency constraints P99 TTFT <3 s, P99 TPOT <80 ms; tuning cut P99 TTFT 3.4 s→2.1 s (~38%) | https://www.redhat.com/en/blog/red-hat-ai-tops-mlperf-inference-v60-vllm-qwen3-vl-whisper-and-gpt-oss-120b |
| same | GPT-OSS-120B, 8×H200 | Offline 28,680 tok/s; Server 24,103.19 tok/s | same |
| same | GPT-OSS-120B, 8×MI350X (ROCm 7.0, RHEL) | Offline 64,293.30 tok/s; Server 58,373.27 tok/s (post-submission +20%/+24%) | same |
| same | Llama-2-70B, 8×MI350X | Offline 91,933.10 tok/s; Server 89,019.65 tok/s | same |
| same | Qwen3-VL-235B-A22B, 8×B200 | Server 67.86 samples/s; Offline 79.04 samples/s; 8×H200 Offline 18.02 / Server 11.05 samples/s | same |
| same | Whisper-Large-v3, 8×H200 Offline 36,395.70 tok/s; 2×L40S Offline 3,646.91 tok/s | batch-size tuning +40%, async scheduling +12.8%, CUDA graphs +6% | same; https://www.redhat.com/en/blog/red-hat-and-nvidia-setting-standards-high-performance-ai-inference (2026-04-02) |
| Red Hat Developer, Eagle3 speculative decoding (2026-04-16) | gpt-oss-120B, **1× H200-PCIe-141GB**, TP=1 and TP=2, vLLM, 3 draft tokens, concurrency 1–200 | ShareGPT: peak output throughput **2,024 tok/s baseline → 2,574 tok/s** (+27.2%); geomean over concurrencies 970.9→1171.7 tok/s (+20.7%), TTFT P95 7.31→6.52 s, ITL P95 13.7→12.0 ms; SWE-bench cost per 1M output tokens −19.4% | https://developers.redhat.com/articles/2026/04/16/performance-improvements-speculative-decoding-vllm-gpt-oss |
| Red Hat Developer, quantization (2025-10-06) | Qwen3-Coder-30B-A3B-Instruct, AWQ W4A16 (63.97 GB→16.69 GB), 1× L40S 48 GB vs BF16 on 4× L40 (g6e.12xlarge), MAX_MODEL_LEN 16,000, GuideLLM | max throughput ~8,056 tok/s (1 GPU quantized) vs ~6,032 tok/s (4 GPU BF16); HumanEval pass@1 0.933 vs ≈0.930 | https://developers.redhat.com/articles/2025/10/06/optimize-and-deploy-llms-production-openshift-ai |
| llm-d README highlights | Llama 3.1 70B on 4× MI300X (TP=4, gpu-mem-util 0.90, max-model-len 65536), Tesla/Red Hat, KServe LLMInferenceService | "3x higher output throughput and 2x faster TTFT with prefix-cache-aware routing vs round-robin" | https://raw.githubusercontent.com/llm-d/llm-d/main/README.md ; https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm |
| llm-d v0.5 blog | Wide-EP, 16 prefill + 16 decode B200 (EP=16, DP=16, TP=1), 1k/1k | "~50k output tokens/sec total throughput (~3.1k output tokens/sec per decode GPU)" | https://llm-d.ai/blog/llm-d-v0.5-sustaining-performance-at-scale |
| same | Qwen3-32B, 8 vLLM pods / 16× H100 (TP=2), shared-prefix synthetic 6k/1.2k/1k | 4.5–11k output tok/s; P50 TTFT 136–157 ms; "up to 109% higher throughput and 99% lower TTFT vs baseline" | same |
| same | Llama-3.1-70B, 4× H100 + IBM Storage Scale, 16K-token repeated prompts | storage-backed KV offload sustained ~185k tok/s; 13.9× at 250 users vs GPU-only | same |
| Red Hat blog 2024-01-16 (dated; pre-vLLM-runtime) | llama-2-7b 1×A10G (g5.2xlarge) 161.3 tok/s, $2.09/M tok; 13b 4×A10G 203.24 tok/s; 70b 8×A10G 62.65 tok/s; 70b 8×A100-40 (p4d) 155.18 tok/s, concurrency 10 | historical only | https://www.redhat.com/en/blog/evaluating-llm-inference-performance-red-hat-openshift-ai |
| RHOAI 3.4 SDG benchmark | gpt-oss-120b on 4× H100, QuALITY (266 articles), SDG Hub flows | Extractive Summary ≈15.12 h, Detailed Summary ≈12.99 h (N=50 completions/summary); Key Facts 0.35 h, Document Based 0.44 h; "steepest time reductions … between concurrency levels 10 and 30 … diminishing … beyond 50" | https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/customize_models_for_gen_ai_and_agentic_ai_applications/index |

(All rows retrieved 2026-08-19.)

### 5.3 Use-case material (AI-assisted dev, agentic, RAG)

- **OpenShift Lightspeed (OLS)**: BYO LLM; supported providers IBM watsonx, OpenAI, Azure OpenAI, RHEL AI, RHOAI, AWS Bedrock. "You must deploy the LLM on the Red Hat OpenShift AI single-model serving platform that uses the virtual large language model (vLLM) runtime." "OpenShift Lightspeed version 1.0 and later supports vLLM Server version 0.8.4 and later." x86_64 only; "Red Hat does not provide support for any specific models". [src: https://docs.redhat.com/en/documentation/red_hat_openshift_lightspeed/1.0/html-single/about/index, retrieved 2026-08-19] Reference deployment: Qwen3-8B on 1× NVIDIA L4 (AWS g6.4xlarge), vLLM NVIDIA GPU runtime, 1 replica, CPU 3/4, mem 8/14 GiB, `--max-model-len=6144 --enable-auto-tool-choice --tool-call-parser=granite`; `OLSConfig` provider type `rhoai_vllm`; MCP cluster-interaction needs a tool-calling-capable model ("larger models … are better at this"). [src: https://developers.redhat.com/articles/2025/11/05/use-openshift-lightspeed-locally-served-llms, retrieved 2026-08-19]
- **Developer Lightspeed for Red Hat Developer Hub (RHDH 1.9)**: "Bring Your Own Model"; providers via Llama Stack: OpenAI, RHOAI, RHEL AI, Ollama, vLLM, Gemini (Vertex AI). No GPU sizing published. [src: https://docs.redhat.com/en/documentation/red_hat_developer_hub/1.9/html-single/interacting_with_red_hat_developer_lightspeed_for_red_hat_developer_hub/index, retrieved 2026-08-19]
- **Ansible Lightspeed**: model is IBM watsonx Code Assistant (cloud, or on-prem on IBM Cloud Pak for Data); the Ansible Lightspeed on-prem service itself needs 5 GB RAM / 1 CPU / 40 GB disk; not a vLLM/RHOAI-served model. [src: https://docs.redhat.com/en/documentation/red_hat_ansible_lightspeed_with_ibm_watsonx_code_assistant/2.x_latest/html-single/red_hat_ansible_lightspeed_with_ibm_watsonx_code_assistant_user_guide/index, retrieved 2026-08-19]
- **Llama Stack / OGX on RHOAI 3.4** (TP): `LlamaStackDistribution` CR example resources requests 250m CPU/500Mi, limits 4 CPU/12Gi (one example 8 CPU); inference via `remote::vllm` (`VLLM_URL`), embeddings `inline::sentence-transformers`, vector stores inline/remote Milvus, pgvector, Qdrant, FAISS; RAG stack example uses llama-3.2-3b-instruct + Milvus + Docling ingestion; HA/autoscaling section exists. Providers' support statuses are mostly TP; Agents/MCP tool runtime Dev Preview. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_llama_stack/index, retrieved 2026-08-19]
- **Validated pattern "AI Generation with LLM and RAG"** (validatedpatterns.io, RHOAI + vLLM/NIM + EDB Postgres/Elasticsearch/MSSQL vector DB); GPU note from pattern docs: "For the 7B model, the g5.2xlarge instance was most affordable, but stepping up to the g5.12xlarge may be beneficial … due to … tensor parallelism" (as reported in search summary; page content not independently fetched — **UNVERIFIED wording**). [src: https://validatedpatterns.io/patterns/rag-llm-gitops/, retrieved 2026-08-19]
- **Model catalog recommended vLLM recipes** (TP, 3.4): H200-tuned, "Online Serving … 8K prefill / 1K generation", for GPT-OSS 120B, Llama 3-70B, DeepSeek R1 — values are inside the catalog model-card README (not publicly mirrored; **UNVERIFIED values**). [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]

---

## 6. Fine-tuning on RHOAI

### 6.1 Stack and status (3.4)

| Component | Status | Notes |
|---|---|---|
| **Kubeflow Trainer v2** (`TrainJob`, `ClusterTrainingRuntime`) | GA 2.1.0 (x86 only) | JobSet Operator required; Kubeflow SDK 0.3.0 in images |
| Kubeflow Training Operator v1 (`PyTorchJob`) | Deprecated (since 2.25) | images deprecated in 3.4 |
| KubeRay | GA 1.4.2 | Ray 2.53.0 images `quay.io/modh/ray:2.53.0-py312-cu128` / `-rocm64` |
| Red Hat build of Kueue | required for quotas (`kueue` set to `Unmanaged` in DSC so RHBoK manages it) | example quota "9 CPUs, 36 GiB memory, and 5 NVIDIA GPUs"; `amd.com/gpu` for AMD |
| **Training Hub** (Red Hat AI Innovation team) | documented path in "Customize models" guide | backends: `instructlab.training` (SFT), `mini-trainer` (OSFT), Unsloth (LoRA/QLoRA) |
| InstructLab | appears only as the SFT backend library (`instructlab.training`) and SDG Hub | the 1.x `ilab` end-to-end workflow is not the 3.4 documented path |
| CodeFlare Operator | removed in 3.0 (functions moved to KubeRay) | CodeFlare SDK still in workbench images |

[src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/customize_models_for_gen_ai_and_agentic_ai_applications/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_openshift_ai/index, retrieved 2026-08-19]

Pre-installed ClusterTrainingRuntimes (3.4): `training-hub` (CUDA, image `quay.io/opendatahub/odh-th06-cuda130-torch210-py312:odh-3.4`: PyTorch 2.10.0, Transformers 4.57.6, PEFT 0.18.1, TRL 0.24.0, DeepSpeed 0.18.9, Unsloth 2026.3.3, Flash Attention 2.8.3, MLflow 3.10.1), `training-hub-cpu`, `training-hub-rocm` (ROCm 6.4, PyTorch 2.9.1), `torch-distributed`, `torch-distributed-cpu`, `torch-distributed-rocm`. [src: https://access.redhat.com/articles/rhoai-supported-configs-3.x, retrieved 2026-08-19]

### 6.2 Supported methods (Training Hub matrix)

| Algorithm | Backend | Architectures |
|---|---|---|
| SFT (full, FSDP) | instructlab.training | GPT-OSS 20B/120B, Llama 3, Qwen 2.5, Qwen 3, Granite 3, Granite 4 (MoE hybrid), Phi 3/4, Mistral |
| OSFT (Orthogonal Subspace FT, continual learning) | mini-trainer | same as SFT |
| LoRA / QLoRA | Unsloth | GPT-OSS 20B/120B (**QLoRA only**), Llama 3, Qwen 2.5/3, Granite 3/4, Mistral |

Memory relationships (quoted): "OSFT Memory ~ 3 x r x SFT Memory, where r is the URR"; "At URR = 1/3, OSFT and SFT have similar memory usage"; "As `lora_r` approaches 0, the memory that LoRA uses should approach 1/4 * SFT"; LoRA uses Float16, QLoRA Float4 ("you must briefly place the Float16 model onto the GPU"); "OSFT typically takes about twice as long per phase". A memory estimator (SFT/OSFT only) ships in `training_hub/profiling/memory_estimator.py`. [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/customize_models_for_gen_ai_and_agentic_ai_applications/index, retrieved 2026-08-19]

### 6.3 Published sizing examples

| Example | Hardware | Source |
|---|---|---|
| OSFT example (Qwen2.5-1.5B-Instruct) | "2 nodes with 2 NVIDIA L40/L40S GPUs each (4 GPUs total), 4 CPUs and 32 GiB memory per node" | RHOAI 3.4 distributed workloads §6.4 |
| SFT example (Qwen2.5-1.5B, FSDP; `effective_batch_size 128`, `max_tokens_per_gpu 64000`, `nproc_per_node 2`) | "2 nodes with 2 NVIDIA GPUs each (Ampere-based or newer recommended), 4 CPUs and 64 GiB memory per node"; "validated with Qwen2.5 1.5B, 7B, and 14B models on 4x NVIDIA A100/80GB" | same |
| KFTO v1 SFT/LoRA example (HF SFTTrainer) | "8 worker nodes, where each worker node has 64 GiB memory, 4 CPUs, and 1 NVIDIA GPU" | same §5.3 |
| Storage | RWX PVC (e.g., ODF) for datasets/models/checkpoints; checkpoints to PVC or S3 | same §6–7 |
| Networking | RDMA PyTorchJob example (§5.4–5.5); RoCE 100 Gbps+ recommended | same |
| Ray quota example | ClusterQueue "9 CPUs, 36 GiB memory, and 5 NVIDIA GPUs" | RHOAI 3.4 managing guide |

[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/managing_openshift_ai/index, retrieved 2026-08-19]

---

## 7. Glossary mapping (vanilla Kubernetes / vLLM ↔ RHOAI)

| Neutral K8s / vLLM term | RHOAI / OpenShift term | Notes |
|---|---|---|
| Deployment running `vllm serve` | `InferenceService` (KServe RawDeployment, "Standard") using a vLLM `ServingRuntime` | dashboard "Model deployment"; runtime "vLLM NVIDIA GPU ServingRuntime for KServe" |
| llm-d stack (Gateway + EPP + vLLM pods) | `LLMInferenceService` + `LLMInferenceServiceConfig` ("Distributed Inference with llm-d") | GA in 3.4 on OCP ≥4.20 |
| vLLM container image | `registry.redhat.io/rhaii/vllm-cuda-rhel9:<ver>` (Red Hat AI Inference) / `quay.io/modh/vllm@sha256` | RHOAI 3.4 = vLLM v0.18.0 |
| Node pool / node group | `MachineSet` (or `MachineConfigPool` for OS config); Hosted control planes `NodePool` | GPU nodes get taints e.g. `nvidia.com/gpu` |
| Node labels / selectors / taints for GPUs | **Hardware Profile** (dashboard CR with identifiers, node selectors, tolerations, Kueue LocalQueue) | replaces Accelerator Profiles |
| Device plugin (nvidia) | NVIDIA GPU Operator `ClusterPolicy` + NFD | AMD GPU Operator; Intel Gaudi Base Operator; IBM Spyre Operator |
| Ingress / Gateway API | OpenShift Router (Route) or Gateway API (`Gateway openshift-ai-inference` in `openshift-ingress`) | llm-d uses Gateway API; model routes w/ token auth |
| HPA / KEDA | OpenShift Custom Metrics Autoscaler (KEDA) `ScaledObject`; WVA `VariantAutoscaling` for llm-d | Knative scale-to-zero not available in Raw mode |
| Multus / SR-IOV / RDMA | SR-IOV Network Operator, NVIDIA Network Operator, `NetworkAttachmentDefinition` | RoCE/GPUDirect TP |
| Kueue / Volcano queues | Red Hat build of Kueue (`ClusterQueue`, `LocalQueue`), `kueue` component Unmanaged | Hardware Profile can bind a LocalQueue |
| Kubeflow Training Operator / TrainJob | "Training Operator" (v1, deprecated) / "Kubeflow Trainer v2" (`TrainJob`, `ClusterTrainingRuntime training-hub`) | images `quay.io/opendatahub/odh-th06-*` |
| Ray cluster | KubeRay `RayCluster` via CodeFlare SDK in workbench | Ray 2.53.0 images |
| Jupyter pod | Workbench (Notebook CR) in a Data Science Project | default PVC 20Gi |
| Object store (S3) | "Connection" (S3-compatible; ODF/MinIO/AWS) | required for model serving + pipelines |
| OCI image with weights | ModelCar / "OCI model storage" (`oci://`) | model registry can build these |
| Kubeflow Pipelines | "AI pipelines" (Data Science Pipelines 2.16, Argo 3.7.3) | — |
| Llama Stack | Llama Stack Operator (3.4) → **OGX** (3.5) | RAG/agents |
| Prometheus | OpenShift Monitoring / User Workload Monitoring; Thanos querier `https://thanos-querier.openshift-monitoring.svc:9092` | vLLM metrics `vllm:*`, llm-d `kserve_vllm:*`, EPP metrics |
| Model hub | AI Hub → Model catalog; Model registry (Kubeflow Model Registry) | validated models with Performance Insights |
| API gateway / rate limiting | MaaS (Kuadrant / Red Hat Connectivity Link) | token quotas per subscription |
| Namespace | Project (Data Science Project) | — |

[src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/configuring_your_model-serving_platform/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/deploy_models_using_distributed_inference_with_llm-d/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_accelerators/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.4/html-single/working_with_distributed_workloads/index, retrieved 2026-08-19] [src: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html-single/release_notes/index, retrieved 2026-08-19]

---

## 8. Calculator-ready defaults derived from the above (for the skill)

| Input | Recommended default | Basis |
|---|---|---|
| `gpu_memory_utilization` | 0.90 (Red Hat/vLLM default); use 0.85 when co-locating or for headroom | vLLM v0.18 / RHAII 3.4 / llm-d guide example |
| KV dtype | model dtype unless `--kv-cache-dtype fp8` on Ada/Hopper/Blackwell/MI300+ | vLLM v0.18; RH quantization matrix |
| Per-pod CPU for vLLM | ≥ 2×(2+N_gpu) vCPU with SMT; Red Hat examples 2–6 CPU limit for 1 GPU | vLLM docs; RHOAI examples |
| Per-pod host RAM | Red Hat examples 16–32 GiB limit per 1-GPU pod; multi-GPU pods scale roughly with weights staged via CPU | RHOAI examples (no formula published — UNVERIFIED scaling) |
| Platform overhead | 2 workers × 8 CPU/32 GiB for RHOAI + 1.6 vCPU/2 GiB for distributed workloads; 3 control plane × ≥4 CPU/16 GB (scale with table §3.1); optionally 3 infra × 4 CPU/24 GB | RHOAI install guide; OCP docs |
| Rollout headroom | +100% GPU (200% of requests) for rolling update; 0 for Recreate | RHOAI deploying models |
| Model storage | OCI ModelCar for fast cold start; S3 mandatory for platform; RWX PVC for multi-node TP/PP and training | RHOAI docs |
| Multi-node inference | TP intra-node (NVLink preferred), PP across nodes ≥2; RoCE ≥100 Gbps for P/D and wide-EP | RHOAI docs |
| Autoscale signal | `vllm:num_requests_waiting` (KEDA) or WVA thresholds kv 0.80 / queue 5 | RHOAI docs |
| Per-model min vRAM anchors | table §1.5 (e.g., 8B BF16 19 GB; 8B FP8 11 GB; 70B BF16 163 GB; 70B FP8 84 GB; 70B W4A16 46 GB; gpt-oss-120b 76 GB; DeepSeek-R1 W4A16 428 GB) | validated models doc |

---

## Confidence & gaps

**Solid (primary Red Hat docs, retrieved today):** RHOAI version/lifecycle dates; component version matrix for 3.3/3.4; vLLM/LLM-Compressor versions per product; RHAII 3.4 accelerator and quantization support tables; required operators per accelerator; OCP minimums and control-plane/infra sizing tables; RHOAI 2×(8 CPU/32 GiB) minimum, SNO 32/128, +1.6 vCPU/2 GiB for distributed workloads; KServe Raw-only in 3.x; llm-d GA 0.7.1 in 3.4 and prerequisites; LLMInferenceService fields and examples; WVA defaults; KEDA autoscaling YAML; vLLM v0.18 defaults (gpu-mem-util 0.9, chunked prefill on, CPU 2+N rule); Red Hat rule-of-thumb GPU sizing; validated-model min-vRAM matrix; MLPerf v6.0 and llm-d benchmark figures; Training Hub methods and example hardware; Lightspeed BYO-model requirements.

**Shaky / secondary:** llm-d README performance claims (vendor/partner blogs, not peer-reviewed); the 2024 Red Hat AWS cost benchmark (pre-vLLM runtime, likely TGIS); validated-pattern GPU wording (from search summary only); upstream ODH controller resource requests used as proxy for RHOAI component overhead; Intel Gaudi K8s resource name not confirmed in RHOAI docs.

**Could not find / UNVERIFIED:** per-component CPU/RAM overhead table for RHOAI (dashboard, KServe, pipelines, TrustyAI, Kueue…) — Red Hat does not publish one; dashboard "Model server size" preset values; MIG-specific guidance in RHOAI docs (only NVIDIA operator docs); token-length definitions of the model-catalog scenarios (Chatbot/RAG/Long RAG/Code Fixing); the H200 "recommended vLLM recipe" values (inside catalog only); published storage read-throughput requirements for model loading; subscriber-only KB article 7141739 (llm-d migration) content; OGX/Llama Stack GPU sizing; any Red Hat-published tok/s tables for RHOAI validated models outside the dashboard UI (HF model cards no longer carry inference-performance tables).
