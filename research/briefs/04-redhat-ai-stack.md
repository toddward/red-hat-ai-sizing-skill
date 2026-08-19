# Brief 04 — Red Hat AI stack: OpenShift AI, vLLM, llm-d, Red Hat AI Inference Server — sizing and platform facts

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/04-redhat-ai-stack.md

## Goal
Give the skill the Red Hat-specific facts it needs to recommend a cluster shape that an OpenShift AI
(RHOAI) engineer can actually build, while staying correct for vanilla Kubernetes/vLLM.

## Deliverables
1. **Current product landscape (as of Aug 2026)**: Red Hat OpenShift AI (current version, lifecycle),
   Red Hat AI Inference Server (vLLM-based; supported accelerators; where it runs: RHOAI, OpenShift,
   RHEL, other), RHEL AI (status), llm-d (what it is, release state, components: inference scheduler /
   EPP, KV-cache-aware routing, disaggregated prefill/decode, prefix-cache aware routing), Red Hat AI
   validated models / the RedHatAI HF org and LLM Compressor. Cite Red Hat docs/product pages.
2. **Hardware support matrix**: which NVIDIA (incl. MIG/time-slicing), AMD (ROCm), Intel (Gaudi)
   accelerators RHOAI / the inference server support, required operators (NVIDIA GPU Operator, Node
   Feature Discovery, AMD GPU operator, Kernel Module Management), and any documented limits.
3. **Cluster sizing facts**: OpenShift control-plane and infra-node minimum requirements; RHOAI
   operator/component overhead (dashboard, KServe/ModelMesh, pipelines, notebooks, model registry,
   TrustyAI, Kueue, etc.) in CPU/RAM; recommended worker-node shapes for GPU inference; storage classes
   and what model storage needs (S3-compatible object store vs PVC, OCI model images / ModelCar,
   read throughput for model loading); networking requirements (RDMA/GPUDirect, SR-IOV, Multus) for
   multi-node inference and training. Cite the docs.
4. **Serving runtimes and their sizing-relevant knobs**: KServe single-model serving with the vLLM
   runtime (ServingRuntime / InferenceService resources, gpu_memory_utilization, max-model-len,
   tensor-parallel-size, enable-prefix-caching, kv-cache-dtype, max-num-seqs), multi-node / multi-GPU
   serving, autoscaling (KEDA/KServe, scale-to-zero), model caching (PVC / OCI), the documented default
   resource requests/limits. Include the exact config fields an engineer sets.
5. **Red Hat's own sizing guidance**: any Red Hat reference architectures, validated patterns,
   sizing guides, performance/benchmark publications (e.g. for Llama, Granite, gpt-oss, DeepSeek on
   H100/H200/MI300X with vLLM/llm-d), and the Red Hat Developer / AI use-case material (AI-assisted
   development e.g. Developer Lightspeed / OpenShift Lightspeed / Ansible Lightspeed, agentic
   platforms such as Llama Stack on OpenShift, RAG patterns). Extract concrete numbers
   (tok/s, concurrency, GPU counts) wherever published.
6. **Fine-tuning on RHOAI**: distributed training stack (Kubeflow Training Operator / Ray / Kueue,
   InstructLab), supported methods (LoRA/QLoRA/full SFT), storage and networking requirements,
   any published sizing examples.
7. A short **glossary mapping** neutral Kubernetes/vLLM terms ↔ RHOAI terms (e.g. Deployment vs
   InferenceService, node pool vs MachineSet) so the skill can speak both.
