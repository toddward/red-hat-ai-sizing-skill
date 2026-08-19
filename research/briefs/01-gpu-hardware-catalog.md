# Brief 01 — GPU / accelerator & node hardware catalog

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/01-gpu-hardware-catalog.md

## Goal
Produce the hardware reference table the sizing skill will use to turn "I need X GB of VRAM and Y tok/s"
into concrete accelerators and node shapes. Accuracy matters more than breadth.

## Deliverables
1. **Accelerator table** (one row each), with columns: vendor, name, form factor (SXM/OAM/PCIe), memory
   (GB) and type (HBM3/HBM3e/GDDR), memory bandwidth (TB/s), dense FP16/BF16 TFLOPS, dense FP8 TFLOPS,
   FP4/NVFP4 or MXFP4 TFLOPS if applicable, TDP (W), intra-node interconnect (NVLink gen + GB/s, Infinity
   Fabric, PCIe gen), MIG/partitioning support, availability status (shipping / announced / EOL), and an
   indicative list price per GPU if a credible public number exists (mark UNVERIFIED otherwise).
   Cover at minimum: NVIDIA A100 40/80GB, H100 80GB (SXM and PCIe/NVL), H200 141GB, H20, L4, L40S,
   RTX PRO 6000 Blackwell Server Edition, B200, B300, GB200 NVL72 (per-GPU and per-rack figures),
   GB300; AMD MI300X, MI325X, MI350X, MI355X; Intel Gaudi 3. Note anything newer that is actually
   shipping as of Aug 2026.
2. **Standard node shapes**: DGX/HGX 8-GPU nodes, OEM 4- and 8-GPU servers (Dell, HPE, Lenovo,
   Supermicro examples), AMD MI300X 8-OAM nodes, and typical cloud instances that map to them
   (AWS p4d/p5/p5e/p5en/p6, GCP a3-high/mega/ultra, a4, Azure ND H100 v5 / ND H200 v5 / ND GB200).
   For each: GPU count, total GPU memory, host CPU (model/cores), host RAM, local NVMe, network NICs.
3. **Host-side sizing rules of thumb for inference and fine-tuning nodes**, with sources: host RAM
   relative to total GPU memory, CPU cores per GPU, local NVMe for model weights cache, PCIe lanes,
   why these matter (model loading time, CPU-side tokenisation/scheduling in vLLM, checkpointing).
4. **Storage guidance**: model weight sizes by parameter count and precision (formula + examples), where
   weights live (S3/object store vs PVC vs local NVMe), read-throughput needed to load an N-GB model in
   T seconds, checkpoint sizes for fine-tuning, and a rule for how much storage to provision.
5. **Networking/fabric**: NVLink/NVSwitch domain sizes per generation, when tensor-parallel must stay
   inside an NVLink domain, InfiniBand (NDR/XDR) vs RoCE v2 for multi-node, per-GPU NIC bandwidth
   norms (e.g. 400Gb/s per GPU on H100 clusters), and what is needed for (a) single-node inference
   replicas, (b) multi-node inference (TP/PP across nodes, llm-d disaggregated prefill/decode), (c)
   multi-node fine-tuning (FSDP/DeepSpeed all-reduce traffic).
6. A short **"which GPU for which job" decision table**: memory-bound vs compute-bound workloads,
   large-model single-node fit thresholds (e.g. what fits on 1×H100, 1×H200, 8×H100, 8×B200 at
   FP16/FP8/INT4), and cheapest viable option for small models (L4/L40S/RTX PRO 6000).
