# Deterministic sizing formulas

Implementation: `scripts/size.py`. Research basis: `research/02-sizing-math.md`. All arithmetic uses decimal GB internally for catalog/device values; JSON also reports GiB where useful. Analytic throughput is a planning estimate, not a benchmark.

## Application order

1. Resolve a model from `references/model-catalog.json`, a saved `hf_lookup.py inspect` profile, or manual fields.
2. Resolve a GPU from `references/gpu-catalog.json`; when absent, use the six-row built-in table and emit a warning.
3. Require explicit peak concurrency, a total-user population, or batch items plus a deadline; apply the selected use-case defaults unless the CLI overrides them.
4. Resolve physical weight and KV precision.
5. Enumerate TP in `1,2,4,8` within one node/domain and keep every one-request fit.
6. Calculate the limiting rank's weights, runtime budget, and layer-wise cache.
7. Calculate memory concurrency, average-context decode roofline, prefill, and their coupled steady-state SLO capacity.
8. For each fit, apply headroom and take the maximum memory/decode/prefill/HA replicas; `auto` minimizes total GPUs (tie: lower TP, therefore replicas over extra PCIe TP).
9. Multiply replicas by `TP*PP`, then round GPUs to nodes.

## Model and weight memory

`weight_bytes = P_total * 1e9 * physical_bytes_per_weight`

| Precision | Payload bytes/weight | Caveat |
|---|---:|---|
| FP16/BF16 | 2 | Physical checkpoint tensors override the scalar. |
| FP8/INT8 | 1.05 | Observed safetensors ratio including scales and retained BF16 layers. |
| INT4/W4A16 | 0.56 | Observed safetensors ratio including quantization metadata. |
| NVFP4 | 0.58 | Observed safetensors ratio including scales and retained BF16 layers. |
| MXFP4 | 0.56 | Observed safetensors ratio including scales and retained BF16 layers. |
`weight_bytes_per_rank = weight_bytes / (TP * PP)`
All MoE weights are resident. `P_active` is used only for first-order compute. These fallbacks follow observed checkpoint ratios in `references/node-and-network.md` §2; an exact loaded/checkpoint byte count overrides them. Sources: [vLLM quantization](https://docs.vllm.ai/en/latest/features/quantization/), [Transformer Engine FP8/FP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html), [GPT-OSS evaluation](https://deploymentsafety.openai.com/gpt-oss/evaluation).

## KV and recurrent cache

For full/sliding standard attention:

```text
KV_request = 2 * n_kv * head_dim * kv_bytes
             * (L_full*T + L_sliding*min(T, window))
```
The leading 2 is K+V. MHA has `n_kv=n_query`; MQA has one KV head; other values are GQA. On a TP rank, `n_kv_local=max(1,ceil(n_kv/TP))`; TP above the KV-head count replicates cache. PP uses the maximum `ceil(layers/PP)` rank.

For DeepSeek-style MLA:

```text
KV_request = (kv_lora_rank + qk_rope_head_dim) * kv_bytes
             * (L_full*T + L_sliding*min(T, window))
```
MLA latent cache is treated as TP-replicated. Backend-specific layouts, such as vLLM's special 656-byte cache head, must be supplied through a future physical-profile extension.

For Mamba-1/Mamba-2, the exact physical state needs fields absent from the current profile schema. The CLI sizes attention layers and marks recurrent state **UNVERIFIED/omitted** rather than inventing it; future state is `slots*sum(product(per-rank conv/SSM shapes)*bytes)`. Sources: [PagedAttention/KV formula](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf), [vLLM hybrid cache](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/), [vLLM MLA cache interface](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py), [vLLM Mamba shapes](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/mamba_utils.py).

`--prefix-hit` reduces prefill work only. It does not multiply active KV memory: physical memory sharing needs prefix identities, reuse cardinality, residency, and block alignment. Source: [vLLM automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

## Rank fit and memory concurrency

```text
rank_budget = GPU_memory_bytes * gpu_mem_util
rank_KV_pool = rank_budget - weight_bytes_per_rank - framework_overhead_bytes
users_per_replica_memory = floor(rank_KV_pool / rank_KV_per_request)
fits = users_per_replica_memory >= 1 on every rank
```
Unavailable memory shown as overhead is `(1-gpu_mem_util)*VRAM + explicit framework overhead`. The default explicit overhead is zero because the report requires an engine profile and the 0.90 memory fraction already reserves 10%; set `--framework-overhead-gb` from the actual engine profile. vLLM's current upstream default is 0.92, while this calculator deliberately uses 0.90. Source: [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/).

## Decode, prefill, and SLO capacity

```text
avg_ctx = ISL + OSL/2                         # or --avg-context
weight_bytes_step_dense = all resident weights once
weight_bytes_step_MoE = min(total_weight_bytes, active_weight_bytes*batch)
bytes_step = weight_bytes_step + batch*KV_bytes(avg_ctx)
attention_FLOPs = 2*batch*avg_ctx*attention_layers*query_heads*head_dim*2
FLOPs_step = 2*P_active*batch + attention_FLOPs
base_decode_step = max(bytes_step/(aggregate_BW*MBU), FLOPs_step/(aggregate_dense_FLOPS*MFU_decode), min_step)
prefill_FLOPs_per_token = 2 * P_active * (1 + MoE_overhead)
aggregate_compute = dense_peak * ranks * prefill_MFU * TP_efficiency
prefill_tok_s = aggregate_compute / prefill_FLOPs_per_token
effective_ISL = ISL * (1-prefix_hit)
TTFT_one = effective_ISL / prefill_tok_s
W(b) = TTFT_one + OSL/tps_user(b)
lambda(b) = b/W(b)
rho_p(b) = lambda(b)*effective_ISL/prefill_tok_s
coupled_decode_step(b) = base_decode_step(b)/(1-rho_p(b))
TTFT_load(b) = TTFT_one*(1 + rho_p(b)/(2*(1-rho_p(b))))
```
Iterate the last three equations for each batch and select the largest memory-fit `b` with `rho_p<=target_util`, modeled TTFT within SLO, and per-user decode rate within SLO. Chunked prefill consumes the same GPU time as decode, hence the `1/(1-rho_p)` coupling. Max context sizes memory; average active context sizes decode KV traffic. If batch 1 misses decode tps, report it and exclude that unattainable constraint from fleet capacity. The decode step has a 5 ms `A: UNVERIFIED` scheduler/kernel floor; MBU/MFU are also **UNVERIFIED**, with MBU 0.35/0.65 fleet sensitivity. Queue/network/API time remains omitted. Sources: [vLLM architecture](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm), [inference roofline discussion](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf).

## Interactive and batch fleets

Interactive population defaults come from `references/use-case-profiles.md` and are marked `A:`. There is no implicit workload: provide `--concurrent`, `--total-users`, or batch `--items` plus `--deadline-hours`. Explicit concurrency wins overlapping inputs and emits a note.

```text
lambda=users*active_fraction*requests_per_hour*calls_per_task*fanout/3600; C=ceil(lambda*residence*1.30)
C_plan=ceil(C_or_explicit*(1+headroom)); R_x=ceil(C_plan/users_x); replicas=max(R_memory,R_decode,R_prefill,HA_floor)
GPUs=replicas*TP*PP; nodes=ceil(GPUs/gpus_per_node)
```
Offline batch does not use Little's-law concurrency, the 1.30 population burst, or latency/SLO users per replica. Its default context is `ceil((ISL+OSL)/512)*512`; `--context` and `--batch` override the served context and memory-maximum batch respectively.

```text
q_items=items/(deadline_h*3600); Q_pre_required=q_items*ISL; Q_dec_required=q_items*OSL
b=min(memory_max_batch,--batch); Q_dec_replica=b/decode_step(b); Q_pre_replica=prefill_tok_s
service_s/item=ISL/Q_pre_replica + OSL/Q_dec_replica; q_replica=target_util/service_s/item
q_plan=q_items*(1+headroom); replicas=ceil(q_plan/q_replica); GPUs=replicas*TP*PP
hours_to_finish=items/(replicas*q_replica*3600)
```
Batch headroom defaults to 0.20 and is labeled; batch HA defaults to `none`. Interactive HA defaults to `replica`; `node` adds `floor(gpus_per_node/(TP*PP))` replicas and reports one-node-down capacity. Source for interactive Little's Law: [Little 1961](https://pubsonline.informs.org/doi/pdf/10.1287/opre.9.3.383).

## Default constants

| Constant | Default | Status/source |
|---|---:|---|
| GPU memory utilization | 0.90 | UNVERIFIED conservative policy; report §3.3; [vLLM default is 0.92](https://docs.vllm.ai/en/latest/configuration/engine_args/). |
| Decode MBU | 0.50 | UNVERIFIED; sensitivity 0.35/0.65; round-1 review default. |
| Decode MFU | 0.40 | UNVERIFIED decode roofline planning factor. |
| Minimum decode step | 5 ms | A: UNVERIFIED scheduler/kernel-launch floor; `--min-step-ms`. |
| Prefill MFU | 0.40 | UNVERIFIED; sensitivity 0.25–0.60; report §3.3. |
| Prefill target utilization | 0.70 | UNVERIFIED queueing headroom; override with `--target-util`. |
| Training MFU | 0.30 | UNVERIFIED worked-example value; report §5.5. |
| Fast-interconnect TP efficiency 1/2/4/8 | 1.00/0.95/0.90/0.85 | UNVERIFIED interpolation ending at report's 0.85 value. |
| PCIe-only TP efficiency 1/2/4/8 | 1.00/0.80/0.65/0.50 | A: UNVERIFIED planning values when the NVIDIA GPU catalog row has no NVLink. |
| MoE routing overhead | 0.00 | No portable sourced value; explicit override. |
| Framework overhead | 0 GB/rank | Must be profiled; memory-utilization reserve remains. |
| Replica/throughput headroom | 0.20 | Applied to interactive concurrency or batch items/s and labeled in output. |
| Minimum production replicas | 2 | Interactive `--ha-mode replica` default; batch defaults to `none`. |
| Population burst reserve | 1.30 | A: interactive total-user derivation only; never batch. |
| Fine-tune Adam state | 16 B/trainable parameter | BF16 weight + BF16 grad + FP32 master + two FP32 Adam moments. |
| QLoRA base | 4.127 bits/base parameter | [QLoRA paper](https://arxiv.org/html/2305.14314v1). |

## Fine-tuning

This implementation uses 16 B/trainable parameter: 2 B BF16 weight + 2 B BF16 gradient + 4 B FP32 master + 8 B Adam moments. FP32 gradients would make 18 B; use a measured trainer profile when that layout applies.

```text
full_persistent = 16*P
LoRA_A = rank * sum_adapted_layers(d_in+d_out)
LoRA_persistent = BF16_base + 16*A
QLoRA_persistent = P*(4.127/8) + 16*A
checkpoint_activation_floor = 2*sequence*microbatch*hidden*layers
flash_no_checkpoint = 34*L*sequence*microbatch*hidden
pre_flash_no_checkpoint = L*s*b*h*(34 + 5*heads*s/h) # only --no-flash-attention
minimum_N = smallest N with persistent/N + activation + framework <= VRAM*u
recommended_N = next_power_of_two(minimum_N)          # and >=2 for >13B full FT
full_FLOPs/token = 6P                 # UNVERIFIED approximation
LoRA_or_QLoRA_FLOPs/token = 4P        # UNVERIFIED approximation
tokens/s/GPU = dense_BF16_peak*training_MFU / FLOPs_per_token
hours = dataset_tokens*epochs/(tokens/s/GPU*N*3600)
```
FlashAttention is the default activation model; gradient checkpointing and microbatch 1 default on, and output compares checkpointing on/off. If activation alone exceeds rank budget, the selected plan returns `infeasible_reason` with the activation, budget, microbatch, and sequence rather than inventing a huge fleet. ZeRO-3/FSDP is ideal persistent-state sharding; all-gathers, collectives, temporary kernels, allocator state, and actual activation sharding are omitted. Sources: [FlashAttention](https://arxiv.org/abs/2205.14135), [Hugging Face memory anatomy](https://huggingface.co/docs/transformers/model_memory_anatomy), [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/), [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html).

## Embeddings and cost

Embedding baseline: Granite 311M, 1,828 documents/s on one H100 at batch 1,024 and sequence 512. The script's inverse parameter/token and dense-FLOP scaling is **UNVERIFIED**. Source: [Granite embedding model card](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2).

Cost and token/API comparison equations are copied from `references/cost-model.md`:

```text
OD_month = GPUs*rate*hours_month*uptime
reserved_month = GPUs*OD_rate*(1-discount)*730
power_year = facility_kW*8760*electricity
TCO_year = GPU_capex/years + power_year
owned_GPU_hour = TCO_year/(GPUs*8760*utilization)
crossover_u = TCO_year/(GPUs*8760*cloud_rate)
USD_per_1M = system_hourly_cost*1e6/(tok_s*3600*serve_util)
API_day = input_tokens_day/1e6*input_price + output_tokens_day/1e6*output_price
self_host_day = TCO_year/365                         # else OD_GPU_rate*GPUs*24
payback_days = GPU_capex/(API_day-self_host_day)     # only when savings are positive
```
Every cost output is stamped `indicative` with the retrieval date in `references/cost-defaults.json`. A missing quoted GPU price falls back to labeled `on_prem.planning_defaults_usd`; missing node power uses `GPUs*TDP*1.30` and labels that `A:` host/fan overhead. Missing cost data returns `cost data unavailable`; output notes 24/7 reserved billing and includes `openshift_subscription: quote field`.

## Host BOM

`host --gpu G --gpus N` reports per-node and cluster values. Nodes default from the catalog GPU slots. Host RAM is at least `2*GPU_memory*GPUs_per_node`; physical CPU cores are a 6/GPU floor and 12–16/GPU target. Local NVMe is at least twice the largest model artifact and targets 4–8 TB usable for an eight-GPU node. Single-node service uses at least two 100 GbE links; multi-node TP/PP/P-D/training uses one 400 Gb/s RDMA NIC per GPU. IT power uses the node table or the labeled TDP fallback above. Each output group cites `references/node-and-network.md` §1/§3.

## Reproducible worked examples

Llama 3.3 70B, FP8 weights/BF16 KV, 60 concurrent, 6,000/500 tokens, 16,384 max context, default 20% headroom and HA:

```shell
python3 scripts/size.py inference --model meta-llama/Llama-3.3-70B-Instruct --compare-gpus H100-80GB,H200-141GB --concurrent 60 --context 16384 --input-tokens 6000 --output-tokens 500 --weight-precision fp8 --ttft-slo-s 2 --tok-s-per-user 20 --format md
```

| GPU | Auto TP | Memory/SLO users per replica | Binding | Replicas | GPUs | Nodes |
|---|---:|---:|---|---:|---:|---:|
| H100 80 GB | 4 | 39/39 | memory | 2 | 8 | 1 |
| H200 141 GB | 2 | 33/21 | decode | 4 | 8 | 1 |

Auto TP reports memory/SLO users, replicas, and GPUs for every fitting TP, then minimizes GPUs. On H200 TP2 and TP4 both use eight GPUs, so the lower-TP tie break selects TP2. For supported GPUs, BF16/FP16 KV results include an FP8-KV users/GPU hint; `fit` emits deployable vLLM args and a saturation reason.

GPT-OSS-120B, native MXFP4 payload, BF16 KV, one 131,072-token request, non-HA:

```shell
python3 scripts/size.py inference --model openai/gpt-oss-120b --gpu H100-80GB --weight-precision mxfp4 --context 131072 --input-tokens 120000 --output-tokens 1000 --concurrent 1 --replicas-min 1 --headroom 0
```

Result: TP=1; scalar weights=65.424 GB; hybrid KV/request=4.837 GB; rank KV pool=6.576 GB; one memory slot; one GPU. The exact published checkpoint overrides the scalar fallback when known, so procurement requires loaded-tensor profiling.

Nominal 8B, sequence 4,096, microbatch 1, rank-16 q/k/v/o+MLP adapters, gradient checkpoint floor, 30M tokens, H100:

| Method | Persistent GB | Activation GB/rank | Min/recommended GPUs | Compute-only hours |
|---|---:|---:|---:|---:|
| Full | 128.000 | 1.074 | 2/2 | 0.674 |
| LoRA | 16.671 | 1.074 | 1/1 | 0.898 |
| QLoRA | 4.798 | 1.074 | 1/1 | 0.898 |

## Differences from gpu-calc

The calculator uses layer-wise full/sliding/MLA cache math, limiting-rank TP/PP placement and KV-head replication instead of pooled VRAM fit. Exact profile inputs replace fixed PagedAttention efficiency; prefix hit reduces prefill compute, not request KV. It adds SLO-qualified decode/prefill capacity, explicit populations or batch deadlines, PCIe-aware TP, normal/replica/node HA, and a host BOM. Explicit memory utilization, profiled overhead, and visible headroom replace the old 8%/0.5 GB overhead and fixed 1.20 multiplier.

## Not modeled; mandatory caveats

- Physical checkpoint scales, padding, mixed tensor dtypes, tied tensors, vision/audio towers, draft models, and adapter multiplexing unless supplied by the selected profile/flags.
- Exact Mamba/linear recurrent state, ReplaySSM, speculative-state buffers, hybrid page padding, cache block rounding, prefix identities/residency, KV offload, or disaggregated KV transfer.
- Exact attention/kernel traffic, logits, sampling, scheduler/API/network time, queue distributions, collectives, expert-routing skew, and cross-node fabric contention.
- Kernel/backend/quantization compatibility or accuracy beyond warnings (NVFP4 on non-Blackwell, INT8 on Blackwell), measured MFU/MBU, percentile TTFT/TPOT, or SLO goodput. KV choices are limited to FP16 and FP8 planning payloads; emitted vLLM args select the appropriate FP8 spelling for supported hardware.
- Training all-gather/bucket/transient/allocator peaks, recomputation cost, sequence/pipeline parallel activation changes, dataloader or checkpoint I/O.
- Embedding batch limits, tokenizer cost, model-specific kernels, CPU break-even, reranker/vector capacity; complete server capex, support, colo, operations, software, taxes, residual value, or price drift.

Before purchase, profile loaded memory and run arrival-rate load tests on the exact checkpoint, engine, GPU topology, precision, ISL/OSL distribution, prefix locality, and requested percentiles.
