# Deterministic GPU sizing math for inference, fine-tuning, embeddings, and reranking

Retrieved and calculated: 2026-08-19. Capacity units in this report are bytes and GiB (`2^30` bytes) unless a vendor or checkpoint uses decimal GB. Every worked value is deterministic arithmetic over the cited configuration; `UNVERIFIED` identifies a planning assumption for which no portable, authoritative value exists.

## Executive answer

A defensible calculator must keep four questions separate: whether one replica fits, whether it meets latency at a chosen batch/concurrency, how much SLO-qualified throughput that replica supplies, and how many replicas the arrival process requires. Parameter count alone answers none of them. The exact fit equation is

`resident_bytes_per_rank = weight_shard + KV_or_state_cache + profiled_peak_activations + runtime_non_tensor + graphs + adapters + draft_model + safety_reserve`.

The exact service equation is

`required_replicas = max(memory_replicas, input_rate_replicas, output_rate_replicas, availability_replicas)`,

where rate capacity must come from an SLO-qualified benchmark at the intended input/output-length distribution. vLLM itself profiles weights, peak activation memory, and non-Torch allocations before assigning the remaining memory to KV cache, and its current engine default is `gpu_memory_utilization=0.92`; an explicit `kv_cache_memory_bytes` overrides automatic inference. [src: https://docs.vllm.ai/en/latest/configuration/engine_args/, retrieved 2026-08-19] A calculator that substitutes a single generic “overhead percent” can be useful as a rough screen but is not an exact fit test.

For standard attention, BF16 KV cache for one logical token is `2 × layers × local_KV_heads × head_dim × 2 bytes`. The leading 2 is K plus V. For sliding-window, hybrid, MLA, and state-space layers, this scalar formula is wrong; the cache must be summed by layer type. The standard-attention identity is also used in the PagedAttention analysis. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19]

For throughput, decode is commonly bandwidth-bound while prefill is commonly compute-friendly, but neither statement justifies a universal utilization constant. The H100 SXM has 80 GB, 3.35 TB/s HBM bandwidth, 900 GB/s NVLink, and 1,979 TFLOP/s BF16 Tensor Core throughput with sparsity; this report therefore uses 989.5 TFLOP/s as the dense BF16 peak by removing the advertised 2:1 sparsity uplift. [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19] MFU, MBU, tensor-parallel efficiency, and queueing headroom remain workload measurements, not hardware specifications.

## 1. Units, symbols, and invariants

| Symbol | Meaning |
|---|---|
| `P_total`, `P_active` | Total resident parameters and parameters exercised per token. For MoE, total determines weight residency while active determines first-order compute. |
| `b_w`, `b_kv` | Physical bytes per weight or KV element, including scale/metadata amortization where relevant. |
| `L`, `n_q`, `n_kv`, `d_h` | Layer count, query heads, KV heads, and head dimension. |
| `T`, `I`, `O` | Resident sequence length, input tokens, and output tokens. During generation, `T` grows from `I` through `I+O-1`. |
| `B` | Number of sequences participating in a decode step, not an arrival rate. |
| `TP`, `PP`, `EP`, `DP` | Tensor, pipeline, expert, and data-parallel degree. |
| `V`, `u` | Physical bytes of VRAM per GPU and fraction made available to the engine. |
| `BW`, `F_peak` | Sustained-addressable memory bandwidth ceiling and advertised dense arithmetic peak. |
| `MBU`, `MFU` | Measured fractions of those ceilings for the exact engine, kernels, shapes, and quantization. |
| `lambda`, `C` | Requests/second and concurrent requests. By Little's Law, steady-state average concurrency is arrival rate times average time in system. [src: https://queueing.dbs.ifi.lmu.de/oldpages/queueingtoolbox/queues/Networks.html, retrieved 2026-08-19] |

The calculator must retain integer bytes internally and report both decimal GB and GiB. It must not silently interpret a vendor's 80 GB as 80 GiB: 80 GB is 74.51 GiB. All ceilings (`ceil`) happen only at allocation boundaries—blocks, devices, and replicas—not midway through byte arithmetic.

## 2. Inference memory model

### 2.1 Weight residency and non-KV memory

Use, in descending preference:

1. Tensor-by-tensor physical checkpoint sizes after loading, including quantization scales, zero points, codebooks, padding, duplicated embeddings, vision towers, and router tensors.
2. A framework memory profile from the exact revision, backend, maximum batched tokens, CUDA-graph policy, and parallel layout.
3. Only as a fallback, `W = P_total × b_w` plus separately modeled metadata.

All MoE expert weights remain resident unless the serving system explicitly offloads or redistributes them; the smaller active-parameter count reduces compute, not total checkpoint memory. The PagedAttention thesis makes the same total-versus-active distinction for MoE serving. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19] GPT-OSS is a concrete warning: its 120B model card reports 116.83B total parameters, 5.13B active parameters, and a 60.8 GiB checkpoint because most MoE weights use MXFP4 while attention, routing, embeddings, and output layers do not. [src: https://deploymentsafety.openai.com/gpt-oss/evaluation, retrieved 2026-08-19]

For one replica across `N` ranks,

```text
budget_rank[r]       = V[r] × u[r]
nonKV_rank[r]        = loaded_weight_bytes[r]
                     + profiled_peak_activation_bytes[r]
                     + non_framework_bytes[r]
                     + graph_workspace_bytes[r]
                     + adapter_bytes[r]
                     + draft_or_auxiliary_model_bytes[r]
KV_budget_rank[r]    = budget_rank[r] - nonKV_rank[r]
fits                 = min_r(KV_budget_rank[r]) >= required_cache_bytes_rank[r]
```

Current vLLM exposes an automatic cache-size path, a byte-exact `kv_cache_memory_bytes` override, KV dtypes including `auto`, BF16, FP16, and FP8 variants, and separate Mamba cache controls. [src: https://docs.vllm.ai/en/latest/configuration/engine_args/, retrieved 2026-08-19] Consequently, the production-grade input is the engine's observed non-KV profile; `UNVERIFIED planning default: u=0.90` is a deliberately conservative pre-deployment screen, not a claim about safe utilization on every platform.

Weight-only quantization does not imply KV quantization or quantized activations. vLLM lists hardware-dependent quantization implementations, so the calculator must take each physical dtype independently. [src: https://docs.vllm.ai/en/latest/features/quantization/, retrieved 2026-08-19] FP8 also is not simply “half a BF16” in every format: formats use scaling metadata, while NVIDIA's NVFP4 uses FP4 values, one FP8 scale per 16-value block, and a per-tensor FP32 scale, making its one-dimensional raw payload about 4.5 bits/value before the negligible global scale. [src: https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html, retrieved 2026-08-19]

| Weight format/scheme | Payload-only fallback | Deterministic treatment |
|---|---:|---|
| FP16/BF16 | 2 bytes/value | Sum tensor storage; preserve any FP32 components. |
| FP8/INT8 | 1 byte/value | Add scales/zero points and alignment from the checkpoint; support depends on hardware/backend. [src: https://docs.vllm.ai/en/latest/features/quantization/, retrieved 2026-08-19] |
| INT4, AWQ, GPTQ | 0.5 byte/value before metadata | AWQ and GPTQ are packing/quantization schemes, not permission to assume exactly 4 bits for every tensor; sum packed weights, group scales, zero points, unquantized tensors, and padding. vLLM documents both as distinct supported implementations with hardware constraints. [src: https://docs.vllm.ai/en/latest/features/quantization/, retrieved 2026-08-19] |
| NVFP4 | About 4.5 bits/value for 1-D block scaling, before global-scale amortization | Use the exact recipe because 2-D weight scaling and padding can differ. [src: https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html, retrieved 2026-08-19] |
| MXFP4 in GPT-OSS | 4.25 bits for quantized MoE tensors | Do not apply it to attention, router, embedding, or output tensors; use the reported 60.8 GiB checkpoint for GPT-OSS-120B. [src: https://deploymentsafety.openai.com/gpt-oss/evaluation, retrieved 2026-08-19] |

### 2.2 Standard MHA, GQA, and MQA KV cache

For layer `l`, rank `r`, and physical KV element size `b_kv[l]`:

```text
local_kv_heads[l,r] = placement_rule(model, backend, TP, rank)
tokens_cached[l,s]  = retention_rule(layer_type[l], resident_tokens[s])
K_standard[r]       = sum_s sum_l 2 × local_kv_heads[l,r]
                                  × head_dim[l] × b_kv[l]
                                  × allocated_tokens[l,s]
```

For full attention, `tokens_cached=T`. For sliding-window attention of window `W`, the steady-state logical bound is `min(T,W)`; for chunked/local attention, use the backend's precise retention semantics rather than assuming that a configuration label means the same thing in every implementation. MHA has `n_kv=n_q`, GQA has `1<n_kv<n_q`, and MQA has `n_kv=1`; Hugging Face's Jamba configuration documentation states those three cases explicitly. [src: https://huggingface.co/docs/transformers/model_doc/jamba, retrieved 2026-08-19]

Configuration-field mapping is deterministic when the schema is known:

| Formula input | Common config field/fallback |
|---|---|
| `L` | `num_hidden_layers`, or count the authoritative `layer_types` list. |
| `n_q` | `num_attention_heads`. |
| `n_kv` | `num_key_value_heads`; if absent in a conventional MHA config, use `num_attention_heads`, but flag schema inference. Hugging Face's Jamba documentation explicitly defines equality as MHA, one KV head as MQA, and intermediate values as GQA. [src: https://huggingface.co/docs/transformers/model_doc/jamba, retrieved 2026-08-19] |
| `d_h` | `head_dim`; otherwise `hidden_size/num_attention_heads` only when divisibility and architecture code confirm the fallback. |
| Local retention | Ordered `layer_types`, `sliding_window`, `sliding_window_pattern`, `attention_chunk_size`, or architecture-specific fields; parse model code when the config encodes a periodic rule. |
| Physical KV bytes | Serving `kv_cache_dtype` plus backend scale/layout metadata; it is independent of weight dtype. [src: https://docs.vllm.ai/en/latest/configuration/engine_args/, retrieved 2026-08-19] |

When KV heads divide evenly over tensor parallelism, current vLLM behavior can be represented as `local_kv_heads=max(1,n_kv/TP)`. The `max(1,...)` matters: once `TP>n_kv`, KV heads replicate, so aggregate cache across ranks increases instead of continuing to shard. [src: https://github.com/vllm-project/vllm/issues/27017, retrieved 2026-08-19] A calculator must expose this placement rule because alternative backends may choose differently.

PagedAttention allocates fixed-size token blocks and limits ordinary fragmentation to the unfilled tail block rather than reserving a dense maximum-length tensor for every request. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19] For cache group `g` with block size `Q_g`, use

`allocated_tokens[g,s] = Q_g × ceil(logical_tokens[g,s] / Q_g)`.

This exact rounding supersedes a fixed “95% PagedAttention efficiency” assumption. Backend grouping can still add padding: vLLM's hybrid cache manager groups layers with different attention types, and its documented examples show padding/waste for hybrid attention and Mamba state layouts. [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19]

### 2.3 Sliding, hybrid, Gemma, Llama 4, and Mamba

For an arbitrary layer list, the logical cache is the sum, never `layer_count × one_average_layer`:

```text
K_attention[r] = sum_s sum_(l in full)  2 h_kv_local[l,r] d_h[l] b[l] T_s
               + sum_s sum_(l in local) 2 h_kv_local[l,r] d_h[l] b[l] min(T_s,W_l)
               + sum_s sum_(l in chunk) 2 h_kv_local[l,r] d_h[l] b[l] retain(T_s,C_l)
```

Gemma 3 27B uses 62 transformer layers and a 5:1 local-to-global pattern; the vLLM hybrid-cache documentation resolves that to 52 sliding-window and 10 full-attention layers. [src: https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf, retrieved 2026-08-19] [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19] Its published/mirrored configuration gives 16 KV heads, head dimension 128, and local window 1,024. [src: https://huggingface.co/callgg/gemma-3-27b-it-bf16/blob/main/config.json, retrieved 2026-08-19]

Llama 4 Scout's configuration has 48 layers, 8 KV heads, head dimension 128, and chunk size 8,192; Hugging Face's implementation constructs a repeating local/full layer list rather than one uniform attention type. [src: https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct/blob/main/config.json, retrieved 2026-08-19] [src: https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/configuration_llama4.py, retrieved 2026-08-19] NVIDIA describes Scout as 109B total parameters, 17B active parameters, and 16 experts, reinforcing that its memory and compute inputs must be separate. [src: https://developer.nvidia.com/blog/nvidia-accelerates-inference-on-meta-llama-4-scout-and-maverick/, retrieved 2026-08-19]

Mamba state is constant in generated sequence length when only the latest recurrent state is retained, but Mamba-1 and Mamba-2 have different physical shapes. Current vLLM computes the following per-rank state shapes, with divisibility/padding enforced by its helper: [src: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/mamba_utils.py, retrieved 2026-08-19]

```text
# Mamba-1, one cached recurrent state, one layer, one TP rank
conv_shape = (d_inner/TP, conv_kernel-1)
ssm_shape  = (d_inner/TP, d_state)
K_mamba1_rank = product(conv_shape)×b_conv + product(ssm_shape)×b_ssm

# Mamba-2
n_groups_padded = backend_group_padding(n_groups, TP)
conv_dim         = d_inner + 2×n_groups_padded×d_state
conv_shape       = (conv_dim/TP, conv_kernel-1+n_speculative_tokens)
ssm_shape        = (n_heads/TP, head_dim, d_state)
K_mamba2_rank    = product(conv_shape)×b_conv + product(ssm_shape)×b_ssm
```

For Mamba-2, `d_inner=n_heads×head_dim`; the B/C group components make the convolution dimension larger than `d_inner`, and speculative tokens lengthen its retained convolution state. vLLM's Nemotron-H implementation feeds `mamba_num_heads`, `mamba_head_dim`, `n_groups`, `ssm_state_size`, `conv_kernel`, TP, and speculative-token count to this exact Mamba-2 shape calculator. [src: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/nemotron_h.py, retrieved 2026-08-19] A Transformers implementation may allocate a full-width convolution buffer instead of the vLLM `kernel-1` form, so the authoritative physical input is the selected backend's returned shapes. NVIDIA's reference model code confirms that attention state grows with sequence length while Mamba convolution/SSM states have constant shapes. [src: https://huggingface.co/nvidia/Nemotron-H-4B-Base-8K/blob/main/modeling_nemotron_h.py, retrieved 2026-08-19]

Prefix caching changes the *count* of Mamba state slots. Current vLLM defines Mamba cache modes `none`, `all` (state at every block boundary), and `align` (selected scheduler-step/block-aligned states); ReplaySSM can add recent-state ring buffers. [src: https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py, retrieved 2026-08-19] Therefore physical Mamba cache is `state_slots × sum_layer(state_bytes_layer)`, after page padding—not always one state per active sequence.

Granite 4.0 hybrid configs expose an ordered `layer_types` list and fields such as `mamba_d_conv`, `mamba_d_state`, expansion, heads, and groups, so the parser can select the applicable state-shape routine. [src: https://huggingface.co/ibm-granite/granite-4.0-h-350m/raw/main/config.json, retrieved 2026-08-19] Jamba instead uses `attn_layer_period`/`attn_layer_offset` to locate attention layers, with remaining mixers parameterized by `mamba_d_state`, `mamba_d_conv`, and `mamba_expand`; its config also supplies `num_key_value_heads` for attention. [src: https://huggingface.co/docs/transformers/model_doc/jamba, retrieved 2026-08-19] Expand either encoding to an ordered layer list, then sum attention KV and backend-returned Mamba state. Hybrid cache grouping/page padding can exceed the logical sum. [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19]

### 2.4 MLA

Multi-head latent attention stores a compressed latent plus the RoPE key component rather than independent K and V tensors for every KV head. For DeepSeek-style MLA, the BF16 logical cache per token per attention layer is

`K_MLA_layer = (kv_lora_rank + qk_rope_head_dim) × b_kv`.

The current vLLM MLA backend splits the cache representation using `kv_lora_rank` and `qk_rope_head_dim`. [src: https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/mla/flashattn_mla.py, retrieved 2026-08-19] Backend layouts override the ideal formula: vLLM's cache interface reports normal MLA head size 576 for this shape and a special DeepSeek-V3.2 FP8 MLA physical layout of 656 bytes per token per layer. [src: https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py, retrieved 2026-08-19]

### 2.5 Prefix caching

Automatic prefix caching reuses already materialized KV blocks for requests with identical prefixes and can skip recomputing those prefix tokens. [src: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/, retrieved 2026-08-19] A cache-hit ratio by itself is not a memory multiplier. If `R` simultaneously active requests share exactly one resident `S`-token physical prefix and have lengths `T_i>=S`, the unrounded physical token-equivalents are

`S + sum_i(T_i-S) = sum_i T_i - (R-1)S`.

Apply block rounding to the shared and unique regions under the backend's allocator. Expected prefill work can use a hit/miss distribution, but memory needs prefix identity, reuse cardinality, eviction/residency, and block alignment. Therefore the reference calculator's `(1-prefix_hit_rate)` reduction to per-request KV is not generally valid for active-cache capacity.

### 2.6 Worked inference examples

These examples isolate weights and logical KV. They intentionally exclude profiled activations, graphs, allocator state, multimodal inputs unless stated, and runtime workspaces; add those using the rank equation above. “128K” is 131,072 tokens and “160K” is 163,840 tokens.

| Model | Sourced inputs | Derived BF16 weight approximation | Derived logical KV |
|---|---|---:|---:|
| Llama 3.1 8B | 32 layers, 8 KV heads, head dimension 128, maximum 131,072 in the mirrored engine config. [src: https://huggingface.co/philschmid/meta-llama-3.1-8b-instruct-trt-l4/blob/main/engines/config.json, retrieved 2026-08-19] | Nominal `8B×2` = 16.0 GB = 14.90 GiB. | `131,072 B/token` = 128 KiB/token; 8K = 1.00 GiB; 128K = 16.00 GiB. |
| Llama 3.3 70B | 80 layers, 8 KV heads, head dimension 128, maximum 131,072 in the published mirror. [src: https://huggingface.co/context-labs/meta-llama-Llama-3.3-70b-instruct-FP16/blob/main/config.json, retrieved 2026-08-19] | Nominal `70B×2` = 140.0 GB = 130.39 GiB. | `327,680 B/token` = 320 KiB/token; 8K = 2.50 GiB; 128K = 40.00 GiB. |
| Qwen3-32B | Model card: 32.8B parameters, 64 layers, 64 query/8 KV heads; native 32,768 and YaRN 131,072. [src: https://huggingface.co/Qwen/Qwen3-32B, retrieved 2026-08-19] Raw config: head dimension 128 and `max_position_embeddings=40960`, creating a source discrepancy. [src: https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json, retrieved 2026-08-19] For default allocation, trust the immutable config actually loaded; use 131,072 only when the operator enables the card's YaRN extension. | `32.8B×2` = 65.6 GB = 61.09 GiB. | `262,144 B/token` = 256 KiB/token; 32K = 8.00 GiB; 128K = 32.00 GiB. |
| GPT-OSS-120B | 36 layers, 8 KV heads, head dimension 64, alternating 18 full and 18 window-128 layers, max 131,072. [src: https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json, retrieved 2026-08-19] Checkpoint is 60.8 GiB and MXFP4 covers most MoE weights, not attention/router/embeddings/output. [src: https://deploymentsafety.openai.com/gpt-oss/evaluation, retrieved 2026-08-19] | Use measured 60.8 GiB, not `120B×0.5`. | BF16 KV: 8K = 0.2856 GiB; 128K = 4.5044 GiB. FP8 full-layer KV with BF16 window-layer KV: 128K = 2.2544 GiB. |
| DeepSeek-V3 / R1 | V3 config: 61 layers, `kv_lora_rank=512`, `qk_rope_head_dim=64`, 128 heads, max 163,840, FP8 checkpoint. [src: https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json, retrieved 2026-08-19] V3 card advertises 128K context, 671B main-model and 37B active parameters; the repository's 685B total includes 14B MTP parameters. [src: https://huggingface.co/deepseek-ai/DeepSeek-V3, retrieved 2026-08-19] For memory allocation, trust the immutable config actually loaded; treat 128K as the card's advertised/validated limit unless deployment testing justifies the config's larger value. R1 publishes the same relevant MLA dimensions and 61-layer structure. [src: https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/main/config.json, retrieved 2026-08-19] | Load the checkpoint's actual FP8 tensors; no scalar estimate is reliable. | BF16 logical: `70,272 B/token`, 128K = 8.5781 GiB, 160K = 10.7227 GiB. vLLM's special 656-byte/layer FP8 layout: `40,016 B/token`, 128K = 4.8848 GiB, 160K = 6.1060 GiB; that special physical layout is backend/version-specific, not automatic for every V3/R1 deployment. |
| Gemma 3 27B | Report: 25.600B non-embedding, 1.416B embedding, 417M vision parameters, 128K context, 5:1 local/global pattern. [src: https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf, retrieved 2026-08-19] Config/cache docs: 62 layers = 52 local plus 10 global, 16 KV heads, 128 head dimension, 1,024 window. [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19] [src: https://huggingface.co/callgg/gemma-3-27b-it-bf16/blob/main/config.json, retrieved 2026-08-19] | Text `27.016B×2` = 54.032 GB = 50.32 GiB; with vision `27.433B×2` = 54.866 GB = 51.10 GiB. | 8K = 1.0313 GiB; 128K = 10.4063 GiB, because only 10 layers grow across the full context. |

The model cards/configurations determine architecture, but the checkpoint manifest determines physical weight bytes. The Llama calculations deliberately use nominal 8B/70B labels; exact loaded bytes are `UNVERIFIED` until a specific accessible checkpoint revision and loader are selected.

## 3. Latency, throughput, and replica math

### 3.1 Compute and traffic lower bounds

For dense transformer prefill, a useful first-order approximation is

`F_prefill ≈ 2 × P_active × I + F_attention`,

with a causal-attention upper-shape approximation

`F_attention ≈ 4 × sum_l(n_q[l] × d_h[l] × I^2)`

for QK and AV matrix products. The `2P` term counts one multiply and one add per weight per token; it omits embeddings, norms, nonlinearities, routing, logits, padding, and implementation effects. For MoE, `P_active` must include the selected expert paths; total resident parameters still govern memory.

For one decode step with batch `B`, first-order dense compute is `2×P_active×B` plus attention. A bandwidth model must count *distinct physical bytes read*, not active parameter count alone:

```text
bytes_step = resident_weight_bytes_touched_once
           + KV_bytes_read_for_all_sequences
           + activation_and_output_bytes
           + collective_and_transfer_bytes
```

For uniform routing over `E` experts with top-`k` selection, an optional expected-union approximation is `Pr(expert touched)=1-(1-k/E)^B`, applied to each expert's bytes. This is derived under independent uniform routing and is `UNVERIFIED` for real workloads; record measured expert skew and expert-parallel communication instead.

The roofline-style step estimate is

```text
t_compute    = FLOPs_step / (F_peak × MFU)
t_memory     = bytes_step / (BW × MBU)
t_step       = max(t_compute, t_memory, t_collective)
             + scheduler_API_overhead
output_tok_s = B / t_step
user_TPOT    = t_step
```

Batching raises aggregate tokens/second by amortizing weight traffic, but a user still waits one decode step between ordinary tokens; TPOT is not `t_step/B`. The PagedAttention analysis describes prefill as parallel/compute-friendly and typical decode as memory-bound, and emphasizes batching as the way to improve arithmetic intensity. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19]

Tensor parallelism divides eligible compute and weights but introduces collectives. vLLM's architecture discussion identifies communication as a tensor-parallel cost. [src: https://vllm.ai/blog/2025-09-05-anatomy-of-vllm, retrieved 2026-08-19] Do not claim linear speedup. Preferred input is a measured per-shape collective time; fallback `UNVERIFIED planning default: TP efficiency=0.85, sensitivity 0.65–0.95`.

### 3.2 TTFT, TPOT, and batching

```text
TTFT = queue_wait + tokenize + prefill + optional_KV_transfer
     + first_sample + API/network

TPOT = decode_step_time + queue/scheduler interference attributable to the step

E2E  = TTFT + approximately (O-1) × TPOT
```

Use percentile distributions, not averages: p99 TTFT and p99 TPOT cannot generally be reconstructed by adding component p99s because their dependence is unknown. Mixed prefill/decode scheduling can improve utilization but may interfere with decode latency; the engine scheduler and batching policy are therefore part of the benchmark identity. vLLM's architecture description separates prefill, decode, continuous batching, and scheduler behavior. [src: https://vllm.ai/blog/2025-09-05-anatomy-of-vllm, retrieved 2026-08-19]

Choose the largest batch/concurrency whose measured p99 TPOT and memory remain within SLO, then report its *goodput*: tokens or requests completed while meeting the SLO. Benchmark a grid over input-length, output-length, request rate, and prefix-reuse distributions; a one-token microbenchmark is not a service-capacity result.

An official vLLM FP8-KV experiment illustrates why the backend must be measured. On H100 with Llama 3.1 8B at concurrency 1, BF16 decode time fit had slope `4.37e-5 ms/context-token` and intercept 6.44 ms, while FP8 had `2.37e-5` and 6.58 ms, crossing near 7K context. At concurrency 8 with roughly 20K input and 2K output, BF16 produced 450.3 output tok/s with median 15.18 ms ITL, while FP8 produced 517.5 tok/s with 12.93 ms. [src: https://vllm.ai/blog/2026-04-22-fp8-kvcache, retrieved 2026-08-19] These are scenario-specific validation points, not global multipliers.

The same single-request slopes provide an observed attention-traffic utilization proxy. Dividing Llama 3.1 8B's derived BF16 cache increment (`131,072 B/context-token`) by `4.37e-8 s × 3.35e12 B/s` gives 89.5%; using FP8's `65,536 B` and `2.37e-8 s` gives 82.5%. The inputs come from the cited model configuration, vLLM slope, and H100 bandwidth. [src: https://huggingface.co/philschmid/meta-llama-3.1-8b-instruct-trt-l4/blob/main/engines/config.json, retrieved 2026-08-19] [src: https://vllm.ai/blog/2026-04-22-fp8-kvcache, retrieved 2026-08-19] [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19] This is **not** whole-step MBU: the fitted slope isolates incremental attention cost at batch 1, while weight reads, fixed kernels, and scheduler time sit largely in the intercept.

### 3.3 Default realism factors

| Input | Calculator default | Status and use |
|---|---:|---|
| Engine memory fraction `u` | 0.90 | `UNVERIFIED planning default`; current vLLM default is 0.92 per instance. [src: https://docs.vllm.ai/en/latest/configuration/engine_args/, retrieved 2026-08-19] |
| Decode MBU | 0.40; sensitivity 0.25–0.65 | `UNVERIFIED planning default`; replace with measured `bytes/(time×BW)` for the exact batch/context/backend. |
| Prefill MFU | 0.40; sensitivity 0.25–0.60 | `UNVERIFIED planning default`; NVIDIA reports up to 47% MFU for large-scale H100 *training*, which is evidence that utilization is workload-specific, not an inference guarantee. [src: https://github.com/NVIDIA/Megatron-LM/blob/main/README.md?plain=1, retrieved 2026-08-19] |
| TP efficiency | 0.85; sensitivity 0.65–0.95 | `UNVERIFIED planning default`; replace with measured compute plus collective time. |
| Capacity target utilization `rho` | 0.70 | `UNVERIFIED planning default` for queueing headroom; report results at 0.60/0.70/0.80. |
| Speculative speedup | 1.00 (disabled) | Safe default. Official tests report up to 1.5× for Llama 3 70B with a draft model and 2.8× for a summarization n-gram case, but also slowdowns of 1.4× and 1.8× at high QPS. [src: https://vllm.ai/blog/2024-10-17-spec-decode, retrieved 2026-08-19] |

Every result produced from an `UNVERIFIED` default must carry that label and a sensitivity interval. It must never be mixed with a benchmarked result without provenance.

### 3.4 Speculative decoding

Let a speculative iteration propose `k` tokens, let `A` be the measured expected number of accepted tokens plus the verified next token, and let `t_draft`, `t_verify`, and `t_overhead` be measured. Then

`effective_output_tok_s = A / (t_draft + t_verify + t_overhead)`.

Acceptance depends on proposer, target, sampling settings, and workload; it is not a model-name constant. vLLM's published results show both speedups and high-QPS regressions, so the calculator accepts a measured acceptance-length distribution and never hardcodes the peak marketing number. [src: https://vllm.ai/blog/2024-10-17-spec-decode, retrieved 2026-08-19]

### 3.5 Prefill/decode disaggregation and llm-d

Disaggregation assigns compute-heavy prefill and latency-sensitive decode to independently scaled workers and transfers KV between them. The llm-d guide recommends considering it for medium/large models, long input/output shapes such as 10K/1K, and MoE, while emphasizing P:D tuning and KV-transfer cost. [src: https://github.com/llm-d/llm-d/blob/main/guides/pd-disaggregation/README.md, retrieved 2026-08-19]

For measured SLO-qualified capacities `Q_p` input tok/s per prefill replica and `Q_d` output tok/s per decode replica:

```text
R_p = ceil(lambda × E[I] / (Q_p × rho))
R_d = ceil(lambda × E[O] / (Q_d × rho))
```

Then verify that `lambda × E[KV_bytes/request]` fits transfer-link capacity and that transfer latency fits TTFT. Use distributional simulation/load testing when lengths are correlated. llm-d reports model/hardware/workload-specific gains including up to 70% on one GPT-OSS B200 disaggregated setup and 10–30% in cited AMD experiments; these are evidence to benchmark, not calculator constants. [src: https://github.com/llm-d/llm-d, retrieved 2026-08-19]

DistServe's controlled experiments found 2.0–4.6× more requests under its SLO conditions than the compared vLLM baseline, but the result depends on the paper's models, clusters, length distributions, and SLOs. [src: https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf, retrieved 2026-08-19] Consequently `UNVERIFIED planning default: P/D speedup=1.0` until the target deployment is measured.

### 3.6 Replica calculation

Concurrency alone is insufficient; it lacks arrival rate and service time. For a measured monolithic-replica operating point with input capacity `Q_in`, output capacity `Q_out`, resident sequence capacity `C_mem`, and target utilization `rho`:

```text
R_rate_in  = ceil(lambda × E[I] / (Q_in  × rho))
R_rate_out = ceil(lambda × E[O] / (Q_out × rho))
R_memory   = ceil(C_target / C_mem)
R_service  = max(R_rate_in, R_rate_out, R_memory)
R_total    = R_service + optional_failure_spares
```

`Q_in` and `Q_out` must be jointly measured at the same operating point; independently measured maxima can be mutually unattainable. `optional_failure_spares` is an explicit availability policy, not hidden “overhead.” Validate the chosen count with an arrival trace or stochastic load at p50/p95/p99 lengths, burstiness, prefix locality, and the requested latency percentile.

## 4. Use-case SLO starting points

These are overrideable design targets, not universal industry standards. DistServe's workload table uses TTFT/TPOT targets of 0.25/0.10 seconds for an OPT-13B chatbot, 2.5/0.15 for OPT-66B chatbot, 4.0/0.20 for OPT-175B chatbot, 0.125/0.20 for OPT-66B code completion, and 15/0.15 for summarization. [src: https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf, retrieved 2026-08-19] The PagedAttention analysis describes sub-1–2-second chat TTFT, roughly 500 ms voice response, and around 200 ms human-readable TPOT while noting that code and agents can benefit from faster generation. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19]

| Use case | Recommended default service objective | Evidence/status |
|---|---|---|
| Interactive general chat | p99 TTFT <= 1.5 s; p99 TPOT <= 100 ms | Recommended synthesis of the cited chat ranges; not a universal standard. [src: https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf, retrieved 2026-08-19] [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19] |
| Inline code completion | p99 TTFT <= 125 ms; p99 TPOT <= 200 ms; separately cap total completion time | Directly uses the DistServe code-completion pair as a starting point; validate editor/network overhead separately. [src: https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf, retrieved 2026-08-19] |
| Coding chat/explanation | p99 TTFT <= 1.0 s; p99 TPOT <= 75 ms | `UNVERIFIED planning default`, intentionally between chat and interactive code needs; no portable numerical standard was found. |
| Agentic/tool loop | p99 TTFT <= 1.0 s and p99 TPOT <= 50 ms per model call; also report p99 critical-path task time | `UNVERIFIED planning default`; repeated calls compound latency, but no portable numeric standard was found. |
| Long-document summarization | p99 TTFT <= 15 s; p99 TPOT <= 150 ms | Direct starting point from DistServe's summarization workload. [src: https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf, retrieved 2026-08-19] |
| Offline batch | Deadline, minimum goodput, cost/job, and completion percentile; TTFT/TPOT disabled | Batch jobs tolerate delayed individual responses; `UNVERIFIED planning default: rho=0.85` only when deadline tests show sufficient burst margin. |

The UI must ask whether the percentile applies at the engine boundary or end-to-end. It must not compare an engine-only benchmark against an end-user SLO without accounting for routing, tokenization, network, and application work.

## 5. Fine-tuning memory and time

### 5.1 Full fine-tuning and sharding

For mixed-precision Adam with BF16/FP16 model weights, FP32 master weights, FP32 gradients, and two FP32 optimizer moments, a widely used first-order persistent-state budget is

`2P + 4P + 4P + 8P = 18P bytes`.

Hugging Face's memory anatomy documents 6 bytes/parameter for mixed-precision model copies, 8 for AdamW optimizer state, and 4 for FP32 gradients, while noting activation and temporary memory are additional. [src: https://huggingface.co/docs/transformers/model_memory_anatomy, retrieved 2026-08-19]

Pure FP32 Adam without a separate master copy is `4P` weights + `4P` gradients + `8P` moments = `16P` bytes; mixed precision is larger in this accounting because it retains both the low-precision working weights and FP32 master weights. [src: https://huggingface.co/docs/transformers/model_memory_anatomy, retrieved 2026-08-19]

Idealized per-rank persistent state for `N` data-parallel ranks is:

| Method | Persistent bytes/rank | What is partitioned |
|---|---:|---|
| DDP | `18P` | Nothing |
| ZeRO-1 | `6P + 12P/N` | Optimizer state |
| ZeRO-2 | `2P + 16P/N` | Optimizer state and gradients |
| ZeRO-3 / FSDP FULL_SHARD | `18P/N` | Weights, gradients, optimizer state |

DeepSpeed defines ZeRO stages 1/2/3 as optimizer-state, optimizer-plus-gradient, and optimizer-plus-gradient-plus-parameter partitioning. [src: https://www.deepspeed.ai/tutorials/zero/, retrieved 2026-08-19] PyTorch FSDP `FULL_SHARD` likewise shards parameters, gradients, and optimizer states, but all-gathers parameters around computation, so transient all-gather buffers and the largest wrapped module must still fit. [src: https://docs.pytorch.org/docs/stable/fsdp.html, retrieved 2026-08-19]

The actual peak is

```text
peak_rank = persistent_state_rank
          + saved_activations_rank
          + temporary_backward_buffers
          + largest_allgather_or_reduce_bucket
          + communication_buffers
          + allocator_and_runtime_memory
```

Minimum GPUs are the smallest supported topology and integer `N` for which *every rank's peak* is below `V×u`; dividing aggregate bytes by aggregate VRAM is only a lower bound.

### 5.2 Activation memory and checkpointing

A published pre-FlashAttention transformer estimate for stored BF16 activations is

`A_no_ckpt ≈ L × s × b × h × (34 + 5 × a × s/h) bytes`,

where `a` is attention heads. [src: https://proceedings.mlsys.org/paper_files/paper/2023/file/80083951326cf5b35e5100260d64ed81-Paper-mlsys2023.pdf, retrieved 2026-08-19] FlashAttention avoids materializing the full attention matrix, so that older expression can substantially overstate a modern fused implementation. [src: https://arxiv.org/abs/2205.14135, retrieved 2026-08-19]

For full block recomputation, use `A_checkpoint_floor ≈ 2×s×b×h×L` bytes as an `UNVERIFIED analytic lower-bound approximation`; it captures one BF16 hidden-state checkpoint per layer but omits embeddings, masks, RNG state, loss/logits, pipeline stages, and temporary kernels. Exact activation memory must be measured for the chosen model implementation, packing, microbatch, sequence parallelism, and checkpoint granularity.

### 5.3 LoRA and QLoRA

For each adapted linear layer with input `d_in`, output `d_out`, and rank `r`, LoRA adds

`A_layer = r(d_in+d_out)` trainable parameters.

LoRA freezes the base and trains two low-rank matrices per adapted weight. [src: https://huggingface.co/docs/peft/main/en/conceptual_guides/lora, retrieved 2026-08-19] With the same 18-byte Adam mixed-precision accounting for adapters:

```text
LoRA_peak  ≈ physical_base_checkpoint + 18A + activations + temporaries
QLoRA_peak ≈ quantized_base_checkpoint + 18A + activations + temporaries
```

The QLoRA paper's NF4 plus double-quantization arithmetic is `4 + 0.127 = 4.127 bits/base parameter` as a raw first-order estimate, and it reports fine-tuning a 65B model on one 48 GB GPU. [src: https://arxiv.org/html/2305.14314v1, retrieved 2026-08-19] Real base storage can differ because embeddings, output heads, padding, metadata, and particular kernels may not use the same format; exact checkpoint tensors supersede `4.127P/8`.

### 5.4 Worked 8B and 70B training examples

Assumptions for arithmetic only: nominal Llama-like 8B (`L=32,h=4096,a=32,intermediate=14336`) and 70B (`L=80,h=8192,a=64,intermediate=28672`), sequence 4,096, microbatch 1, BF16 checkpointed hidden-state floor, Adam mixed precision, and LoRA rank 16 on q/k/v/o plus gate/up/down. Llama architecture values for the 8B and 70B layer/head dimensions come from the cited configs; intermediate sizes are also configuration values. [src: https://huggingface.co/philschmid/meta-llama-3.1-8b-instruct-trt-l4/blob/main/engines/config.json, retrieved 2026-08-19] [src: https://huggingface.co/context-labs/meta-llama-Llama-3.3-70b-instruct-FP16/blob/main/config.json, retrieved 2026-08-19] Multi-GPU LoRA rows assume ideal even sharding of base and adapter persistent state while the activation floor is replicated per rank; they are lower bounds, not DDP layouts.

| Case | Derived memory before temporary/collective/runtime buffers | Analytic minimum on H100 80 GB at `u=0.90` |
|---|---:|---:|
| 8B full, ZeRO-3/FSDP ideal partition | Aggregate state `18×8B=144.0 GB`; checkpoint floor 1.074 GB **per rank** | Smallest `N` satisfying `144/N + 1.074 <= 72 GB` is 3; **3 is only a lower bound**, because per-rank all-gathers and temporary peaks are omitted. |
| 70B full, ZeRO-3/FSDP ideal partition | Aggregate state `18×70B=1,260 GB`; checkpoint floor 5.369 GB **per rank** | Smallest `N` satisfying `1260/N + 5.369 <= 72 GB` is 19; at 18 ranks the modeled peak is 75.369 GB/rank. **19 is only a lower bound** for the same reason. |
| 8B LoRA r16 | `A=41,943,040`; adapter state 0.755 GB; BF16 base 16.0 GB; checkpoint floor 1.074 GB; total 17.829 GB | 1 analytic GPU. |
| 70B LoRA r16 | `A=207,093,760`; adapter state 3.728 GB; BF16 base 140.0 GB; checkpoint floor 5.369 GB; total 149.096 GB | 3 analytic GPUs; sharding/layout and transient peaks decide feasibility. |
| 8B QLoRA r16 | 4.127-bit base 4.127 GB + 0.755 GB adapter state + 1.074 GB checkpoint floor = 5.956 GB | 1 analytic GPU. |
| 70B QLoRA r16 | 4.127-bit base 36.111 GB + 3.728 GB adapter state + 5.369 GB checkpoint floor = 45.208 GB | 1 analytic GPU; the QLoRA paper's 65B/48GB result is a useful nearby validation, not proof for this exact model. [src: https://arxiv.org/html/2305.14314v1, retrieved 2026-08-19] |

For perspective, the older no-checkpoint activation expression gives 97 GiB for the 8B shape and 485 GiB for the 70B shape at microbatch 1 and sequence 4,096. These are derived upper-shape estimates, not predictions for FlashAttention kernels. [src: https://proceedings.mlsys.org/paper_files/paper/2023/file/80083951326cf5b35e5100260d64ed81-Paper-mlsys2023.pdf, retrieved 2026-08-19] [src: https://arxiv.org/abs/2205.14135, retrieved 2026-08-19]

### 5.5 Training time

For full dense training, use `F_token≈6P` FLOPs/token as an `UNVERIFIED first-order planning approximation`; for LoRA/QLoRA, `F_token≈4P` is an `UNVERIFIED approximation` for frozen-weight forward plus input-gradient work and excludes adapter operations, dequantization, attention scaling, recomputation, and communication. Then

```text
training_tokens = examples × epochs × mean_nonpadding_tokens
time_seconds = training_tokens × F_token
             / (N × F_peak × measured_MFU × measured_parallel_efficiency)
```

Illustration only: on dense-BF16 H100 peak 989.5 TFLOP/s derived from NVIDIA's sparse/dense table, 30M tokens for 8B full tuning on 3 GPUs at `UNVERIFIED MFU=0.30` and `UNVERIFIED efficiency=0.85` yields 15,770 tok/s and 0.53 compute-hours elapsed; 70B on 19 GPUs at 0.30 and 0.75 yields 10,072 tok/s and 0.83 hours. A 70B QLoRA estimate on one GPU at `UNVERIFIED MFU=0.15`, efficiency 1, and `4P` yields 530 tok/s and 15.72 hours. These are compute-only lower-bound scenarios, not job-duration promises. [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19]

## 6. Embeddings and rerankers

Embedding fit uses `weight_bytes + batch×sequence-dependent activations + runtime`; throughput must be benchmarked in documents/s at the target length distribution and batch. IBM reports, for one H100 with batch 1,024 and sequence length 512, 1,828 documents/s for its 311M multilingual embedding model and 2,534 documents/s for its 97M model. [src: https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2, retrieved 2026-08-19] Those points are useful anchors only for the specified hardware, batch, length, implementation, and models.

CPU can be entirely sufficient when measured capacity satisfies the latency and rate objective. A Hugging Face benchmark on an i7-13700K and RTX 3090 shows model-dependent CPU/GPU rates ranging from tens of documents/s for large learned encoders to much higher rates for small/static embeddings, demonstrating that “embeddings require GPU” is not a valid categorical rule. [src: https://huggingface.co/blog/static-embeddings, retrieved 2026-08-19] Text Embeddings Inference publishes CPU and NVIDIA images and supports sequence-classification rerankers, so the deployment target is an explicit input rather than an assumption. [src: https://github.com/huggingface/text-embeddings-inference, retrieved 2026-08-19]

| Embedding benchmark model | CPU documents/s | RTX 3090 documents/s | Scope |
|---|---:|---:|---|
| `thenlper/gte-large` | 56.01 | 965.95 | Hugging Face benchmark with per-model optimized batch size on i7-13700K/RTX 3090. [src: https://huggingface.co/blog/static-embeddings, retrieved 2026-08-19] |
| `BAAI/bge-large-en-v1.5` | 80.94 | 1,315.00 | Same benchmark/hardware; do not transfer the value to other token lengths. [src: https://huggingface.co/blog/static-embeddings, retrieved 2026-08-19] |
| `sentence-transformers/all-MiniLM-L6-v2` | 1,739.00 | 16,942.00 | Same benchmark/hardware; illustrates model-size sensitivity. [src: https://huggingface.co/blog/static-embeddings, retrieved 2026-08-19] |

For embedding rate `lambda_d` documents/s and measured SLO-qualified capacity `Q_d` documents/s/replica,

`R_embed = ceil(lambda_d/(Q_d×rho))`.

For a cross-encoder reranker with `K` candidates/query, request rate `lambda_q`, and measured `Q_pair` query-document pairs/s,

`R_rerank = ceil(lambda_q×K/(Q_pair×rho))`.

No portable primary-source CPU/GPU reranker break-even was found: `UNVERIFIED`. The calculator must benchmark combined query-document token lengths, candidate count, dynamic batching wait, p99 latency, and pairs/s; recommend GPU only when CPU fails that measured objective or GPU total cost is lower.

## 7. Deterministic calculator specification

### 7.1 Required inputs

**Model and provenance**

- Checkpoint URI, immutable revision/hash, retrieval date, loader/backend/version, architecture family, and trust status.
- Exact physical tensor bytes by component; total and active parameter counts retained separately.
- Ordered layer list: full, sliding-window, chunked/local, MLA, Mamba/SSM, cross-attention, or other.
- Per attention layer: query heads, KV heads, head dimension, window/chunk size, cache dtype and metadata/layout bytes.
- MLA: KV LoRA rank, RoPE key dimension, value dimension if backend requires it, and backend physical layout.
- Mamba: Mamba-1 versus Mamba-2, inner dimension or heads/head dimension, groups, convolution width, state dimension, speculative-token count, cache mode/state-slot count, state/conv dtypes, TP padding, ReplaySSM buffers, and backend page padding.
- Maximum supported context from both model and serving override. When sources conflict, display both and require an operator choice; Qwen3-32B's card/config discrepancy above is an example.

**Checkpoint/runtime**

- Weight dtype/quantization per component, scale/metadata/padding, tied-weight handling, adapters, vision/audio towers, draft model, and offload.
- Engine memory fraction or byte-exact KV pool, block size/cache groups, CUDA graph policy, maximum batched tokens/sequences, and observed memory-profile components.
- TP/PP/EP/DP layout and explicit mappings for KV heads, experts, embeddings, and pipeline layers.

**Hardware**

- GPU model/count, decimal VRAM bytes, bandwidth, dense compute by active dtype, interconnect bandwidth/topology, CPU RAM/bandwidth, and network/NIC for distributed KV transfer.
- Measured MFU, MBU, collective times, scheduler/API overhead, or explicitly labeled `UNVERIFIED` planning defaults and ranges.

**Workload/SLO**

- Request-rate time series or distribution, concurrency target, input/output-length joint distribution, arrival burstiness, percentile SLOs, and engine-versus-end-to-end boundary.
- Prefix identities, lengths, reuse cardinality, interarrival/residency/eviction behavior—not only a cache-hit percent.
- Sampling and speculative configuration plus measured acceptance-length distribution.
- Batching/continuous-scheduling policy and, for disaggregation, P:D layout, measured capacities, KV transfer bytes and link behavior.

**Fine-tuning and vector workloads**

- Training method, optimizer/state dtypes, sharding, sequence length, packing, microbatch, accumulation, checkpoint policy, adapted modules/ranks, dataset token count/epochs, measured MFU/efficiency.
- Embedding documents/s, token-length distribution and batch-delay SLO; reranker queries/s, candidates/query, pair-length distribution and measured pairs/s.

### 7.2 Computation order

```text
1. Resolve immutable model/config/checkpoint provenance; surface conflicts.
2. Sum physical loaded weight and auxiliary bytes per rank from placement maps.
3. Build a per-layer cache descriptor.
4. For each sequence/scenario:
   a. apply full/window/chunk retention;
   b. apply prefix physical sharing;
   c. round allocations by the backend's cache groups and block sizes;
   d. add MLA or fixed per-sequence Mamba states;
   e. apply rank placement/replication.
5. Add measured peak activation, graph, runtime, adapter, draft, and reserve bytes.
6. Reject layouts where any rank exceeds its byte budget; report the limiting rank.
7. At every feasible batch/concurrency point, calculate analytic roofline bounds and
   attach measured TTFT/TPOT/goodput when available.
8. Select only points meeting the requested percentile SLO.
9. Compute rate, memory, and availability replica counts; use the maximum.
10. For P/D, calculate prefill and decode replicas separately and validate KV transfer.
11. Emit sensitivity for every UNVERIFIED factor; never collapse it to one precise answer.
```

### 7.3 Outputs

- Fit/no-fit by rank with weights, logical cache, physical cache, activations, graphs/runtime, auxiliary models, adapters, and remaining bytes.
- Logical and physical cache bytes/token/layer and per sequence; block/padding loss; TP replication factor; shared-prefix savings with reuse assumptions.
- Maximum sequences for specified length mixtures—not merely “users at max context.”
- Candidate TP/PP/EP and replica layouts, total GPU/CPU/NIC counts, and limiting resource.
- Analytic lower bounds and measured p50/p95/p99 TTFT, TPOT, end-to-end latency, input/output tok/s, request/s, and SLO goodput.
- Training per-rank peak breakdown, analytic minimum GPUs, recommended tested topology, tokens/s, and time range.
- Embedding documents/s and reranking pairs/s, replica count, latency, and CPU-versus-GPU comparison.
- Provenance for every external input plus `VERIFIED`, `DERIVED`, or `UNVERIFIED` status and a warning list.

### 7.4 Reference equations

```text
# Standard attention, one rank
KV_std = sum_sequences sum_attention_layers
         2 × kv_heads_local × head_dim × physical_bytes_per_KV_element
           × block_round(retained_tokens)

# MLA, one rank when backend uses the logical compressed form
KV_MLA = sum_sequences sum_MLA_layers
         (kv_lora_rank + qk_rope_head_dim) × bytes × block_round(tokens)

# Mamba physical state, using backend-returned per-rank shapes
State = state_slots × sum_Mamba_layers sum_state_tensors
        product(state_shape[layer,tensor,rank]) × dtype_bytes[layer,tensor]

# Replica memory
Free_for_cache_rank = VRAM_bytes×u - all_noncache_peak_bytes_rank
fits = required_physical_cache_rank <= Free_for_cache_rank, for every rank

# Latency/throughput bound
t_step = max(FLOPs/(F_peak×MFU), bytes/(BW×MBU), collective_time) + overhead
output_tok_s = batch/t_step

# Monolithic replicas
R = max(ceil(lambda E[I]/(Q_in rho)),
        ceil(lambda E[O]/(Q_out rho)),
        ceil(C_target/C_memory)) + failure_spares

# Training
peak_rank = sharded_persistent_state + activations + temporaries + collectives
time = training_tokens×FLOPs_per_token/(N×F_peak×MFU×parallel_efficiency)
```

These equations restate the sourced standard/MLA/Mamba cache layouts, vLLM memory controls, bandwidth/compute model, and training-state accounting developed above. [src: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-192.pdf, retrieved 2026-08-19] [src: https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py, retrieved 2026-08-19] [src: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/mamba_utils.py, retrieved 2026-08-19] [src: https://docs.vllm.ai/en/latest/configuration/engine_args/, retrieved 2026-08-19] [src: https://huggingface.co/docs/transformers/model_memory_anatomy, retrieved 2026-08-19]

## 8. Differences from `gpu-calc`

The reference implementation estimates weights with scalar bytes/parameter (`2` for FP16, `1` for FP8, `0.5` for INT4), subtracts an 8%-of-VRAM overhead with a 0.5 GB minimum, computes standard KV from KV heads/head dimension/layers/context, applies 0.95 PagedAttention or 0.85 naive cache efficiency, reduces request KV by `(1-prefix_hit_rate)`, adds a 1.20 replica headroom multiplier, applies a continuous-batching throughput cap, and searches TP candidates `{1,2,4,8}` for the smallest GPU count. [src: https://raw.githubusercontent.com/nb-qbits/gpu-calc/main/gpu-calc-final.html, retrieved 2026-08-19] Its repository identifies the tool and deployment files. [src: https://github.com/nb-qbits/gpu-calc, retrieved 2026-08-19]

The proposed calculator intentionally differs as follows:

| Area | Reference behavior | Required behavior here |
|---|---|---|
| Architecture | One standard-attention KV scalar | Ordered layer sum supporting MHA/GQA/MQA, MLA, sliding/chunked/full hybrids, Gemma, GPT-OSS, Llama 4, and Mamba state. |
| TP | Weight pool divided across TP | Explicit per-rank KV placement, including replication when TP exceeds KV heads. [src: https://github.com/vllm-project/vllm/issues/27017, retrieved 2026-08-19] |
| Weights | `parameter_count × precision` | Exact loaded tensor bytes by component; total versus active MoE parameters separated. |
| Runtime memory | Percentage overhead | Engine-profiled peak activations, non-framework allocation, graph/workspace, and auxiliary models; percentage only as `UNVERIFIED` fallback. |
| Allocation | Fixed 0.95 efficiency | Exact cache-group/block rounding plus documented backend padding. [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19] |
| Prefix | Hit rate reduces every request's KV | Physical block sharing from prefix identity/cardinality/residency; hit rate used for expected compute only. [src: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/, retrieved 2026-08-19] |
| Quantization | Scalar bits/weight or KV | Per-component physical format with scales, metadata, padding, kernel/backend support. |
| Capacity | Fit/concurrent users, throughput cap, and fixed 1.20 headroom | Fit plus jointly measured SLO-qualified input/output throughput, arrival process, length distributions, explicit queue-utilization target, and availability spares. |
| Parallel search | TP only in `{1,2,4,8}` | Enumerate hardware/topology-supported TP/PP/EP layouts, reject any rank that does not fit, then benchmark collective and pipeline costs. |
| Optimizations | Static multipliers | Speculation and llm-d/P-D default to 1× until scenario measurements exist. |
| Provenance | UI presets | Immutable model/checkpoint/backend/hardware source and retrieval date attached to every input. |

The reference implementation remains useful as a fast, explainable standard-attention screening tool. It should not be used as the final authority for hybrid caches, MLA, Mamba, physical prefix sharing, TP KV replication, quantized checkpoint layout, or production SLO capacity.

## Confidence & gaps

**High confidence:** standard KV algebra; layer-wise full/local cache summation; the worked arithmetic; checkpoint-versus-active MoE distinction; ZeRO/FSDP persistent-state equations; block rounding; the need to size from the limiting rank. These are direct algebra over cited configuration or documented system behavior.

**Medium confidence:** MLA logical layout and the cited current vLLM physical FP8 layout. Backend code is authoritative for that revision but can change, so the calculator must bind calculations to a commit/version rather than the floating `main` branch. [src: https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py, retrieved 2026-08-19]

**Medium confidence:** the Gemma, GPT-OSS, Llama 4, and Mamba logical formulas. Their architecture inputs are sourced, but exact serving allocation depends on backend grouping, padding, cache dtype, and kernel revision. The vLLM hybrid cache documentation explicitly shows such implementation-dependent padding. [src: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/, retrieved 2026-08-19]

**UNVERIFIED:** universal MFU, MBU, TP efficiency, queueing utilization, coding-chat SLO, agentic SLO, batch utilization, training MFU/parallel efficiency, LoRA/QLoRA temporary peaks, reranker CPU/GPU crossover, and any default speculative or P/D speedup. The report provides labeled sensitivity defaults only; production values require benchmark traces from the target hardware, engine, model revision, quantization, topology, and workload.

**UNVERIFIED:** exact loaded bytes for the nominal Llama examples and any mirrored configuration whose upstream gated checkpoint was not directly inspected. Bind a production calculation to an accessible immutable checkpoint manifest and compare the engine's actual allocation telemetry.

**Known source discrepancy:** Qwen3-32B's raw config reports maximum position embeddings 40,960 while its model card describes native 32,768 and YaRN 131,072. [src: https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json, retrieved 2026-08-19] [src: https://huggingface.co/Qwen/Qwen3-32B, retrieved 2026-08-19] The calculator must never silently choose among such values.

**Validation gate:** before procurement or an SLO commitment, run memory profiling and load tests across the joint input/output-length distribution, burst arrivals, prefix locality, batch policy, and requested percentiles. Report measured-versus-modeled error for fit, TTFT, TPOT, and goodput; until then, all throughput and replica outputs based on realism defaults remain `UNVERIFIED`.
