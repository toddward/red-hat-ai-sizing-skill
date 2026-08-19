# Brief 02 — Inference & fine-tuning sizing mathematics (for a deterministic calculator)

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/02-sizing-math.md

## Goal
Specify, with sources and worked examples, the formulas a Python script will implement to size GPUs
for LLM inference and fine-tuning. The reference implementation we are matching is gpu-calc
(https://nb-qbits.github.io/gpu-calc/). Its core inference model (read from its JS) is:
  weights_GB = params_B * bytes_per_param (fp16=2, fp8=1, int4=0.5)
  overhead_GB = 8% of per-GPU VRAM (min 0.5 GB)
  KV_bytes_per_token = 2 * layers * kv_heads * head_dim * kv_bytes (fp16=2, fp8/int8=1)
  KV_per_user_GB = KV_bytes_per_token * context_tokens / 1e9
  KV_pool_GB = (VRAM*TP - weights - overhead) * 0.95 (vLLM) or 0.85 (naive)
  users_per_replica = floor(KV_pool / KV_per_user)   [then a continuous-batching throughput cap]
  replicas = ceil(peak_concurrent_users * 1.20 / users_per_replica);  GPUs = replicas * TP
  TP auto-selection: smallest TP in {1,2,4,8} where weights/TP + overhead < 0.95 * VRAM
Validate, correct, and extend this. Flag where it is wrong or too simplistic.

## Deliverables
1. **Memory model for inference**, fully specified: weights (dense and MoE — total vs active params,
   what must be resident), KV cache for MHA / GQA / MQA / MLA (DeepSeek-V3/R1 style: compressed KV
   dimension) / sliding-window and hybrid local-global attention (Gemma 3, gpt-oss, Llama 4) / hybrid
   Mamba-transformer (e.g. Nemotron-H, Granite 4 hybrids, Jamba) — give the formula per architecture and
   show which config.json fields feed it (num_hidden_layers, num_key_value_heads, head_dim or
   hidden_size/num_attention_heads, sliding_window, layer_types, kv_lora_rank, etc.). Activation /
   CUDA-graph / framework overhead in vLLM and what gpu_memory_utilization means. Quantisation
   effects on weights (FP8, INT8, INT4/AWQ/GPTQ/NVFP4/MXFP4) and on KV cache (FP8 KV). Prefix caching
   and its effect on effective KV need. Worked examples: Llama-3.1-8B, Llama-3.3-70B, Qwen3-32B,
   gpt-oss-120b, DeepSeek-V3/R1, a Gemma 3 model — with the numbers.
2. **Throughput / latency model for inference**: decode is memory-bandwidth bound — tokens/s per
   replica as a function of HBM bandwidth, bytes of weights read per step, batch size; prefill is
   compute bound — prefill tokens/s as a function of TFLOPS and params (≈2*params FLOPs/token);
   TTFT and TPOT estimation; how continuous batching converts this into concurrent-user capacity;
   how to convert "peak concurrent users" + "tokens per request" + "latency SLO" into required
   replicas; MFU/MBU realism factors actually observed in vLLM benchmarks (cite them); effect of TP
   on per-GPU efficiency; speculative decoding; llm-d / disaggregated prefill-decode and when it helps.
   Give a recommended, sourced set of default realism factors (e.g. achievable % of peak bandwidth,
   % of peak TFLOPS) with the evidence.
3. **Use-case → SLO defaults** the calculator can assume when the user does not know: TTFT and TPOT
   (or tokens/s/user) targets for interactive chat, code completion (very tight TTFT), coding-assistant
   chat, agentic tool loops (long prompts, many turns, high prefill:decode ratio), batch/offline.
   Cite where these targets come from.
4. **Fine-tuning memory & throughput model**: full fine-tuning (weights + grads + Adam states + master
   weights: give the bytes/param for FP32/BF16 mixed precision, e.g. ~16-18 bytes/param), activation
   memory as a function of seq_len/batch/hidden/layers with and without gradient checkpointing,
   LoRA and QLoRA (base weights frozen/quantised + adapter + optimiser on adapters only), FSDP /
   DeepSpeed ZeRO stages sharding effect, minimum GPU count to fit a given model at each method,
   and a throughput/time estimate (tokens/s per GPU, hours for N tokens × epochs) with realistic MFU.
   Worked examples for 8B and 70B models at full FT / LoRA / QLoRA.
5. **Embedding / reranker sizing** (short): memory and throughput for typical embedding models
   (e.g. bge, e5, gte, nomic, Granite embedding) — sequences/s per GPU, when CPU is enough.
6. **Spec for the calculator**: list every input (with defaults), every output, and the equations in
   order, so a developer can implement it directly. Include a table of the default constants you
   recommend and the source for each. Note where gpu-calc's choices differ from yours.
