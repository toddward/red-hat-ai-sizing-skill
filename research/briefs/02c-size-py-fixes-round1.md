# size.py — review findings, round 1 (orchestrator review of end-to-end runs)

Keep the CLI and JSON field names stable (add fields, don't rename). Keep tests green; add tests for each fix.

## A. Prefill SLO model is wrong (treats all in-flight users as prefilling simultaneously) → 24 replicas / 48 GPUs for 60 users of Llama-70B FP8 on H100
Replace with the steady-state rate model from YOUR report §3.6:
- Operating point per replica at batch b: per-user decode tps(b), TTFT_one = E_in_eff / prefill_tok_s.
- Residence time W(b) = TTFT_one + OSL / tps(b).
- Arrival rate for C in-flight requests: λ = C / W.
- Prefill busy fraction ρ_p(b) = λ × E_in_eff / prefill_tok_s. Capacity condition ρ_p ≤ ρ_target (default 0.70, CLI `--target-util`).
- users_per_replica_prefill = max b such that ρ_p(b) ≤ ρ_target, i.e. b ≤ ρ_target × prefill_tok_s × W(b) / E_in_eff (iterate a few fixed-point rounds; deterministic).
- Modeled TTFT at load = TTFT_one × (1 + ρ_p/(2(1−ρ_p))) (M/D/1 waiting approximation) — check ≤ TTFT SLO; if not, lower b until it is.
- Prefill and decode share the GPU (chunked prefill): inflate decode step time by 1/(1−ρ_p) when computing per-user tps(b). Document this coupling in the explain trace.

## B. Decode step reads KV at MAX context for every request → pessimistic
Use the average active context for the bandwidth term: avg_ctx = ISL + OSL/2 (CLI override `--avg-context`), via kv_cache_bytes_for_context(model, avg_ctx). Keep max `--context` for memory capacity (users_per_replica_memory). Report both in the output.

## C. Decode model should be a roofline, and MBU default is too pessimistic at low batch
step_s(b) = max( bytes_step / (aggregate_BW × MBU), flops_step / (aggregate_dense_TFLOPS × MFU_decode) ) with flops_step = 2 × P_active × b (+ attention 2×b×avg_ctx×layers_attn×heads×head_dim×2 — include, it matters at long context). Defaults: decode MBU 0.50 (sensitivity 0.35/0.50/0.65), MFU_decode 0.40. Emit a `sensitivity` block with users_per_replica/replicas/GPUs at MBU 0.35 and 0.65 so reports can quote a range. State plainly in the trace that MBU/MFU are UNVERIFIED planning defaults.
Also: when even batch 1 misses `--tok-s-per-user`, do not return 0 users silently — report `single_stream_tok_s_per_user` and a clear `slo_unattainable_reason`; still compute the memory/throughput answer without the tps constraint and mark it.

## D. finetune returns "unavailable" for an 8B LoRA on H100 because activations are modelled pre-FlashAttention without checkpointing (130 GB/GPU)
- Default activation model = FlashAttention (linear in seq, no seq² attention matrix). Keep the pre-Flash formula only behind `--no-flash-attention`.
- `--grad-checkpointing` default ON for full FT and LoRA; report both with/without.
- `--micro-batch` default 1; if the per-GPU budget is still exceeded, reduce seq-per-step assumptions and say so rather than returning unavailable.
- Always return minimum_gpus, recommended_gpus (power of two ≥ minimum, and ≥2 for >13B full FT), memory_gb_per_gpu_at_minimum, estimated_wall_clock_hours (tokens × epochs / (N × tok/s/GPU)), and for QLoRA the 4-bit base size. Add a `fits_single_gpu` boolean.
- Use the report's worked examples (8B and 70B full/LoRA/QLoRA) as test expectations (order-of-magnitude asserts).

## E. Small things
- inference: add `--avg-context`, `--target-util`; add `sensitivity` block; add `recommended_vllm_args` (e.g. `--max-model-len`, `--tensor-parallel-size`, `--gpu-memory-utilization`, `--kv-cache-dtype fp8` when kv fp8, `--enable-prefix-caching`, `--max-num-seqs` = users_per_replica_slo×1.2 rounded) to make the output directly deployable.
- `--format md` for `inference` should render a compact table of the headline numbers (weights, KV/request, users/replica memory vs SLO, binding constraint, replicas, GPUs, nodes, tok/s/user, TTFT) per GPU in `--compare-gpus`, plus the explain lines — not the flattened dotted-key dump (keep the dump for `text`).
- `cost`: when reserved monthly > on-demand monthly because reserved bills 24/7, print a one-line note saying so.
- Silence the missing gpu-catalog.json warning once references/gpu-catalog.json exists (it is being written now; re-run to confirm it loads and keys match).
After fixing, re-run the two scenarios below and paste their headline numbers in your reply, plus the test result line:
1) inference --model meta-llama/Llama-3.3-70B-Instruct --gpu H100-80GB --compare-gpus H100-80GB,H200-141GB --concurrent 60 --input-tokens 6000 --output-tokens 500 --context 16384 --weight-precision fp8 --ttft-slo-s 2 --tok-s-per-user 20 --format md
2) fit --model ibm-granite/granite-4.1-8b --gpu L40S-48GB --gpus 4 --context 16384 --input-tokens 6000 --output-tokens 300 --tok-s-per-user 20 --ttft-slo-s 3 --format md
