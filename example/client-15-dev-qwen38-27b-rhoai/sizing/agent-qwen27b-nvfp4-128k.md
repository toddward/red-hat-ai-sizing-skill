| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| B200-180GB | 1 | 11.5246 | 8.38861 | 17 | 17 | memory | 1 | 1 | 1 | 193.928 | 0.0807242 |
| RTX-PRO-6000-96GB | 1 | 11.5246 | 8.38861 | 8 | 8 | memory | 1 | 1 | 1 | 48.8504 | 0.36402 |

Explain:

- B200-180GB: weights = 19.87B params * 0.58 bytes = 11.5246 GB
- B200-180GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- B200-180GB: rank KV pool = 180*0.900 - 11.5246 weights - 0 framework = 150.475 GB
- B200-180GB: memory users/replica = floor(rank KV pool / rank KV request) = 17
- B200-180GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- B200-180GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- B200-180GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- B200-180GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- B200-180GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- B200-180GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- B200-180GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- B200-180GB: planned concurrency = ceil(2*(1+0.200)) = 3
- B200-180GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- B200-180GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
- B200-180GB: A: UNVERIFIED 5 ms scheduler/kernel-launch floor binds the decode step
- RTX-PRO-6000-96GB: weights = 19.87B params * 0.58 bytes = 11.5246 GB
- RTX-PRO-6000-96GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- RTX-PRO-6000-96GB: rank KV pool = 96*0.900 - 11.5246 weights - 0 framework = 74.8754 GB
- RTX-PRO-6000-96GB: memory users/replica = floor(rank KV pool / rank KV request) = 8
- RTX-PRO-6000-96GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- RTX-PRO-6000-96GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- RTX-PRO-6000-96GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- RTX-PRO-6000-96GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- RTX-PRO-6000-96GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- RTX-PRO-6000-96GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- RTX-PRO-6000-96GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- RTX-PRO-6000-96GB: planned concurrency = ceil(2*(1+0.200)) = 3
- RTX-PRO-6000-96GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- RTX-PRO-6000-96GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
