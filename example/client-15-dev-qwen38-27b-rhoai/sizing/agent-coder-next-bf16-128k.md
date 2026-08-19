| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| H100-80GB | 4 | 159.348 | 25.1658 | 5 | 5 | memory | 1 | 4 | 1 | 196.941 | 0.0394343 |
| H200-141GB | 2 | 159.348 | 12.5829 | 7 | 7 | memory | 1 | 2 | 1 | 194.319 | 0.0752257 |

Explain:

- H100-80GB: weights = 79.674B params * 2 bytes = 159.348 GB
- H100-80GB: GQA/MHA/MQA: 2*2*256*2*(48*128000); TP>2 replicates KV heads = 12.5829 GB logical/request
- H100-80GB: rank KV pool = 80*0.900 - 39.837 weights - 0 framework = 32.163 GB
- H100-80GB: memory users/replica = floor(rank KV pool / rank KV request) = 5
- H100-80GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- H100-80GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H100-80GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H100-80GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H100-80GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H100-80GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H100-80GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- H100-80GB: planned concurrency = ceil(2*(1+0.200)) = 3
- H100-80GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- H100-80GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
- H100-80GB: A: UNVERIFIED 5 ms scheduler/kernel-launch floor binds the decode step
- H200-141GB: weights = 79.674B params * 2 bytes = 159.348 GB
- H200-141GB: GQA/MHA/MQA: 2*2*256*2*(48*128000) = 12.5829 GB logical/request
- H200-141GB: rank KV pool = 141*0.900 - 79.674 weights - 0 framework = 47.226 GB
- H200-141GB: memory users/replica = floor(rank KV pool / rank KV request) = 7
- H200-141GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- H200-141GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H200-141GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H200-141GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H200-141GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H200-141GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H200-141GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- H200-141GB: planned concurrency = ceil(2*(1+0.200)) = 3
- H200-141GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- H200-141GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
- H200-141GB: A: UNVERIFIED 5 ms scheduler/kernel-launch floor binds the decode step
