| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| H100-80GB | 2 | 62.546 | 21.8104 | 3 | 3 | memory | 1 | 2 | 1 | 40.4917 | 0.614028 |
| H200-141GB | 1 | 62.546 | 21.8104 | 2 | 2 | memory | 2 | 2 | 1 | 29.9411 | 1.17852 |

Explain:

- H100-80GB: weights = 31.273B params * 2 bytes = 62.546 GB
- H100-80GB: GQA/MHA/MQA: 2*16*256*2*(10*128000+50*min(128000,1024)) = 21.8104 GB logical/request
- H100-80GB: rank KV pool = 80*0.900 - 31.273 weights - 0 framework = 40.727 GB
- H100-80GB: memory users/replica = floor(rank KV pool / rank KV request) = 3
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
- H200-141GB: weights = 31.273B params * 2 bytes = 62.546 GB
- H200-141GB: GQA/MHA/MQA: 2*16*256*2*(10*128000+50*min(128000,1024)) = 21.8104 GB logical/request
- H200-141GB: rank KV pool = 141*0.900 - 62.546 weights - 0 framework = 64.354 GB
- H200-141GB: memory users/replica = floor(rank KV pool / rank KV request) = 2
- H200-141GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- H200-141GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H200-141GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H200-141GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H200-141GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H200-141GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H200-141GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- H200-141GB: planned concurrency = ceil(2*(1+0.200)) = 3
- H200-141GB: normal replicas = max(memory=2, decode=2, prefill=2, replica floor=1) = 2
- H200-141GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
