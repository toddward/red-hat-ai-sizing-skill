| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| H100-80GB | 1 | 29.17 | 2.09715 | 20 | 20 | memory | 1 | 1 | 1 | 55.0929 | 0.2562 |
| H200-141GB | 1 | 29.17 | 2.09715 | 46 | 41 | memory | 1 | 1 | 1 | 78.0577 | 0.257666 |

Explain:

- H100-80GB: weights = 27.781B params * 1.05 bytes = 29.17 GB
- H100-80GB: GQA/MHA/MQA: 2*4*256*2*(16*32000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 2.09715 GB logical/request
- H100-80GB: rank KV pool = 80*0.900 - 29.17 weights - 0 framework = 42.8299 GB
- H100-80GB: memory users/replica = floor(rank KV pool / rank KV request) = 20
- H100-80GB: max context 32000 sizes memory; average active context 6250 sizes decode KV reads
- H100-80GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H100-80GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H100-80GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H100-80GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H100-80GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H100-80GB: prefix hit 0.400 affects prefill compute only, not active KV memory
- H100-80GB: planned concurrency = ceil(1*(1+0.200)) = 2
- H100-80GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- H100-80GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
- H200-141GB: weights = 27.781B params * 1.05 bytes = 29.17 GB
- H200-141GB: GQA/MHA/MQA: 2*4*256*2*(16*32000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 2.09715 GB logical/request
- H200-141GB: rank KV pool = 141*0.900 - 29.17 weights - 0 framework = 97.73 GB
- H200-141GB: memory users/replica = floor(rank KV pool / rank KV request) = 46
- H200-141GB: max context 32000 sizes memory; average active context 6250 sizes decode KV reads
- H200-141GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H200-141GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H200-141GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H200-141GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H200-141GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H200-141GB: prefix hit 0.400 affects prefill compute only, not active KV memory
- H200-141GB: planned concurrency = ceil(1*(1+0.200)) = 2
- H200-141GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- H200-141GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
