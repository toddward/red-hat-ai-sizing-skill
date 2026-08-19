| GPU | TP | Weights GB | KV/request GB | Users/replica memory | Users/replica SLO | Binding | Replicas | GPUs | Nodes | tok/s/user | TTFT s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| H100-80GB | 1 | 15.3199 | 8.38861 | 6 | 6 | memory | 1 | 1 | 1 | 79.07 | 0.518036 |
| H200-141GB | 1 | 15.3199 | 8.38861 | 13 | 13 | memory | 1 | 1 | 1 | 109.867 | 0.526434 |
| L40S-48GB | 1 | 15.3199 | 8.38861 | 3 | 3 | memory | 1 | 1 | 1 | 20.8605 | 1.38233 |
| B200-180GB | 1 | 15.3199 | 8.38861 | 17 | 17 | memory | 1 | 1 | 1 | 191.778 | 0.111774 |
| RTX-PRO-6000-96GB | 1 | 15.3199 | 8.38861 | 8 | 8 | memory | 1 | 1 | 1 | 39.2359 | 0.502127 |
| H100-PCIe-80GB | 1 | 15.3199 | 8.38861 | 6 | 6 | memory | 1 | 1 | 1 | 47.9796 | 0.671911 |

Explain:

- H100-80GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- H100-80GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- H100-80GB: rank KV pool = 80*0.900 - 15.3199 weights - 0 framework = 56.6801 GB
- H100-80GB: memory users/replica = floor(rank KV pool / rank KV request) = 6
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
- H200-141GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- H200-141GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- H200-141GB: rank KV pool = 141*0.900 - 15.3199 weights - 0 framework = 111.58 GB
- H200-141GB: memory users/replica = floor(rank KV pool / rank KV request) = 13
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
- L40S-48GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- L40S-48GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- L40S-48GB: rank KV pool = 48*0.900 - 15.3199 weights - 0 framework = 27.8801 GB
- L40S-48GB: memory users/replica = floor(rank KV pool / rank KV request) = 3
- L40S-48GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- L40S-48GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- L40S-48GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- L40S-48GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- L40S-48GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- L40S-48GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- L40S-48GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- L40S-48GB: planned concurrency = ceil(2*(1+0.200)) = 3
- L40S-48GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- L40S-48GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
- B200-180GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- B200-180GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- B200-180GB: rank KV pool = 180*0.900 - 15.3199 weights - 0 framework = 146.68 GB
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
- RTX-PRO-6000-96GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- RTX-PRO-6000-96GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- RTX-PRO-6000-96GB: rank KV pool = 96*0.900 - 15.3199 weights - 0 framework = 71.0801 GB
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
- H100-PCIe-80GB: weights = 27.357B params * 0.56 bytes = 15.3199 GB
- H100-PCIe-80GB: GQA/MHA/MQA: 2*4*256*2*(16*128000); + 48 Mamba/linear states UNVERIFIED/omitted (profile lacks physical state shapes) = 8.38861 GB logical/request
- H100-PCIe-80GB: rank KV pool = 80*0.900 - 15.3199 weights - 0 framework = 56.6801 GB
- H100-PCIe-80GB: memory users/replica = floor(rank KV pool / rank KV request) = 6
- H100-PCIe-80GB: max context 128000 sizes memory; average active context 32500 sizes decode KV reads
- H100-PCIe-80GB: decode roofline = max(bytes/(aggregate BW*MBU), FLOPs/(dense TFLOPS*MFU_decode)); MBU=0.500 and MFU_decode=0.400 are UNVERIFIED planning defaults
- H100-PCIe-80GB: prefill tok/s = GPU dense FLOP/s*MFU*TP efficiency/(2*active params)
- H100-PCIe-80GB: steady state: W=TTFT_one+OSL/tps; lambda=batch/W; rho_p=lambda*TTFT_one; require rho_p<=0.700
- H100-PCIe-80GB: chunked prefill shares the GPU: decode step is inflated by 1/(1-rho_p)
- H100-PCIe-80GB: TTFT at load = TTFT_one*(1+rho_p/(2*(1-rho_p))) using the M/D/1 approximation
- H100-PCIe-80GB: prefix hit 0.775 affects prefill compute only, not active KV memory
- H100-PCIe-80GB: planned concurrency = ceil(2*(1+0.200)) = 3
- H100-PCIe-80GB: normal replicas = max(memory=1, decode=1, prefill=1, replica floor=1) = 1
- H100-PCIe-80GB: auto TP evaluates every one-request fit and selects the fewest total GPUs (tie: lower TP)
