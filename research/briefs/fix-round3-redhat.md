# redhat-ai-stack.md round 3 (from research/review-01-consistency.md)
Edit references/redhat-ai-stack.md only.
1. Qualify "prefix-cache routing: 3× throughput / 2× TTFT vs round-robin" with its exact setup (4×MI300X Llama-70B, source) and "not a general factor".
2. Replace the vague "MCP cluster-interaction wants tool-calling-capable (larger) models" with a sourced statement or delete.
3. Make the KV dtype list exact (vLLM: auto/fp8/fp8_e4m3/fp8_e5m2; Gaudi fp8_inc) and note there is no int8 KV dtype in vLLM.
4. Add a 5-line "Pod requests vs node sizing" reconciliation (pod 16–32 GiB examples vs node RAM ≥2× GPU memory from node-and-network.md) and a 3-line "what the BOM counts": control-plane/infra/RHOAI nodes ARE part of the cluster BOM (list them separately from GPU workers); the cost-model note "control-plane and infra nodes are included" refers to OpenShift subscriptions only.
5. Where you state platform overhead (2 workers × 8 CPU/32 GiB etc.), add the RHOAI version the figure applies to.
Keep the line cap. Reply with the path.
