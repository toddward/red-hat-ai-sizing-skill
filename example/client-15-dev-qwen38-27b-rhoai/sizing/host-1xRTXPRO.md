| Metric | Value |
|---|---:|
| `command` | host |
| `gpu` | RTX-PRO-6000-96GB |
| `gpu_catalog_source` | references/gpu-catalog.json |
| `gpus` | 1 |
| `nodes` | 1 |
| `gpus_per_node` | 1 |
| `largest_model_gb` | 56 |
| `multi_node` | no |
| `host_ram_gb.per_node_minimum` | 192 |
| `host_ram_gb.cluster_minimum` | 192 |
| `host_ram_gb.basis` | references/node-and-network.md §1: host RAM >=2x total GPU memory |
| `cpu_physical_cores.per_node_floor` | 6 |
| `cpu_physical_cores.per_node_target_low` | 12 |
| `cpu_physical_cores.per_node_target_high` | 16 |
| `cpu_physical_cores.cluster_floor` | 6 |
| `cpu_physical_cores.cluster_target_low` | 12 |
| `cpu_physical_cores.cluster_target_high` | 16 |
| `cpu_physical_cores.basis` | references/node-and-network.md §1: floor 6 and target 12-16 physical cores/GPU |
| `local_nvme_tb.per_node_minimum` | 1 |
| `local_nvme_tb.per_node_target` | 2 |
| `local_nvme_tb.cluster_minimum` | 1 |
| `local_nvme_tb.cluster_target` | 2 |
| `local_nvme_tb.basis` | references/node-and-network.md §1: >=2x largest model artifact; 4-8 TB usable on an 8-GPU node |
| `network.nics_per_node` | 2 |
| `network.nics_cluster` | 2 |
| `network.gbps_per_nic` | 100 |
| `network.rdma_required` | no |
| `network.basis` | references/node-and-network.md §3: single-node replicas need at least two 100 GbE front-end/storage links |
| `node_it_power_w.per_node` | 780 |
| `node_it_power_w.cluster` | 780 |
| `node_it_power_w.basis` | A: GPU TDP x GPUs x 1.30 host+fans overhead (references/node-and-network.md §1) |
