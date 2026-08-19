| Metric | Value |
|---|---:|
| `command` | cost |
| `status` | indicative, 2026-08-19 |
| `retrieved` | 2026-08-19 |
| `gpu` | H200-141GB |
| `gpus` | 1 |
| `hours_per_month` | 730 |
| `on_demand_uptime_fraction` | 0.6 |
| `cloud[0].provider` | aws |
| `cloud[0].usd_per_gpu_hour` | 7.912 |
| `cloud[0].instance` | p5en.48xlarge |
| `cloud[0].region` | us-east-1 |
| `cloud[0].url` | https://www.doit.com/compute/compute/aws/us-east-1/p5en.48xlarge |
| `cloud[0].on_demand_monthly_usd` | 3465.46 |
| `cloud[0].one_year_reserved_monthly_usd` | 3696.49 |
| `cloud[0].three_year_reserved_monthly_usd` | 2541.33 |
| `cloud[0].crossover_utilization` | 0.113955 |
| `cloud[0].usd_per_1m_tokens` | 23.4305 |
| `cloud[1].provider` | azure |
| `cloud[1].usd_per_gpu_hour` | 10.6 |
| `cloud[1].instance` | Standard_ND96isr_H200_v5 |
| `cloud[1].region` | eastus2 |
| `cloud[1].url` | https://prices.azure.com/api/retail/prices |
| `cloud[1].on_demand_monthly_usd` | 4642.8 |
| `cloud[1].one_year_reserved_monthly_usd` | 4952.32 |
| `cloud[1].three_year_reserved_monthly_usd` | 3404.72 |
| `cloud[1].crossover_utilization` | 0.085058 |
| `cloud[1].usd_per_1m_tokens` | 31.3907 |
| `cloud[2].provider` | coreweave |
| `cloud[2].usd_per_gpu_hour` | 6.31 |
| `cloud[2].instance` | HGX H200 |
| `cloud[2].region` | north-america |
| `cloud[2].url` | https://www.coreweave.com/pricing |
| `cloud[2].on_demand_monthly_usd` | 2763.78 |
| `cloud[2].one_year_reserved_monthly_usd` | 2948.03 |
| `cloud[2].three_year_reserved_monthly_usd` | 2026.77 |
| `cloud[2].crossover_utilization` | 0.142887 |
| `cloud[2].usd_per_1m_tokens` | 18.6863 |
| `cloud[3].provider` | crusoe |
| `cloud[3].usd_per_gpu_hour` | 4.29 |
| `cloud[3].instance` | H200 141GB HGX |
| `cloud[3].region` | unavailable |
| `cloud[3].url` | https://www.crusoe.ai/cloud/pricing |
| `cloud[3].on_demand_monthly_usd` | 1879.02 |
| `cloud[3].one_year_reserved_monthly_usd` | 2004.29 |
| `cloud[3].three_year_reserved_monthly_usd` | 1377.95 |
| `cloud[3].crossover_utilization` | 0.210167 |
| `cloud[3].usd_per_1m_tokens` | 12.7043 |
| `cloud[4].provider` | fireworks |
| `cloud[4].usd_per_gpu_hour` | 7 |
| `cloud[4].instance` | on-demand dedicated H200 141GB |
| `cloud[4].region` | unavailable |
| `cloud[4].url` | https://fireworks.ai/pricing |
| `cloud[4].on_demand_monthly_usd` | 3066 |
| `cloud[4].one_year_reserved_monthly_usd` | 3270.4 |
| `cloud[4].three_year_reserved_monthly_usd` | 2248.4 |
| `cloud[4].crossover_utilization` | 0.128802 |
| `cloud[4].usd_per_1m_tokens` | 20.7297 |
| `cloud[5].provider` | gcp |
| `cloud[5].usd_per_gpu_hour` | 10.601 |
| `cloud[5].instance` | a3-ultragpu-8g |
| `cloud[5].region` | us-central1 |
| `cloud[5].url` | https://cloud.google.com/products/compute/pricing/accelerator-optimized |
| `cloud[5].on_demand_monthly_usd` | 4643.24 |
| `cloud[5].one_year_reserved_monthly_usd` | 4952.79 |
| `cloud[5].three_year_reserved_monthly_usd` | 3405.04 |
| `cloud[5].crossover_utilization` | 0.0850499 |
| `cloud[5].usd_per_1m_tokens` | 31.3936 |
| `cloud[6].provider` | nebius |
| `cloud[6].usd_per_gpu_hour` | 4.5 |
| `cloud[6].instance` | H200 NVLink |
| `cloud[6].region` | us-central1 |
| `cloud[6].url` | https://docs.nebius.com/compute/resources/pricing |
| `cloud[6].on_demand_monthly_usd` | 1971 |
| `cloud[6].one_year_reserved_monthly_usd` | 2102.4 |
| `cloud[6].three_year_reserved_monthly_usd` | 1445.4 |
| `cloud[6].crossover_utilization` | 0.200359 |
| `cloud[6].usd_per_1m_tokens` | 13.3262 |
| `cloud[7].provider` | runpod |
| `cloud[7].usd_per_gpu_hour` | 4.59 |
| `cloud[7].instance` | H200 Secure Cloud |
| `cloud[7].region` | unavailable |
| `cloud[7].url` | https://www.runpod.io/pricing |
| `cloud[7].on_demand_monthly_usd` | 2010.42 |
| `cloud[7].one_year_reserved_monthly_usd` | 2144.45 |
| `cloud[7].three_year_reserved_monthly_usd` | 1474.31 |
| `cloud[7].crossover_utilization` | 0.19643 |
| `cloud[7].usd_per_1m_tokens` | 13.5928 |
| `reserved_discount_1yr` | 0.36 |
| `reserved_discount_3yr` | 0.56 |
| `on_prem_years` | 5 |
| `on_prem_gpu_capex_usd` | 32000 |
| `on_prem_gpu_purchase_usd_each` | 32000 |
| `on_prem_gpu_purchase_source` | https://nb-qbits.github.io/gpu-calc/ (planning defaults, not vendor list) |
| `node_it_power_w` | 1275 |
| `node_it_power_source` | references/cost-defaults.json on_prem.node_power_w.dgx-h100-h200-8gpu |
| `on_prem_power_usd_per_year` | 1498.14 |
| `on_prem_tco_usd_per_year` | 7898.14 |
| `on_prem_monthly_usd` | 658.179 |
| `on_prem_usd_per_gpu_hour_at_utilization` | 1.50269 |
| `on_prem_note` | planning-default; https://nb-qbits.github.io/gpu-calc/ (planning defaults, not vendor list); excludes host not represented in GPU price, support, colo, ops, software. |
| `tok_s` | 134 |
| `serve_util` | 0.7 |
| `usd_per_1m_tokens` | unavailable |
| `on_prem_usd_per_1m_tokens` | 2.67003 |
| `api_price` | unavailable |
| `api_input_usd_per_1m` | unavailable |
| `api_output_usd_per_1m` | unavailable |
| `api_price_url` | unavailable |
| `tokens_in_per_day` | unavailable |
| `tokens_out_per_day` | unavailable |
| `api_cost_per_day` | unavailable |
| `self_host_cost_per_day` | unavailable |
| `payback_days` | unavailable |
| `payback_verdict` | unavailable |
| `openshift_subscription` | quote field |
| `reserved_cost_note` | Reserved monthly can exceed on-demand monthly here because reserved capacity bills 24/7. |
| `explain` | ["OD monthly = GPUs*rate*hours_per_month*uptime_fraction.","Reserved monthly = GPUs*OD_rate*(1-discount)*730; bills 24/7.","On-prem annual = GPU capex/years + facility kW*8760*electricity; quote fields default zero.","Crossover u = on-prem annual/(GPUs*8760*cloud rate).","$ per 1M = system hourly cost*1e6/(tok_s*3600*serve_util).","API/day = input_M*p_in + output_M*p_out; self-host/day = TCO_year/365 (else OD GPU rate*24)."] |
