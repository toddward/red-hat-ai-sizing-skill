| Metric | Value |
|---|---:|
| `command` | cost |
| `status` | indicative, 2026-08-19 |
| `retrieved` | 2026-08-19 |
| `gpu` | RTX-PRO-6000-96GB |
| `gpus` | 1 |
| `hours_per_month` | 730 |
| `on_demand_uptime_fraction` | 0.3 |
| `cloud[0].provider` | coreweave |
| `cloud[0].usd_per_gpu_hour` | 2.5 |
| `cloud[0].instance` | RTX PRO 6000 Blackwell Server Edition |
| `cloud[0].region` | north-america |
| `cloud[0].url` | https://www.coreweave.com/pricing |
| `cloud[0].on_demand_monthly_usd` | 547.5 |
| `cloud[0].one_year_reserved_monthly_usd` | 1168 |
| `cloud[0].three_year_reserved_monthly_usd` | 803 |
| `cloud[0].crossover_utilization` | unavailable |
| `cloud[0].usd_per_1m_tokens` | 21.5666 |
| `cloud[1].provider` | gcp |
| `cloud[1].usd_per_gpu_hour` | 4.49993 |
| `cloud[1].instance` | g4-standard-48 |
| `cloud[1].region` | us-central1 |
| `cloud[1].url` | https://cloud.google.com/products/compute/pricing/accelerator-optimized |
| `cloud[1].on_demand_monthly_usd` | 985.485 |
| `cloud[1].one_year_reserved_monthly_usd` | 2102.37 |
| `cloud[1].three_year_reserved_monthly_usd` | 1445.38 |
| `cloud[1].crossover_utilization` | unavailable |
| `cloud[1].usd_per_1m_tokens` | 38.8193 |
| `cloud[2].provider` | nebius |
| `cloud[2].usd_per_gpu_hour` | 1.8 |
| `cloud[2].instance` | RTX PRO 6000 |
| `cloud[2].region` | us-central1 |
| `cloud[2].url` | https://docs.nebius.com/compute/resources/pricing |
| `cloud[2].on_demand_monthly_usd` | 394.2 |
| `cloud[2].one_year_reserved_monthly_usd` | 840.96 |
| `cloud[2].three_year_reserved_monthly_usd` | 578.16 |
| `cloud[2].crossover_utilization` | unavailable |
| `cloud[2].usd_per_1m_tokens` | 15.528 |
| `reserved_discount_1yr` | 0.36 |
| `reserved_discount_3yr` | 0.56 |
| `on_prem_years` | 3 |
| `on_prem_gpu_capex_usd` | unavailable |
| `on_prem_gpu_purchase_usd_each` | unavailable |
| `on_prem_gpu_purchase_source` | unavailable |
| `node_it_power_w` | 780 |
| `node_it_power_source` | A: GPU TDP x GPUs x 1.30 host+fans overhead (references/node-and-network.md §1) |
| `on_prem_power_usd_per_year` | 916.511 |
| `on_prem_tco_usd_per_year` | unavailable |
| `on_prem_monthly_usd` | unavailable |
| `on_prem_usd_per_gpu_hour_at_utilization` | unavailable |
| `on_prem_note` | No first-party list.; excludes host not represented in GPU price, support, colo, ops, software. |
| `tok_s` | 46 |
| `serve_util` | 0.7 |
| `usd_per_1m_tokens` | unavailable |
| `on_prem_usd_per_1m_tokens` | unavailable |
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
