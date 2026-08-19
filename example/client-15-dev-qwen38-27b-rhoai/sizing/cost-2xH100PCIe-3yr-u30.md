| Metric | Value |
|---|---:|
| `command` | cost |
| `status` | indicative, 2026-08-19 |
| `retrieved` | 2026-08-19 |
| `gpu` | H100-PCIe-80GB |
| `gpus` | 2 |
| `hours_per_month` | 730 |
| `on_demand_uptime_fraction` | 0.3 |
| `cloud` | [] |
| `reserved_discount_1yr` | 0.36 |
| `reserved_discount_3yr` | 0.56 |
| `on_prem_years` | 3 |
| `on_prem_gpu_capex_usd` | unavailable |
| `on_prem_gpu_purchase_usd_each` | unavailable |
| `on_prem_gpu_purchase_source` | unavailable |
| `node_it_power_w` | 910 |
| `node_it_power_source` | A: GPU TDP x GPUs x 1.30 host+fans overhead (references/node-and-network.md §1) |
| `on_prem_power_usd_per_year` | 1069.26 |
| `on_prem_tco_usd_per_year` | unavailable |
| `on_prem_monthly_usd` | unavailable |
| `on_prem_usd_per_gpu_hour_at_utilization` | unavailable |
| `on_prem_note` | purchase price unavailable; excludes host not represented in GPU price, support, colo, ops, software. |
| `tok_s` | 58 |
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
| `explain` | ["OD monthly = GPUs*rate*hours_per_month*uptime_fraction.","Reserved monthly = GPUs*OD_rate*(1-discount)*730; bills 24/7.","On-prem annual = GPU capex/years + facility kW*8760*electricity; quote fields default zero.","Crossover u = on-prem annual/(GPUs*8760*cloud rate).","$ per 1M = system hourly cost*1e6/(tok_s*3600*serve_util).","API/day = input_M*p_in + output_M*p_out; self-host/day = TCO_year/365 (else OD GPU rate*24)."] |
