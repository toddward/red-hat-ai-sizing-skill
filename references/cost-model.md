# Cost model (implement this)

Date-stamp every figure **indicative, YYYY-MM-DD**. Prices drift; cite the price page. USD. `hours_mo=730`, `hours_yr=8760`. Do not invent OpenShift, colo, support, or NVIDIA list prices — those are quote fields (default 0).

## Present cost in a right-sizing report

Show **two or three numbers**, always dated, always “indicative”:

1. **Cloud $/month** — on-demand at planned uptime *and* reserved/committed 24/7 if they will run continuously. Name instance, GPUs/instance, region, $/GPU-hr.
2. **On-prem $/month** — 3-yr and/or 5-yr TCO amortised, capex+power at least; say which extras are excluded.
3. **Crossover** — utilisation `u*` (and/or months of 100% OD) where owned H100 beats that cloud rate.

Optional fourth: **$/1M tokens** or **API payback days**. Never a single blended “average cloud” of hyperscaler + neocloud. Label neocloud vs hyperscaler separately. Cite the URL next to each $.

## Cloud monthly

`u_up` = fraction of hours the instance is **up** (OD/spot). Reserved/CUD/Capacity Blocks/committed nodes bill 24/7 (`u_up` ignored).

```
C_od_mo   = n_GPU × r_od  × 730 × u_up
C_rsv_mo  = n_GPU × r_rsv × 730
C_mix_mo  = n_base × r_rsv × 730 + n_burst × r_od × hours_burst
r_gpu_hr  = r_instance_hr / gpus_per_instance
```

Reserved override: use the provider table when you have it (GCP CUD, Azure reservation÷hours, AWS RI). Else sliders **−30% / 1-yr**, **−50% / 3-yr** (gpu.calc). Spot is not reserved — eviction risk; AWS p5 snapshot −63%, GCP GPU-class ~−40%, CoreWeave H100 −60%, Azure ND-H100 ~−82% (Vantage). Capacity Blocks (AWS H100 $5.191/GPU-hr us-east-1) are the hyperscaler burst SKU.

## On-prem TCO (always-on power)

Conservative: node stays powered; `u` is **billed work** hours, not wall-plug.

```
P_facility_kW = P_IT_kW × PUE
Power_yr = P_facility_kW × 8760 × elec_usd_per_kwh
Capex_yr = node_usd / N                    # N ∈ {3,5}
TCO_yr   = Capex_yr + Power_yr + Support_yr + Colo_yr + Ops_yr + SW_yr
TCO_mo   = TCO_yr / 12
TCO_gpu_hr(u) = TCO_yr / (n_GPU × 8760 × u)
```

Defaults: `PUE=1.54`, `elec=0.0871` (US industrial May 2026). `P_IT`: **10.2 kW** (DGX H100/H200 8-GPU), **14.3 kW** (DGX B200). GPU TDP: H100/H200 SXM 700 W, L40S 350 W, B200 TGP 1200 W. `Support_yr = node_usd × support_frac` and `Colo_yr = P_IT_kW × colo_usd_per_kw_mo × 12` — **default 0** (no first-party %). Do not invent idle watts.

Planning GPU capex default **$25k/GPU** (gpu.calc, not NVIDIA MSRP). 8×H100 node street **$250k–$350k** (secondary); worked example uses **$300k** midpoint. Residual value $0.

## Tokens and API payback

```
C_per_1M = r_hr × 1e6 / (tok_s × 3600 × u_serve)     # u_serve = batching util, not u_up
API_day  = (tok_in_day/1e6)×p_in + (tok_out_day/1e6)×p_out
Host_day = n_GPU × r_hr × 24                         # or TCO_yr/365
Payback_days = Capex / (API_day − Host_day)          # only if Save>0; else “API cheaper”
```

NVIDIA FAQ (InferenceX Apr 2026): H100 ~$0.09/1M tok (GPT-OSS-120B, vLLM, 66 TPS/user); B200 ~$0.02/1M. Hosted gpt-oss-120B is $0.15/$0.60 (Together/Fireworks/Groq) — payback vs **that**, not vs gpt-5.x.

## Crossover and hybrid

On-prem (24/7 owned) vs OD (pay only when up):

```
u* = TCO_yr / (n_GPU × 8760 × r_cloud)
months* = node_usd / (n_GPU × 730 × (r_cloud − r_power_gpu_hr))   # 100% OD duration
```

`r_power_gpu_hr` for the worked node = `10.2×1.54×0.0871/8` = **$0.171**.

**Hybrid:** own P50/steady replicas; rent burst (Lambda/Nebius/RunPod/CoreWeave or AWS Capacity Blocks).

```
C_hybrid_mo = n_own × (TCO_yr/12/n_GPU) + n_burst × r_burst × hours_burst
```

Reserved cloud bills 24/7 → `u*` rises (harder for on-prem to win at low util). OpenShift/NVAIE/colo **raise** `u*` and `months*` — keep as quote fields.

## Worked example — 8× H100 (indicative, 2026-08-19)

Inputs: node $300k (mid $250–350k), 5 yr, P_IT 10.2 kW, PUE 1.54, elec $0.0871/kWh, support/colo/ops/SW = $0.

`Capex_yr=$60,000` · `Power_yr=10.2×1.54×8760×0.0871=$12,026` · `TCO_yr=$72,026` · `TCO_mo=$6,002`.

| u | GPU-h/yr | $/GPU-hr | vs AWS OD $6.88 | vs Lambda $3.99 | vs Nebius $3.85 |
|---|---:|---:|---|---|---|
| 30% | 21024 | **3.43** | on-prem | cloud | cloud |
| 60% | 42048 | **1.71** | on-prem | on-prem | on-prem |
| 90% | 63072 | **1.14** | on-prem | on-prem | on-prem |

`u*` (capex+power only): Azure ND $12.29 **8%** · GCP A3 High $11.06 **9%** · AWS p5 $6.88 **15%** · CoreWeave $6.16 **17%** · Lambda $3.99 **26%** · Nebius $3.85 **27%** · RunPod Secure SXM $3.29 **31%**.

3-yr amort same node: TCO_yr=$112,026 → **$5.33 / $2.66 / $1.78** per GPU-hr at 30/60/90%. AWS 3-yr RI $23.777/8=**$2.97**/GPU-hr beats on-prem at 30%, loses at 90%. `months*` vs AWS OD ≈ **7.6 mo** of continuous 100% OD; vs Lambda ≈ **14 mo**.

Do not ship the UNVERIFIED 12% support + $150/kW colo overlay as a default.

## OpenShift / Red Hat (no invented $)

Self-managed: **core-pair** (2 physical cores or 4 vCPU) or **bare-metal node**; Standard 8×5 or Premium 24×7. Discrete GPUs need an **AI Accelerator** sub **per physical device**. Control-plane and infra nodes are included — do not count. Pricing: [OpenShift editions](https://www.redhat.com/en/technologies/cloud-computing/openshift/pricing), [subscription guide](https://www.redhat.com/en/resources/self-managed-openshift-subscription-guide), ROSA, ARO. Managed “from $0.076/hr” is **4 vCPU / 3-yr**, not a GPU. Quote OpenShift separately; **never** a made-up $/GPU line.

## Networking / fabric

NVLink is in the HGX/DGX node price. Add scale-out fabric only for **cross-node** TP/PP, llm-d prefill/decode split, or training sync. Skip IB/RoCE for single-node TP≤8. NVIDIA publishes no $. Secondary 64-GPU NDR build ~$7.7k/GPU; default `fabric_usd_per_gpu=0` (single node). CoreWeave 400G DX is **$50k/mo** (connect, not fabric capex).

## Sources

https://cloud.google.com/products/compute/pricing/accelerator-optimized · https://prices.azure.com/api/retail/prices · https://aws.amazon.com/ec2/capacityblocks/pricing/ · https://aws.amazon.com/savingsplans/compute-pricing/ · https://www.doit.com/compute/compute/aws/us-east-1/p5.48xlarge · https://instances.vantage.sh/aws/ec2/p5.48xlarge · https://www.coreweave.com/pricing · https://lambda.ai/pricing · https://docs.nebius.com/compute/resources/pricing · https://www.crusoe.ai/cloud/pricing · https://www.runpod.io/pricing · https://fireworks.ai/pricing · https://www.together.ai/pricing · https://developers.openai.com/api/docs/pricing · https://claude.com/pricing · https://ai.google.dev/gemini-api/docs/pricing · https://docs.fireworks.ai/serverless/pricing · https://console.groq.com/docs/models · https://www.nvidia.com/en-us/data-center/h100/ · https://www.nvidia.com/en-us/data-center/h200/ · https://www.nvidia.com/en-us/data-center/l40s/ · https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html · https://www.nvidia.com/en-us/data-center/dgx-b200/ · https://www.eia.gov/electricity/monthly/update/end-use.php · https://datacenters.google/efficiency/ · https://nb-qbits.github.io/gpu-calc/ · https://www.redhat.com/en/technologies/cloud-computing/openshift/pricing · https://www.redhat.com/en/resources/self-managed-openshift-subscription-guide · https://www.oracle.com/cloud/compute/gpu/ · https://www.nvidia.com/en-us/networking/quantum2/
