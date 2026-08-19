# Cloud vs on-prem GPU economics (indicative, dated 2026-08-19)

Prices drift. Recheck vendor pages before a customer quote. USD unless noted. Hours: **730 / month** (Google Cloud convention) and **8,760 / year**. [src: https://cloud.google.com/products/compute/pricing/accelerator-optimized, retrieved 2026-08-19]

gpu.calc Cost / Hybrid defaults (for comparison, not as a primary price source): GPU purchase **$25k**, amortisation **5 yr**, power **$0.10/kWh**, reserved sliders **1-yr −30% / 3-yr −50%**. [src: https://nb-qbits.github.io/gpu-calc/, retrieved 2026-08-19; page notes “Updated March 2026”]

---

## 1. Cloud GPU pricing (on-demand)

Per-GPU-hour = instance-hour ÷ GPUs/instance. Linux / no OS surcharge unless noted.

### 1.1 AWS (us-east-1 unless noted)

AWS public On-Demand HTML table did not expose SKU dollars in fetch. On-Demand rates below are from **DoiT Compute** and **Vantage instances**, which republish the AWS price list. Treat as aggregator, not first-party HTML. Capacity Block rates are first-party.

| GPU | Instance | GPUs | OD $/inst-hr | OD $/GPU-hr | Spot $/inst-hr (lowest) | Spot vs OD | 3-yr RI $/inst-hr | Region | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A100 40GB | p4d.24xlarge | 8 | 21.9576 | 2.745 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/p4d.24xlarge, retrieved 2026-08-19] |
| A100 80GB | p4de.24xlarge | 8 | 27.4471 | 3.431 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/p4de.24xlarge, retrieved 2026-08-19] |
| H100 80GB | p5.4xlarge | 1 | 6.8800 | 6.880 | 2.6295 | −62% | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/p5.48xlarge, retrieved 2026-08-19] |
| H100 80GB | p5.48xlarge | 8 | 55.0400 | 6.880 | 20.5863 | −63% | 23.777 | us-east-1 | OD/spot [src: https://www.doit.com/compute/compute/aws/us-east-1/p5.48xlarge, retrieved 2026-08-19]; 3-yr RI [src: https://instances.vantage.sh/aws/ec2/p5.48xlarge, retrieved 2026-08-19] |
| H200 | p5en.48xlarge | 8 | 63.2960 | 7.912 | **UNVERIFIED** | — | **UNVERIFIED** (Vantage lists 1-yr RI N/A) | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/p5en.48xlarge, retrieved 2026-08-19]; [src: https://instances.vantage.sh/aws/ec2/p5en.48xlarge, retrieved 2026-08-19] |
| H200 | p5e.48xlarge | 8 | **UNVERIFIED** (OD) | — | — | — | — | — | DoiT page returned no OD FAQ string |
| B200 | p6-b200.48xlarge | 8 | 113.9328 | 14.242 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/p6-b200.48xlarge, retrieved 2026-08-19] |
| L4 | g6.xlarge | 1 | 0.8048 | 0.805 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/g6.xlarge, retrieved 2026-08-19] |
| L4 | g6.48xlarge | 8 | 13.3504 | 1.669 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/g6.48xlarge, retrieved 2026-08-19] |
| L40S | g6e.xlarge | 1 | 1.8610 | 1.861 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/g6e.xlarge, retrieved 2026-08-19] |
| L40S | g6e.48xlarge | 8 | 30.1312 | 3.766 | **UNVERIFIED** | — | **UNVERIFIED** | us-east-1 | [src: https://www.doit.com/compute/compute/aws/us-east-1/g6e.48xlarge, retrieved 2026-08-19] |
| MI300X / MI325X / MI355X | — | — | not offered | — | — | — | — | — | No AWS SKU found |

**Capacity Blocks for ML** (reservation fee; Linux OS $0 extra). First-party. Next scheduled rate update October 2026. [src: https://aws.amazon.com/ec2/capacityblocks/pricing/, retrieved 2026-08-19]

| GPU | Instance | GPUs | CB $/inst-hr | CB $/GPU-hr | Region |
|---|---|---:|---:|---:|---|
| H100 | p5.48xlarge | 8 | 41.528 | 5.191 | US East (N. Virginia / Ohio), US West (Oregon) |
| H100 | p5.4xlarge | 1 | 5.191 | 5.191 | US East (N. Virginia / Ohio), US West (Oregon) |
| H200 | p5e.48xlarge | 8 | 47.76 | 5.97 | US East (Ohio), US West (Oregon) |
| H200 | p5en.48xlarge | 8 | 54.920 | 6.865 | US East (Ohio / N. Virginia), US West (Oregon) |
| A100 (80GB vs 40GB not labelled per row) | p4 family | 8 | 11.8 **or** 17.712 | 1.475 **or** 2.214 | US East (N. Virginia), US West (Oregon) — two rates on the same page; **which SKU is which is UNVERIFIED** |
| B200 | p6-b200 | 8 | 98.84 | 12.355 | US East (Ohio / N. Virginia), US West (Oregon) |
| B200 (UltraServer) | P6e | 72 | 761.904 | 10.582 | US East (Dallas) Local Zone |
| B200 (UltraServer) | P6e | 36 | 380.952 | 10.582 | US East (Dallas) Local Zone |
| B300 | p6-b300 | 8 | 112.32 | 14.04 | US East (N. Virginia), US West (Oregon) |

p5.48xlarge Capacity Block vs On-Demand: $41.528 / $55.04 = **25% below OD**. [src: CB page + DoiT OD, retrieved 2026-08-19]

**AWS committed-use / Savings Plans (percentages, first-party):**

- Compute Savings Plans: up to **66%** off On-Demand; EC2 Instance Savings Plans: up to **72%**. [src: https://aws.amazon.com/savingsplans/compute-pricing/, retrieved 2026-08-19]
- Reserved Instances: up to **72%** vs On-Demand, 1-yr or 3-yr. [src: https://aws.amazon.com/ec2/pricing/reserved-instances/pricing/, retrieved 2026-08-19]
- 3-yr reserved p5.48xlarge $23.777 / $55.040 = **57%** off OD. 1-yr reserved for p5: **N/A** on Vantage. [src: https://instances.vantage.sh/aws/ec2/p5.48xlarge, retrieved 2026-08-19]
- June 2025 cut vs 2025-05-31 baseline (not vs current list): P4d/P4de OD **−33%**; P5 OD **−44%**; P5en OD **−25%**. EC2 Instance SP: P5 1-yr **−45%**, 3-yr **−44%**; P5en 1-yr **−26%**, 3-yr **−25%**. Compute SP 1-yr: P5 **−25%**. [src: https://aws.amazon.com/blogs/aws/announcing-up-to-45-price-reduction-for-amazon-ec2-nvidia-gpu-accelerated-instances/, retrieved 2026-08-19]

**Spot range (this snapshot):** p5.48xlarge **−63%** vs OD in us-east-1. [src: https://www.doit.com/compute/compute/aws/us-east-1/p5.48xlarge, retrieved 2026-08-19] Broader GPU spot **UNVERIFIED** beyond that SKU.

p5 / p5en / p6 instance shapes: [src: https://aws.amazon.com/ec2/instance-types/p5/, retrieved 2026-08-19]; [src: https://aws.amazon.com/ec2/instance-types/p6/, retrieved 2026-08-19]

---

### 1.2 Google Cloud (Iowa `us-central1`, bundled VM price)

First-party. Machine types are **not** eligible for sustained-use discounts. Spot “up to 91%” is the GCP-wide ceiling, not the GPU-specific discount. [src: https://cloud.google.com/products/compute/pricing/accelerator-optimized, retrieved 2026-08-19]

| GPU | Machine type | GPUs | OD $/inst-hr | OD $/GPU-hr | Spot $/inst-hr | Spot vs OD | CUD 1-yr $/inst-hr | 1-yr vs OD | CUD 3-yr $/inst-hr | 3-yr vs OD | DWS Flex $/inst-hr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B200 | a4-highgpu-8g | 8 | **N/A** (no OD in Iowa) | — | 39.6336 | — | 88.9272 | n/a (no OD) | 56.7072 | n/a | 64.4400 |
| H200 | a3-ultragpu-8g | 8 | 84.8069 | 10.601 | 49.0067 | −42% | 58.4719 | −31% | 37.2084 | −56% | 42.4000 |
| H100 | a3-megagpu-8g | 8 | 93.4007 | 11.675 | 56.0324 | −40% | 64.2066 | −31% | 40.6501 | −56% | 40.3200 |
| H100 | a3-highgpu-8g | 8 | 88.4900 | 11.061 | 53.0936 | −40% | 61.3837 | −31% | 38.8644 | −56% | 38.3200 |
| A100 80GB | a2-ultragpu-1g | 1 | 5.0688 | 5.069 | 2.9279 | −42% | N/A | — | N/A | — | 2.4000 |
| A100 80GB | a2-ultragpu-8g | 8 | 40.5504 | 5.069 | 23.4230 | −42% | N/A | — | N/A | — | 19.2000 |
| A100 40GB | a2-highgpu-1g | 1 | 3.6734 | 3.673 | 2.1208 | −42% | 2.3142 | −37% | 1.2857 | −65% | 2.0000 |
| A100 40GB | a2-highgpu-8g | 8 | 29.3871 | 3.673 | 16.9665 | −42% | 18.5137 | −37% | 10.2857 | −65% | 16.0000 |
| L4 | g2-standard-4 | 1 | 0.7068 | 0.707 | 0.4240 | −40% | 0.4453 | −37% | 0.3181 | −55% | N/A |
| L4 | g2-standard-96 | 8 | 8.0033 | 1.000 | 4.8005 | −40% | 5.0421 | −37% | 3.6015 | −55% | N/A |
| L40S | — | — | not listed | — | — | — | — | — | — | — | — |
| GB200 / A4X | listed as a machine family | **UNVERIFIED** $ | — | — | — | — | — | — | — | — | Locations list A4X; no $ on this page [src: https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones, retrieved 2026-08-19] |
| MI300X | — | — | not offered | — | — | — | — | — | — | — | — |

G4 (RTX PRO 6000, not L40S): g4-standard-48 1 GPU OD **$4.49993/hr**. [src: same GCP page]

Trust GCP over blogs. H200 A3 Ultra OD ($10.60/GPU-hr) is **below** H100 A3 Mega ($11.68/GPU-hr) on this page — use the numbers as published.

---

### 1.3 Microsoft Azure (Linux, eastus / eastus2)

First-party via Azure Retail Prices API (`priceType=Consumption` / `Reservation`). [src: https://prices.azure.com/api/retail/prices, retrieved 2026-08-19]

| GPU | SKU | GPUs | OD $/inst-hr | OD $/GPU-hr | 1-yr RSV total $ | 1-yr equiv $/inst-hr | 1-yr vs OD | 3-yr RSV total $ | 3-yr equiv $/inst-hr | 3-yr vs OD | Region |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H100 SXM | Standard_ND96isr_H100_v5 | 8 | 98.32 | 12.290 | 551,221 | 62.92 | −36% | 1,134,310 | 43.16 | −56% | eastus |
| H100 (no IB) | Standard_ND96is_H100_v5 / noIB | 8 | 88.488 | 11.061 | **UNVERIFIED** | — | — | — | — | — | eastus |
| H100 NVL | Standard_NC40ads_H100_v5 | 1 | 6.98 | 6.98 | **UNVERIFIED** | — | — | — | — | — | eastus |
| H100 NVL ×2 | Standard_NC80adis_H100_v5 | 2 | 13.96 | 6.98 | **UNVERIFIED** | — | — | — | — | — | eastus |
| H200 | Standard_ND96isr_H200_v5 | 8 | 84.80 | 10.600 | 407,526 | 46.52 | −45% | 1,109,592 | 42.22 | −50% | eastus2 / westus3 (no eastus row) |
| A100 80GB (PCIe) | Standard_NC24ads_A100_v4 | 1 | 3.673 | 3.673 | **UNVERIFIED** | — | — | — | — | — | eastus |
| A100 80GB ×4 | Standard_NC96ads_A100_v4 | 4 | 14.692 | 3.673 | **UNVERIFIED** | — | — | — | — | — | eastus |
| A100 80GB ×8 | Standard_ND96amsr_A100_v4 | 8 | 32.77 | 4.096 | **UNVERIFIED** | — | — | — | — | — | eastus |
| A100 40GB ×8 | Standard_ND96asr_A100_v4 | 8 | 27.197 | 3.400 | **UNVERIFIED** | — | — | — | — | — | eastus |
| MI300X | Standard_ND96isr_MI300X_v5 | 8 | 48.00 | 6.000 | 269,107 | 30.72 | −36% | 553,772 | 21.07 | −56% | eastus2 / westus3 |
| GB200 | Standard_ND128isr_NDR_GB200_v6 | **UNVERIFIED** count | 108.16 | **UNVERIFIED** | 606,388 | 69.22 | −36% | 1,250,676 | 47.59 | −56% | eastus |
| L4 / L40S | — | — | **not in API** | — | — | — | — | — | — | — | Query `L4_v5` / `L40s` / `NCads_L4` returned 0 items |
| B200 HGX | — | — | **not in API** (only GB200 SKU matched `B200`) | — | — | — | — | — | — | — | — |

Reservation `$` is the **term prepaid** from the API. Hourly equivalent = total ÷ (8760 × years). 5-yr H100 reservation also listed: $1,722,566 → $39.33/hr (−60% vs OD).

Spot ND96isr H100 v5: **$18.169536/hr** (−81.5% vs $98.32) on Vantage. [src: https://instances.vantage.sh/azure/vm/nd96isrh100-v5, retrieved 2026-08-19] Azure-wide “up to 65%” savings-plan claim is for a non-GPU example (M64dsv2) — do not apply that % to GPUs. [src: https://azure.microsoft.com/en-us/pricing, retrieved 2026-08-19]

H200 8-GPU OD ($84.80) is **below** H100 8-GPU OD ($98.32) on the retail API. Report both; do not “correct” it.

SKU families: [src: https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series, retrieved 2026-08-19]

---

### 1.4 Oracle OCI

Oracle price-list HTML returned an outage page on fetch. Use only what is stated in first-party prose, plus the price-list snippet captured by search crawl of the same URL on 2026-08-19.

**First-party prose:** AMD Instinct MI300X “at a competitive price of **$6 per GPU-hour**.” Supercluster scale includes B200, GB200, H200, A100, H100, MI300X, L40S. [src: https://www.oracle.com/cloud/compute/gpu/, retrieved 2026-08-19]

**Price-list crawl of https://www.oracle.com/cloud/price-list/ (crawled 2026-08-19)** — unit (per GPU-hour vs per instance-hour) **conflicts** with the headline “H100 $2.50 GPU per hour / A100 80 $1.00 / B200 $3.50”:

| Shape (from crawl) | GPUs | Listed $ | If $/GPU-hr | If $/inst-hr | Trust |
|---|---:|---:|---:|---:|---|
| BM.GPU.H100.8 | 8 | 10.00 | 10.00 | 1.25 | **UNVERIFIED** which unit. Headline $2.50/GPU-hr disagrees with both. |
| BM.GPU.A100-v2.8 | 8 | 4.00 | 4.00 | 0.50 | **UNVERIFIED** unit. Headline $1.00/GPU-hr disagrees. |
| BM.GPU.B200.8 | 8 | 14.00 | 14.00 | 1.75 | **UNVERIFIED** unit. Headline $3.50/GPU-hr disagrees. |
| BM.GPU.GB200.4 | 4 | 16.00 | 16.00 | 4.00 | **UNVERIFIED** unit |
| BM.GPU.MI300X.8 | 8 | 6.00 | 6.00 | 0.75 | **Trust $6/GPU-hr** — matches first-party prose |
| BM.GPU.MI355X.8 | 8 | 8.60 | 8.60 | 1.075 | **UNVERIFIED** unit; plausible as $/GPU-hr by analogy to MI300X |
| BM.GPU.RTXPro.8 | 8 | 4.50 | 4.50 | 0.5625 | **UNVERIFIED** unit |
| BM.GPU.H200.8 | 8 | **not in crawl snippet** | — | — | Shape exists in docs [src: https://docs.oracle.com/iaas/Content/Compute/References/computeshapes.htm, retrieved 2026-08-19]; price **UNVERIFIED** |

Do **not** put OCI H100/B200/A100 dollars into the calculator until the price-list page is readable. MI300X **$6/GPU-hr** is the only unambiguous first-party number.

---

### 1.5 CoreWeave (North America published rate card)

First-party. Nodes sold as listed GPU counts. Reserved: “up to **60%** discounts over On-Demand.” [src: https://www.coreweave.com/pricing, retrieved 2026-08-19]

| GPU | GPUs | VRAM GB | OD $/inst-hr | OD $/GPU-hr | Spot $/inst-hr | Spot vs OD | Inference single-GPU $/hr (inference platform only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GB200 NVL72 (2 Superchips = 4 GPUs) | 4 | 186 | 42.00 | 10.50 | N/A | — | 10.50 |
| HGX B200 | 8 | 180 | 68.80 | 8.60 | 34.11 | −50% | 8.60 |
| HGX B300 | 8 | 270 | Contact sales | — | 35.84 | — | Contact |
| HGX H100 | 8 | 80 | 49.24 | 6.16 | 19.71 | −60% | 6.16 |
| HGX H200 | 8 | 141 | 50.44 | 6.31 | 20.93 | −59% | 6.31 |
| L40S | 8 | 48 | 18.00 | 2.25 | 7.88 | −56% | 2.25 |
| A100 80GB | 8 | 80 | 21.60 | 2.70 | 9.65 | −55% | 2.70 |
| L40 (not L40S) | 8 | 48 | 10.00 | 1.25 | 6.27 | −37% | 1.25 |
| GH200 | 1 | 96 | 6.50 | 6.50 | N/A | — | 6.50 |
| L4 | — | — | **not listed** | — | — | — | — |
| MI300X | — | — | **not listed** | — | — | — | — |

Europe OD same as NA for these SKUs; spot slightly different (H100 EU spot $19.51). GB300 NVL72: Contact sales.

---

### 1.6 Lambda

First-party. Instance table is per-GPU-hour. 8× configs: [src: https://lambda.ai/pricing, retrieved 2026-08-19]

| GPU | Typical pack | vCPU / RAM (8×) | $/GPU-hr (8×) | 1× $/GPU-hr |
|---|---|---|---:|---:|
| B200 SXM6 180GB | 8× | 208 / 2900 GiB | 6.69 | 6.99 |
| H100 SXM 80GB | 8× | 208 / 1800 GiB | 3.99 | 4.29 (and a $3.29 1× row also present — two H100 1× prices; **which SKU is which UNVERIFIED**) |
| A100 SXM 80GB | 8× | 240 / 1800 GiB | 2.79 | 3.29 |
| A100 SXM 40GB | 8× | — | 1.99 | 1.99 |
| GH200 96GB | 1× | 64 / 432 GiB | — | 2.29 |

**1-Click Clusters** (2 weeks–1 year):

| GPU | 16 GPU | 64 GPU | 256 GPU |
|---|---:|---:|---:|
| H100 | $6.16 | $5.85 | $5.54 |
| B200 | $9.86 | $9.36 | $8.87 (256+) |

1 year+ cluster: contact. No public 1-yr/3-yr % . No L4/L40S/MI300X/H200 on the instance table. “Contact us for reserved capacity at our lowest prices.”

---

### 1.7 Nebius

First-party docs. Unified GPU+vCPU+RAM price for B200/H200/H100. [src: https://docs.nebius.com/compute/resources/pricing, retrieved 2026-08-19]; marketing table [src: https://nebius.com/prices, retrieved 2026-08-19]

| GPU | Region (docs) | On-demand $/GPU-hr | Preemptible $/GPU-hr | Preemptible vs OD |
|---|---|---:|---:|---:|
| B300 NVLink | uk-south1, eu-west2 | 7.85 | 4.30 | −45% |
| B200 NVLink | us-central1 / me-west1 | 7.15 | 3.95 | −45% |
| H200 NVLink | eu-north1, eu-west1, us-central1 | 4.50 | 2.45 | −46% |
| H100 NVLink | eu-north1 | 3.85 | 2.15 | −44% |
| RTX PRO 6000 | us-central1 | 1.80 | 0.95 | −47% |
| L40S (GPU only; CPU+RAM extra) | eu-north1 | 1.35 + $0.012/vCPU-hr + $0.0032/GiB-hr | 0.65 + half CPU/RAM | GPU −52% |

Marketing page: “Pay up to **35%** less than on-demand rates” (committed). [src: https://nebius.com/prices, retrieved 2026-08-19] No public 1-yr/3-yr table.

L40S **fully loaded** example is **UNVERIFIED** without a preset (GPU $1.35 ≠ instance).

---

### 1.8 Crusoe

First-party page is image-heavy; names did not scrape. Search crawl of the same URL (2026-08-14) mapped:

| GPU | On-demand $/GPU-hr | Spot |
|---|---:|---|
| H200 141GB HGX | 4.29 | Contact sales |
| H100 80GB HGX | 3.90 | Contact sales |
| A100 80GB SXM | 2.30 | Contact sales |
| GB200 / B200 / MI355X | Contact sales | Contact sales |

[src: https://www.crusoe.ai/cloud/pricing, retrieved 2026-08-19; dollar-to-name mapping from crawl 2026-08-14]

Self-serve dedicated endpoints on the same page: H100 **$5.50/hr**, H200 **$6.00/hr** (not the same as instance OD). Do not mix the two.

---

### 1.9 Together AI

Serverless is token-priced (section 4). Dedicated / cluster GPU hours from schema.org on the pricing page: [src: https://www.together.ai/pricing, retrieved 2026-08-19]

| Product | $/GPU-hr |
|---|---|
| Dedicated inference | 6.49–11.95 |
| GPU clusters on-demand | 5.49–9.95 |
| GPU clusters reserved (7–180+ days) | 3.99–9.65 |

Per-SKU H100/H200/B200 split **UNVERIFIED** (page describes “H100, B200” clusters but does not publish a per-GPU table in the fetched HTML).

---

### 1.10 RunPod

First-party. Secure Cloud rates shown in UI; Community Cloud from JSON-LD. Page “Updated July 27, 2026.” [src: https://www.runpod.io/pricing, retrieved 2026-08-19]

| GPU | Secure Cloud $/GPU-hr | Community Cloud $/GPU-hr |
|---|---:|---:|
| B300 288GB | 7.89 | 6.94 |
| B200 180GB | 6.79 | 5.98 |
| H200 141GB | 4.59 | 3.59 |
| H100 SXM 80GB | 3.29 | 2.69 |
| H100 PCIe 80GB | 2.89 | 1.99 |
| H100 NVL 94GB | 3.19 | 2.59 |
| A100 SXM 80GB | 1.59 | 1.39 |
| A100 PCIe 80GB | 1.39 | 1.19 |
| L40S 48GB | 0.99 | 0.79 |
| L4 24GB | 0.49 | 0.44 |

Clusters: H200 SXM **$4.31/hr**, A100 SXM **$1.79/hr**; H100/B200/L40S cluster = contact. Reserved clusters = contact. No public 1-yr/3-yr %.

---

### 1.11 Fireworks (on-demand GPUs)

Not a general GPU cloud; dedicated deployments billed per GPU-second. [src: https://fireworks.ai/pricing, retrieved 2026-08-19]

| GPU | $/hr through 2026-08-31 | $/hr from 2026-09-01 |
|---|---:|---:|
| H100 80GB | 7.00 | 8.00 |
| H200 141GB | 7.00 | 8.00 |
| B200 180GB | 10.00 | 13.00 |
| B300 288GB | 12.00 | 15.00 |
| GB300 288GB | 18.00 | 20.00 |

Region-restricted: **1.5×**.

---

### 1.12 Cross-provider OD $/GPU-hr snapshot (2026-08-19)

Use the **lowest first-party** number in each cell. Aggregators in italics.

| GPU | AWS OD | GCP OD | Azure OD | CoreWeave | Lambda 8× | Nebius | Crusoe | RunPod Secure | Fireworks (to 8/31) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A100 80GB | *3.43* | 5.07 | 3.67 (1×) / 4.10 (8×) | 2.70 | 2.79 | — | 2.30 | 1.59 | — |
| H100 | *6.88* | 11.06 (A3 High) | 12.29 (ND) / 6.98 (NC NVL) | 6.16 | 3.99 | 3.85 | 3.90 | 3.29 | 7.00 |
| H200 | *7.91* | 10.60 | 10.60 | 6.31 | — | 4.50 | 4.29 | 4.59 | 7.00 |
| B200 | *14.24* | N/A OD (CUD/DWS only) | — | 8.60 | 6.69 | 7.15 | Contact | 6.79 | 10.00 |
| GB200 | CB 10.58 (UltraServer) | A4X $ **UNVERIFIED** | 108.16 /inst **GPU count UNVERIFIED** | 10.50 | — | Contact | Contact | — | 18.00 (GB300) |
| L4 | *0.80* (1×) / *1.67* (8×) | 0.71 (g2-4) / 1.00 (g2-96) | **not listed** | — | — | — | — | 0.49 | — |
| L40S | *1.86* (1×) / *3.77* (8×) | — | **not listed** | 2.25 | — | 1.35 GPU-only | — | 0.99 | — |
| MI300X | — | — | 6.00 | — | — | — | — | — | — |
| MI355X | — | — | — | — | — | — | Contact | — | — |

**Calculator default cloud rates (pick one column and date-stamp it).** Suggested default for “≈ $X/month cloud”: **neocloud H100 $3.85–$3.99/GPU-hr** (Nebius / Lambda 8×) vs **hyperscaler H100 $6.88–$12.29**. Do not average them.

---

## 2. On-prem cost model

### 2.1 Purchase price (indicative — NVIDIA does not publish list)

| Class | Per-GPU (street) | 8-GPU node | Source | Trust |
|---|---|---|---|---|
| H100 SXM | **$25k** default in gpu.calc | — | [src: https://nb-qbits.github.io/gpu-calc/, retrieved 2026-08-19] | Planning default only |
| H100 SXM | $25k–$40k | GPUs-only $280k–$320k; complete $350k–$450k | [src: https://www.gmicloud.ai/en/blog/2026-cost-of-renting-or-uying-nvidia-h100-gpus-for-data-centers, retrieved 2026-08-19] | Secondary blog |
| HGX H100 8-GPU system | — | $250k–$350k | [src: https://slyd.com/resources/server-comparison, retrieved 2026-08-19] | Secondary integrator |
| Dell XE9680 8× H100 | — | $249,000 listed | [src: https://networkoutlet.com/products/dell-poweredge-xe9680-ai-gpu-server-8-nvidia-hgx-h100-80gb-sxm, retrieved 2026-08-19] | Reseller listing, config **UNVERIFIED** |
| HGX B200 8-GPU | — | $340k–$500k+ | [src: https://slyd.com/resources/server-comparison, retrieved 2026-08-19] | Secondary |
| H200 / MI300X / L40S node $ | — | **UNVERIFIED** | No first-party list | — |
| NVIDIA H100 / H200 / B200 MSRP | — | **UNVERIFIED** | Not on nvidia.com product pages | — |

**Calculator default:** $25,000 / GPU hardware-only (gpu.calc), **or** $37,500 / GPU fully loaded 8-GPU node if using $300k/node midpoint of the $250k–$350k secondary range. Always show a range.

### 2.2 Node power (IT watts, not facility)

| System | IT power | Source |
|---|---|---|
| H100 SXM TDP | up to **700 W** (configurable) | [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19] |
| H100 NVL TDP | **350–400 W** | same |
| H200 SXM TDP | up to **700 W** | [src: https://www.nvidia.com/en-us/data-center/h200/, retrieved 2026-08-19] |
| H200 NVL TDP | up to **600 W** | same |
| B200 TGP | up to **1,200 W** | [src: https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/, retrieved 2026-08-19] |
| L40S max | **350 W** | [src: https://www.nvidia.com/en-us/data-center/l40s/, retrieved 2026-08-19] |
| MI300X | **750 W** (Dell config table) | [src: https://www.storagereview.com/review/dell-poweredge-xe9680-the-ultimate-ai-powerhouse, retrieved 2026-08-19] — AMD.com fetch failed; treat as secondary |
| DGX H100/H200 | **10.2 kW max** (6× 3.3 kW PSU) | [src: https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html, retrieved 2026-08-19] |
| DGX B200 | **~14.3 kW max** | [src: https://www.nvidia.com/en-us/data-center/dgx-b200/, retrieved 2026-08-19]; [src: https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html, retrieved 2026-08-19] |
| Dell XE9680 | **12.5 kW** (ISM note); ~**11.5 kW** (H100 rack note) | [src: https://www.dell.com/support/manuals/en-us/poweredge-xe9680/xe9680_ism_pub/safety-instructions, retrieved 2026-08-19]; [src: https://infohub.delltechnologies.com/en-us/p/poweredge-xe9680-rack-integration/, retrieved 2026-08-19] |

**Default IT power for an 8-GPU H100/H200 node: 10.2 kW** (DGX). **8-GPU B200 node: 14.3 kW** (DGX B200). L40S 8-GPU: 8 × 350 W + host **UNVERIFIED**; do not invent host watts.

### 2.3 PUE

| Value | What | Source |
|---|---|---|
| **1.54** | Uptime Institute 2025 survey weighted average annual PUE | [src: https://datacenter.uptimeinstitute.com/rs/711-RIA-145/images/2025.Annual.Survey.Report.pdf, retrieved 2026-08-19]; also cited [src: https://datacenters.google/efficiency/, retrieved 2026-08-19] |
| 1.56 | Uptime 2024 survey average | [src: https://www.upsite.com/blog/why-pue-remains-flat-and-what-should-be-done-about-it/, retrieved 2026-08-19] citing Uptime 2024 |
| 1.12 TTM | Google fleet-wide | [src: https://datacenters.google/efficiency/, retrieved 2026-08-19] |
| 1.44 | Uptime 2025, sites ≥20 MW | [src: Uptime 2025 PDF above] |

**Default PUE: 1.54** (industry survey). Optional toggle 1.12 for hyperscale-class sites.

### 2.4 Electricity

US May 2026 average revenue per kWh: residential **18.44¢**, commercial **13.54¢**, industrial **8.71¢**, all-sectors **13.83¢**. [src: https://www.eia.gov/electricity/monthly/update/end-use.php, retrieved 2026-08-19]

**Default: $0.0871 / kWh** (US industrial). Optional commercial $0.1354. gpu.calc uses $0.10. [src: https://nb-qbits.github.io/gpu-calc/, retrieved 2026-08-19]

### 2.5 Colo / rack

Published Equinix / Digital Realty list **UNVERIFIED** (quote-only). Do not invent $/kW-month.

**UNVERIFIED heuristic (do not treat as a measurement):** high-density colo often quoted in the field around $100–$250 per IT-kW per month all-in. Leave the field editable; default **$0** (customer-owned power+shell) or require an input.

### 2.6 Support / maintenance

Vendor hardware support as **% of hardware/year: UNVERIFIED**. No first-party NVIDIA/Dell % found.

**UNVERIFIED heuristic:** 8–15% / year. gpu.calc “Annual opex %” default **0%** (user-entered). [src: https://nb-qbits.github.io/gpu-calc/, retrieved 2026-08-19]

NVIDIA H200 NVL / H100 NVL include a **5-year NVIDIA AI Enterprise** subscription; SXM is “Add-on.” [src: https://www.nvidia.com/en-us/data-center/h200/, retrieved 2026-08-19]; [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19] Dollar price of NVAIE **UNVERIFIED**.

### 2.7 Amortisation

gpu.calc default **5 years**. [src: https://nb-qbits.github.io/gpu-calc/, retrieved 2026-08-19]

GPU generations turn over faster than 5 years; offer **3-year and 5-year** toggles. Residual value **UNVERIFIED** (default $0).

### 2.8 Staffing / ops

**UNVERIFIED.** No first-party “FTE per GPU” published. Leave as an annual $ input. Do not default a headcount.

### 2.9 Red Hat / OpenShift (exists; do not invent $)

Self-managed OpenShift is sold as **core-pair** (2 physical cores or 4 vCPU) or **bare-metal node** (one physical server), Standard 8×5 or Premium 24×7. Discrete GPUs require a separate **AI Accelerator** subscription **per physical device**. Control-plane and infrastructure nodes are included and not counted. [src: https://www.redhat.com/en/resources/self-managed-openshift-subscription-guide, retrieved 2026-08-19]; PDF [src: https://www.redhat.com/rhdc/managed-files/cl-self-managed-openshift-subscription-guide-3202913pr-202601-en.pdf, retrieved 2026-08-19]

Managed OpenShift: “Reserved instances … as little as **$0.076/hour**” footnote is **4 vCPU, 3-year contract, minimum worker nodes** — not a GPU price. [src: https://www.redhat.com/en/technologies/cloud-computing/openshift/pricing, retrieved 2026-08-19]

Where to get real $: ROSA [https://aws.amazon.com/rosa/pricing/](https://aws.amazon.com/rosa/pricing/); ARO [https://azure.microsoft.com/pricing/details/openshift/](https://azure.microsoft.com/pricing/details/openshift/); OpenShift Dedicated on the same Red Hat pricing page; **talk to a Red Hatter** for self-managed list. **Do not put a made-up $/GPU OpenShift line into the calculator.**

### 2.10 TCO formula

Always-on node (GPUs remain powered even at low serving util — the conservative default):

```
P_facility_kW = P_IT_kW × PUE
Power_$/yr    = P_facility_kW × 8760 × elec_$/kWh
Capex_$/yr    = (node_purchase_$) / amort_years
Support_$/yr  = node_purchase_$ × support_frac          # UNVERIFIED default 0
Colo_$/yr     = P_IT_kW × colo_$/kW-mo × 12             # UNVERIFIED default 0
Ops_$/yr      = user input
SW_$/yr       = OpenShift + NVAIE (user / quote)
TCO_$/yr      = Capex_$/yr + Power_$/yr + Support_$/yr + Colo_$/yr + Ops_$/yr + SW_$/yr

TCO_$/GPU-hr(u) = TCO_$/yr / (n_GPU × 8760 × u)
TCO_$/mo(u)     = TCO_$/yr / 12
```

`u` = fraction of hours the GPU is **producing billed work**. Power is **not** scaled by `u` in the conservative model (idle DGX still draws kW). Optional advanced model:

```
P_IT(u) = P_idle + (P_TDP − P_idle) × u
```

`P_idle` **UNVERIFIED** — do not default a made-up idle wattage.

### 2.11 Worked example — 8× H100 node

**Inputs (labelled):**

| Input | Value | Status |
|---|---|---|
| Node purchase | $300,000 | midpoint of $250k–$350k secondary range |
| GPUs | 8 | |
| Amortisation | 5 yr | gpu.calc default |
| P_IT | 10.2 kW | DGX H100/H200 max |
| PUE | 1.54 | Uptime 2025 |
| Electricity | $0.0871 / kWh | EIA industrial May 2026 |
| Support, colo, ops, OpenShift | $0 | not invented |

```
Capex/yr  = 300000 / 5 = $60,000
Power/yr  = 10.2 × 1.54 × 8760 × 0.0871 = $12,026
TCO/yr    = $72,026
TCO/mo    = $6,002
```

| Utilisation u | GPU-hours/yr (8 GPU) | $/GPU-hr | $/mo (whole node) |
|---:|---:|---:|---:|
| 30% | 21,024 | **3.43** | 6,002 |
| 60% | 42,048 | **1.71** | 6,002 |
| 90% | 63,072 | **1.14** | 6,002 |

If support = 12% of capex (**UNVERIFIED**) + colo = $150/kW-mo (**UNVERIFIED**):

```
Support/yr = 36,000
Colo/yr    = 10.2 × 150 × 12 = 18,360
TCO/yr     = 72,026 + 36,000 + 18,360 = $126,386
```

| u | $/GPU-hr with extras |
|---:|---:|
| 30% | 6.01 |
| 60% | 3.01 |
| 90% | 2.00 |

3-year amortisation, capex+power only: Capex/yr $100,000 + $12,026 = $112,026 → **$5.33 / $2.66 / $1.78** per GPU-hr at 30/60/90%.

---

## 3. Crossover (when on-prem beats cloud)

Define crossover utilisation `u*` for a **24/7-owned** node vs **on-demand cloud billed only when running**:

```
u* = TCO_$/yr / (n_GPU × 8760 × r_cloud_$/GPU-hr)
```

Using the **capex+power-only** 5-yr H100 example (`TCO/yr = $72,026`, 8 GPU):

| Cloud comparator | r $/GPU-hr | u* | Hours/yr/GPU to break even |
|---|---:|---:|---:|
| AWS p5 OD | 6.88 | **15%** | 1,309 |
| Azure ND H100 | 12.29 | **8%** | 733 |
| GCP A3 High | 11.06 | **9%** | 814 |
| CoreWeave H100 | 6.16 | **17%** | 1,462 |
| Lambda 8× H100 | 3.99 | **26%** | 2,257 |
| Nebius H100 | 3.85 | **27%** | 2,339 |
| RunPod Secure H100 SXM | 3.29 | **31%** | 2,737 |

With **UNVERIFIED** support+colo (`TCO/yr = $126,386`):

| Cloud comparator | u* |
|---|---:|
| AWS 6.88 | 26% |
| Lambda 3.99 | 45% |
| Nebius 3.85 | 47% |
| RunPod 3.29 | 55% |

**Reserved / committed cloud shifts `u*` up** because you pay closer to 24/7:

| Cloud reserved | Effective $/GPU-hr | vs on-prem 5-yr capex+power at 90% ($1.14) | vs 30% ($3.43) |
|---|---:|---|---|
| AWS p5 3-yr RI $23.777 / 8 | 2.97 | on-prem cheaper at high util | reserved cheaper |
| GCP A3 High 3-yr CUD $38.86 / 8 | 4.86 | on-prem cheaper above ~19% | reserved cheaper at 30% |
| Azure H100 3-yr $43.16 / 8 | 5.40 | on-prem cheaper above ~17% | reserved cheaper at 30% |
| CoreWeave “up to 60%” of $6.16 | ≥ 2.46 | depends on actual contract | |
| Lambda 256-GPU cluster 2wk–1yr | 5.54 | on-prem cheaper above ~16% | |

**Hybrid (own the base, rent the burst)** — same structure as gpu.calc Hybrid:

```
C_hybrid/mo = n_own × TCO_$/GPU-mo + n_burst × r_burst × hours_burst
```

Own the P50/steady replica count; rent CoreWeave/Lambda/RunPod/AWS Capacity Blocks for peaks. Capacity Blocks are the hyperscaler “rent the burst” SKU (H100 $5.191/GPU-hr in us-east-1). [src: https://aws.amazon.com/ec2/capacityblocks/pricing/, retrieved 2026-08-19]

**Duration:** even at 100% util, a **short** project can lose to cloud because unused amortisation is sunk. Simple duration test:

```
months* = node_purchase_$ / (n_GPU × 730 × (r_cloud − r_power_per_GPU-hr))
```

`r_power_per_GPU-hr` = `10.2×1.54×0.0871 / 8` = **$0.171 / GPU-hr** always-on.

Vs AWS $6.88: months* = 300000 / (8 × 730 × 6.709) ≈ **7.6 months** of *continuous* 100% OD equivalent. Vs Lambda $3.99: ≈ **14 months**. This ignores residual value and assumes you would have paid OD the whole time.

OpenShift / NVAIE / colo push `u*` and `months*` **up**. Put them in as quote fields.

---

## 4. API vs self-host (list prices per 1M tokens)

### 4.1 OpenAI (standard, short context)

[src: https://developers.openai.com/api/docs/pricing, retrieved 2026-08-19]

| Model | Input $/1M | Cached in $/1M | Output $/1M |
|---|---:|---:|---:|
| gpt-5.6-sol | 5.00 | 0.50 | 30.00 |
| gpt-5.6-terra | 2.00 | 0.20 | 12.00 |
| gpt-5.6-luna | 0.20 | 0.02 | 1.20 |
| gpt-5.5 | 5.00 | 0.50 | 30.00 |
| gpt-5.4 | 2.50 | 0.25 | 15.00 |
| gpt-5.4-mini | 0.75 | 0.075 | 4.50 |
| gpt-5.4-nano | 0.20 | 0.02 | 1.25 |
| gpt-5.2 | 1.75 | 0.175 | 14.00 |
| gpt-5 / gpt-5.1 | 1.25 | 0.125 | 10.00 |
| gpt-5-mini | 0.25 | 0.025 | 2.00 |
| gpt-5-nano | 0.05 | 0.005 | 0.40 |
| gpt-4.1 | 2.00 | 0.50 | 8.00 |
| gpt-4o | 2.50 | 1.25 | 10.00 |
| gpt-4o-mini | 0.15 | 0.075 | 0.60 |
| text-embedding-3-small | 0.02 | — | — |
| text-embedding-3-large | 0.13 | — | — |

Batch / Flex = 50% of standard on the models listed. Fast mode ≈ 2×. Regional processing +10% for eligible models released on/after 2026-03-05.

### 4.2 Anthropic (API)

[src: https://claude.com/pricing, retrieved 2026-08-19]

| Model | Input $/1M | Output $/1M | Cache write / read |
|---|---:|---:|---|
| Fable 5 | 10 | 50 | 12.50 / 1.00 |
| Opus 5 | 5 | 25 | 6.25 / 0.50 |
| Sonnet 5 | 2 | 10 | 2.50 / 0.20 |
| Haiku 4.5 | 1 | 5 | 1.25 / 0.10 |
| Sonnet 4.6 / 4.5 | 3 | 15 | 3.75 / 0.30 |
| Opus 4.8 / 4.7 / 4.6 / 4.5 | 5 | 25 | 6.25 / 0.50 |
| Opus 4.1 | 15 | 75 | 18.75 / 1.50 |

Batch **−50%**. US-only inference **1.1×**. Fast mode for Opus 5: **2×**. [src: same page]

### 4.3 Google Gemini Developer API (paid standard, through 2026-12-31 where dated)

[src: https://ai.google.dev/gemini-api/docs/pricing, retrieved 2026-08-19]

| Model | Input $/1M | Output $/1M |
|---|---:|---:|
| gemini-3.7-flash / 3.6-flash | 0.75 (then 1.50 from 2027-01-01) | 3.75 (then 7.50) |
| gemini-3.5-flash | 1.50 | 9.00 |
| gemini-3.5-flash-lite | 0.30 | 2.50 |
| gemini-3.1-flash-lite | 0.25 (text) | 1.50 |
| gemini-3-flash-preview | 0.50 (text) | 3.00 |
| gemini-3.1-pro-preview ≤200k | 2.00 | 12.00 |
| gemini-3.1-pro-preview >200k | 4.00 | 18.00 |

Batch / Flex = 50% of standard on listed models. Vertex AI prices **not fetched** — **UNVERIFIED** vs Developer API.

### 4.4 Together (serverless chat)

[src: https://www.together.ai/pricing, retrieved 2026-08-19]

| Model | Input $/1M | Output $/1M |
|---|---:|---:|
| Llama 3.3 70B | 1.04 | 1.04 |
| gpt-oss-120B | 0.15 | 0.60 |
| gpt-oss-20B | 0.05 | 0.20 |
| MiniMax M3 | 0.30 (0.06 cached) | 1.20 |
| DeepSeek V4 Flash 0731 | 0.14 (0.03 cached) | 0.28 |
| DeepSeek V4 Pro | 1.74 (0.20 cached) | 3.48 |
| Qwen3 235B A22B Instruct 2507 FP8 | 0.20 | 0.60 |
| Llama 3 8B Instruct Lite | 0.14 | 0.14 |

### 4.5 Fireworks (serverless standard = in / cached / out)

[src: https://docs.fireworks.ai/serverless/pricing, retrieved 2026-08-19]

| Model | Standard $/1M |
|---|---|
| gpt-oss-120B | 0.15 / 0.015 / 0.60 |
| gpt-oss-20B | 0.07 / 0.035 / 0.30 |
| MiniMax M3 | 0.30 / 0.06 / 1.20 |
| DeepSeek V4 Flash | 0.14 / 0.028 / 0.28 |
| DeepSeek V4 Pro | 1.74 / 0.145 / 3.48 |
| Size fallback <4B / 4–16B / >16B | 0.10 / 0.20 / 0.90 (in=out, no cache rate) |

Batch **50%**.

### 4.6 Groq

[src: https://console.groq.com/docs/models, retrieved 2026-08-19]

| Model | Input $/1M | Output $/1M |
|---|---:|---:|
| openai/gpt-oss-120b | 0.15 | 0.60 |
| openai/gpt-oss-20b | 0.075 | 0.30 |
| qwen/qwen3.6-27b (preview) | 0.60 | 3.00 |
| Llama 3.3 70B | **not on production table** | **UNVERIFIED** (page no longer lists it) |
| groq/compound | **UNVERIFIED** (no $) | — |

### 4.7 Payback (self-host vs API)

```
API_$/day     = (tok_in_day/1e6)×p_in + (tok_out_day/1e6)×p_out
Host_$/day    = n_GPU × r_GPU_hr × 24          # cloud self-host
              # or TCO_$/yr / 365              # on-prem
Save_$/day    = API_$/day − Host_$/day
Payback_days  = Capex_$ / Save_$/day           # only if Save_$/day > 0
```

NVIDIA first-party FAQ (SemiAnalysis InferenceX, April 2026): H100 ≈ **$0.09 / 1M tokens** at 66 TPS/user on GPT-OSS-120B / vLLM; B200 ≈ **$0.02 / 1M tokens** at 55 TPS/user / TensorRT-LLM. [src: https://www.nvidia.com/en-us/data-center/h100/, retrieved 2026-08-19]

Sanity check: OpenAI gpt-oss is not an OpenAI API SKU; Groq/Together/Fireworks gpt-oss-120B is **$0.15 / $0.60**. A 1:3 in:out mix = $0.4875 / 1M blended. Self-host at $0.09/1M wins on tokens; payback is then a function of tokens/day vs the GPU bill, not vs OpenAI gpt-5.x.

---

## 5. Formulas the calculator should implement

### 5.1 Monthly cloud cost

```
hours_mo = 730

# On-demand / spot, billed only while up:
C_cloud_od_mo = n_GPU × r_od × hours_mo × u_up

# Reserved / CUD / Capacity Block / 24-7 node:
C_cloud_rsv_mo = n_GPU × r_rsv × hours_mo

# Mixed:
C_cloud_mo = n_base × r_rsv × hours_mo + n_burst × r_od × hours_burst
```

### 5.2 3-yr / 5-yr on-prem TCO

```
TCO_N(N) = node_$ 
         + N × (Power_$/yr + Support_$/yr + Colo_$/yr + Ops_$/yr + SW_$/yr)
TCO_N_$/yr = TCO_N(N) / N
TCO_N_$/GPU-hr(u) = TCO_N_$/yr / (n_GPU × 8760 × u)
```

### 5.3 Cost per 1M tokens served

```
tok_per_hr = throughput_tok_s × 3600 × u_serve × n_GPU
C_per_1M   = (n_GPU × r_hr × 1e6) / tok_per_hr
           = r_hr × 1e6 / (throughput_tok_s × 3600 × u_serve)
```

`u_serve` is **achieved** serving utilisation (batching), not the commercial `u_up`.

### 5.4 Payback

See §4.7. Require `Save_$/day > 0`; else report “API cheaper at this volume.”

### 5.5 Default constants

| Constant | Default | Source |
|---|---|---|
| hours / month | 730 | [src: https://cloud.google.com/products/compute/pricing/accelerator-optimized, retrieved 2026-08-19] |
| hours / year | 8760 | 365×24 |
| elec $/kWh | 0.0871 | EIA industrial May 2026 [src: https://www.eia.gov/electricity/monthly/update/end-use.php, retrieved 2026-08-19] |
| elec alt | 0.10 | gpu.calc |
| PUE | 1.54 | Uptime 2025 |
| GPU capex | $25,000 | gpu.calc |
| amort years | 3 and 5 | gpu.calc uses 5 |
| 8×H100 P_IT | 10.2 kW | DGX H100/H200 |
| 8×B200 P_IT | 14.3 kW | DGX B200 |
| reserved slider | 1-yr −30%, 3-yr −50% | gpu.calc; **override with provider table when known** |
| support % | 0 (require input) | no primary |
| colo $/kW-mo | 0 (require input) | no primary |
| Cloud H100 default (neocloud) | $3.99 / GPU-hr | Lambda 8× |
| Cloud H100 default (hyperscaler) | $6.88 / GPU-hr | AWS p5 OD aggregator |
| Cloud H100 reserved proxy | $2.97 / GPU-hr | AWS p5 3-yr RI / 8 |

---

## 6. Networking / fabric (brief)

Intra-node NVLink is part of HGX / DGX and is already in the node price.

Budget a **scale-out fabric** when the sizing report needs:

- tensor/pipeline parallel **across nodes**
- multi-node decode or llm-d prefill/decode split across hosts
- training / long-context sync that is latency-bound

Do **not** add IB/RoCE for single-node TP≤8 on one HGX box.

**Indicative fabric capex (secondary — NVIDIA does not list $):** for an 8-node / 64-GPU H100 cluster, one write-up uses Quantum-2 64-port **$50k–$80k** (use ~$65k), ConnectX-7 NDR HCA **$5k–$8k** each, 400G optics **$200–$400**/link → ~**$490k** fabric ≈ **$7.7k / GPU**. [src: https://www.spheron.network/blog/gpu-networking-infiniband-roce-spectrum-x-guide/, retrieved 2026-08-19]

A 512-GPU TCO comparison (secondary) puts InfiniBand **$4.61M** vs Ethernet **$2.37M** (3-year). [src: https://www.vitextech.com/blogs/blog/infiniband-vs-ethernet-for-ai-clusters-effective-gpu-networks-in-2025, retrieved 2026-08-19]

Quantum-2: 64×400 Gb/s or 128×200 Gb/s in 1U. [src: https://www.nvidia.com/en-us/networking/quantum2/, retrieved 2026-08-19] **No $ on the NVIDIA page.**

**Calculator:** optional line `fabric_$/GPU` default **$0** (single node) or **$7,700** (multi-node IB, flagged secondary). RoCE/Spectrum-X typically lower capex; do not invent a RoCE default beyond “budget less than IB.”

CoreWeave 400G dedicated Direct Connect: **$50,000 / mo** (not fabric capex). [src: https://www.coreweave.com/pricing, retrieved 2026-08-19]

---

## Confidence & gaps

**Solid**

- GCP accelerator table (Iowa), including CUD / Spot / DWS.
- Azure Retail Prices API for ND H100/H200, MI300X, NC A100/H100, GB200 instance $.
- CoreWeave, Lambda, Nebius, RunPod, Fireworks GPU-hour cards.
- AWS Capacity Blocks first-party table.
- OpenAI / Anthropic / Gemini / Together / Fireworks / Groq (listed SKUs) token prices.
- H100/H200/L40S TDP; DGX H100 10.2 kW; DGX B200 14.3 kW.
- EIA May 2026 industrial 8.71 ¢/kWh; Uptime 2025 PUE 1.54.
- OpenShift subscription *structure* (core-pair, node, AI Accelerator).
- AWS Savings Plans ceilings (66% / 72%) and June 2025 P4/P5 cut table.

**Shaky**

- AWS On-Demand dollars: DoiT/Vantage, not aws.amazon.com HTML. Cross-checked against each other for p5 ($55.04) and p5en ($63.296).
- Azure H200 OD < H100 OD — API says so; unusual; re-query before publishing a customer number.
- Crusoe name↔price mapping from a crawl, not a clean table.
- Lambda 1× H100 has two prices ($4.29 and $3.29).
- Together cluster $ is a range, not per SKU.
- On-prem purchase $ is reseller/blog/gpu.calc — not NVIDIA list.
- Crossover maths use $300k/node midpoint.

**Not found / UNVERIFIED**

- AWS official On-Demand HTML amounts; p5e OD; most AWS spot and 1-yr RI.
- OCI H100/H200/B200/A100 $ (page down; unit conflict on crawl).
- Azure L4 / L40S / HGX B200.
- GCP A4X / GB200 dollars; GCP L40S.
- MI325X/MI355X cloud OD except Nebius B300 and OCI crawl.
- Colo $/kW, hardware support %, staffing/FTE, NVAIE $, OpenShift self-managed list $.
- IB/RoCE first-party $; idle watts; residual value.
- Groq Llama 3.3 70B (no longer on production price table).
- Vertex AI vs Gemini Developer API parity.

Re-fetch AWS price list, OCI price-list, and Azure L4/B200 before any customer-facing calculator ship.
