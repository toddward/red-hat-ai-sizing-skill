# GPU / accelerator & node catalog (reference for sizing)

Distilled from `research/01-gpu-hardware-catalog.md` (all sources retrieved 2026-08-19). Use dense TFLOPS (NVIDIA datasheets print sparse; dense = sparse ÷ 2, except Blackwell Ultra FP4 where NVIDIA prints both). GB = 10^9 bytes as printed by vendors. Prices: no vendor list prices exist for NVIDIA/AMD data-center GPUs — every price below is a reseller/tracker/analyst figure and is **UNVERIFIED** as list unless noted. Machine-readable copy: `references/gpu-catalog.json`.

## 1. Accelerator table

| Vendor | Name | Form factor | Memory GB (type) | Mem BW TB/s | Dense FP16/BF16 TFLOPS | Dense FP8 TFLOPS | FP4 TFLOPS dense (sparse) | TDP W | Intra-node interconnect | MIG / partition | Status Aug 2026 | Indicative price / GPU (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA | A100 40GB SXM4 | SXM4 (HGX) | 40 (HBM2) | 1.555 | 312 | n/a | n/a | 400 | NVLink 3 600 GB/s; PCIe Gen4 64 GB/s | MIG 7 @ 5 GB | EOL (last orders 2024-04, final ship 2024-12; distributor notice); clouds p4d, ND A100 v4 | UNVERIFIED (street est. 10k–12k) |
| NVIDIA | A100 40GB PCIe | PCIe Gen4 dual-slot | 40 (HBM2) | 1.555 | 312 | n/a | n/a | 250 | NVLink bridge 600 GB/s (2 GPUs); PCIe Gen4 64 GB/s | MIG 7 @ 5 GB | EOL | UNVERIFIED (10k–12k) |
| NVIDIA | A100 80GB SXM4 | SXM4 (HGX/DGX) | 80 (HBM2e) | 2.039 | 312 | n/a | n/a | 400 (CTS 500) | NVLink 3 600 GB/s (NVSwitch); PCIe Gen4 64 GB/s | MIG 7 @ 10 GB | EOL; clouds p4de, ND96amsr_A100_v4, a2-ultragpu | UNVERIFIED (15k–17k) |
| NVIDIA | A100 80GB PCIe | PCIe Gen4 dual-slot | 80 (HBM2e) | 1.935 | 312 | n/a | n/a | 300 | NVLink bridge 600 GB/s; PCIe Gen4 64 GB/s | MIG 7 @ 10 GB | EOL | UNVERIFIED (15k–17k) |
| NVIDIA | H100 80GB SXM5 | SXM5 (HGX/DGX) | 80 (HBM3) | 3.35 | 989 | 1,979 | n/a | up to 700 | NVLink 4 900 GB/s; 8-GPU NVSwitch 7.2 TB/s; PCIe Gen5 128 GB/s | MIG 7 @ 10 GB | end-of-sale phase (DGX H100 last buy 2025-01-25; OEM HGX H100 SKUs obsolete); widely available in clouds | UNVERIFIED (street 25k–40k; 8-GPU board ≈216k) |
| NVIDIA | H100 80GB PCIe | PCIe Gen5 dual-slot | 80 (HBM2e) | 2.0 | 756 | 1,513 | n/a | 300–350 | NVLink 4 bridge 600 GB/s (2 GPUs); PCIe Gen5 128 GB/s | MIG 7 @ 10 GB | end-of-sale phase (LTB date UNVERIFIED) | UNVERIFIED (25k–30k) |
| NVIDIA | H100 NVL | PCIe Gen5 dual-slot | 94 (HBM3) | 3.9 | 835 | 1,671 | n/a | 350–400 | NVLink bridge 600 GB/s (2-way); PCIe Gen5 128 GB/s | MIG 7 @ 12 GB | EOL announced: LTB 2025-11-01, final ship 2026-06-15 (reseller bulletin); Azure NC H100 v5 | UNVERIFIED (≈29k) |
| NVIDIA | H200 141GB SXM | SXM5 (HGX 4–8 GPU/DGX) | 141 (HBM3e) | 4.8 | 989 | 1,979 | n/a | up to 700 | NVLink 4 900 GB/s; 8-GPU NVSwitch; PCIe Gen5 128 GB/s | MIG 7 @ 18 GB | shipping (p5e/p5en, a3-ultra, ND H200 v5, OCI H200.8) | UNVERIFIED (8-GPU board 308k–315k ≈ 38.5k–39k/GPU) |
| NVIDIA | H200 NVL | PCIe Gen5 dual-slot air | 141 (HBM3e) | 4.8 | 835 (2024 datasheet: 989) | 1,671 (2024 datasheet: 1,979) | n/a | up to 600 | NVLink bridge 900 GB/s 2- or 4-way; PCIe Gen5 128 GB/s | MIG 7 @ 16.5 GB (2024: 18 GB) | shipping (XE7745, DL380a Gen12, SYS-521GE) | ≈31k–36k reseller/OEM list |
| NVIDIA | H20 (China) | SXM (HGX 8-way) | 96 (HBM3) | 4.0 (press) | 148 (press) | 296 (press) | n/a | 400 (press) | NVLink 900 GB/s (press) | MIG 7 | effectively discontinued (US licence Apr 2025, production halt Aug 2025); B30A successor pending approval; specs from press, no NVIDIA datasheet | UNVERIFIED (press 12k–14k); China-only |
| NVIDIA | L4 | PCIe Gen4 x16 1-slot LP | 24 (GDDR6) | 0.30 | 121 | 242 | n/a | 72 | PCIe Gen4 64 GB/s; no NVLink | none | shipping (g6, g2) | ≈2k–3.2k tracker; UNVERIFIED as list |
| NVIDIA | L40S | PCIe Gen4 x16 dual-slot | 48 (GDDR6 ECC) | 0.864 | 362 | 733 | n/a | 350 | PCIe Gen4 64 GB/s; no NVLink | none | shipping (g6e, OCI L40S.4) | ≈7.6k reseller (market ≈9.5k); UNVERIFIED as list |
| NVIDIA | RTX PRO 6000 Blackwell Server Ed. | PCIe Gen5 x16 dual-slot air / 1-slot liquid | 96 (GDDR7 ECC) | 1.597 | 500 (inferred = ½ of "1 PFLOP") | 1,000 (inferred) | 2,000 (4,000) | up to 600 | PCIe Gen5 128 GB/s P2P; no NVLink | MIG 4 | shipping (g7e, g4, NC RTXPRO6000 v6, OCI RTXPRO.8) | ≈13.8k–15k (CDW 13,825 snippet; Newegg 14,999) indicative |
| NVIDIA | B200 (HGX B200) | SXM6 (HGX 8-GPU) | 180 (HBM3e) | 8.0 | 2,250 | 4,500 | 9,000 (18,000) | 1,000 | NVLink 5 1.8 TB/s; 8-GPU NVSwitch 14.4 TB/s; PCIe Gen5 128 GB/s | MIG 7 @ 23 GB | shipping (p6-b200, a4, OCI B200.8; DGX B200) | UNVERIFIED (CEO est. 30k–40k Mar 2024; aggregator 30k–50k) |
| NVIDIA | B300 / Blackwell Ultra (HGX B300) | SXM (HGX 8-GPU) | **262 usable** for sizing (NVIDIA HGX/DGX B300 print 2.1 TB per 8; OCI 263 GB, AWS 268 GiB); 288 physical per OEMs/DGX user guide (HBM3e) | 8.0 | 2,250 | 4,500 | HGX board 13,500 (18,000); chip 15,000 (20,000) | chip up to 1,400; HGX boards 1,100–1,200 | NVLink 5 1.8 TB/s; 14.4 TB/s; PCIe Gen6 256 GB/s; 8× ConnectX-8 800 Gb/s on board | MIG yes per NVIDIA blog; not in MIG docs table | shipping (p6-b300, OCI B300.8, DGX B300) | UNVERIFIED (aggregator 37.5k–43.75k) |
| NVIDIA | GB200 (per GPU, NVL72) | Grace+2×B200 superchip; 72-GPU liquid rack | 186 (HBM3e) | 8.0 | 2,500 | 5,000 | 10,000 (20,000) | configurable up to 1,200 | NVLink 5 1.8 TB/s; 72-GPU domain 130 TB/s; NVLink-C2C | MIG 7 | shipping (p6e-gb200, a4x, ND GB200 v6, OCI GB200.4) | UNVERIFIED (rack ≈3M analyst; 2.8M–3.4M press; superchip 60k–70k) |
| NVIDIA | GB300 (per GPU, NVL72) | Grace+Blackwell Ultra; 72-GPU rack | 288 (HBM3e) | 8.0 | 2,500 | 5,000 | 15,000 (20,000) | up to 1,400 | NVLink 5 1.8 TB/s; 130 TB/s; PCIe Gen6; ConnectX-8 800 Gb/s per GPU | MIG yes per blog | shipping ("Available Now"; ND GB300 v6, P6e-GB300, a4x-max, OCI GB300.4) | UNVERIFIED (press ≈6M–6.5M/rack) |
| NVIDIA | Rubin (VR200 / HGX Rubin NVL8) | SXM or Vera-Rubin superchip | 288 (HBM4) | 22 | 2,000 (prelim) | 8,750 (prelim) | NVFP4 50,000 sparse inference / 35,000 training | UNVERIFIED | NVLink 6 3.6 TB/s; 8-GPU 28.8 TB/s or 72-GPU 260 TB/s; ConnectX-9 1.6 Tb/s per GPU | UNVERIFIED | announced/ramping: "available from partners H2 2026", "production shipments ... this fall"; no cloud/OEM GA as of 2026-08-19; Rubin Ultra/Kyber reported delayed to 2028 | UNVERIFIED (press 5M–7M/rack) |
| AMD | Instinct MI300X | OAM (UBB 8-way) | 192 (HBM3) | 5.3 | 1,307 | 2,615 | n/a | 750 | Infinity Fabric 7×128 GB/s = 896 GB/s; PCIe Gen5 x16 | SR-IOV 8; SPX/DPX/CPX, NPS1/2/4 | shipping (ND MI300X v5, OCI MI300X.8, XE9680, SR685a V3) | UNVERIFIED (press est. 10k–15k) |
| AMD | Instinct MI325X | OAM | 256 (HBM3E) | 6.0 | 1,307 | 2,615 | n/a | 1,000 | IF 7×128 GB/s = 896 GB/s; PCIe Gen5 | SR-IOV 8 | shipping (Supermicro AS-8126GS) | UNVERIFIED |
| AMD | Instinct MI350X | OAM, air | 288 (HBM3E) | 8.0 | 2,300 | 4,600 | MXFP4 9,200 / MXFP6 9,200 | 1,000 | IF 7×153.6 GB/s (≈1,075 GB/s); 8-GPU P2P 1,194.8 GB/s | SR-IOV 8 (8×36 GB) | shipping (launched 2025-06-12) | UNVERIFIED |
| AMD | Instinct MI355X | OAM, liquid | 288 (HBM3E) | 8.0 | 2,500 | 5,000 | MXFP4 10,100 / MXFP6 10,100 | 1,400 | IF 7×153.6 GB/s; P2P 1,194.8 GB/s | SR-IOV yes | shipping (OCI MI355X.8, HPE XD685, Dell XE9785L) | UNVERIFIED |
| AMD | Instinct MI350P (PCIe, new Jul 2026) | PCIe 5.0 x16 dual-slot | 144 (HBM3E) | 4.0 | 1,150 | 2,300 | 4,600 | 600 (450 cfg) | PCIe only | SR-IOV | launched 2026-07-23 | UNVERIFIED |
| AMD | Instinct MI455X (MI400/Helios) | EAM, DLC; 72-GPU Helios rack | 432 (HBM4) | 23.3 (Helios page 19.6) | 5,000 | 20,100 | MXFP4 40,300 | UNVERIFIED | UALoE 3.6 TB/s; rack 260 TB/s scale-up | SR-IOV | launched 2026-07-23; volume 2H 2026; not generally shipping | UNVERIFIED |
| Intel | Gaudi 3 HL-325L (OAM) | OAM 2.0 | 128 (HBM2e) + 96 MB SRAM | 3.7 | ≈1,678 (whitepaper; press 1,835) | ≈1,678 | n/a | 900 | 24×200 GbE RoCE on-chip (21 scale-up, 3 scale-out); PCIe Gen5 x16 | none (passthrough only) | shipping (XE9680 Gaudi 3, SYS-822GA-NGR3); Falcon Shores cancelled | 125,000 per 8-card+UBB kit = ≈15,625 (Intel-published) |
| Intel | Gaudi 3 HL-338 (PCIe) | PCIe 5.1 FH dual-slot | 128 (HBM2e) | 3.7 | same | same | n/a | 600 | PCIe 5.0 x16; 4-card bridge "900 GB/s" | none | shipping | UNVERIFIED |

Precision / partition facts per row live in `references/gpu-catalog.json`: `partitioning` (MIG profile, AMD SR-IOV/CPX, or none — `mig` is true only for NVIDIA MIG-capable parts), `nvlink_domain_gpus` (8 HGX NVSwitch / AMD IF mesh / Gaudi RoCE all-to-all; 2 bridged PCIe pair; 1 no NVLink; 72 NVL72), `supports_fp8_kv`, `supported_weight_precisions` (NVFP4 Blackwell-only; INT8 W8A8 T4→Hopper not Blackwell; AMD no NVFP4, MXFP4 on CDNA4 only; Ampere FP8 weight-only and no FP8 KV; Gaudi FP8 via `fp8_inc`). GB200/GB300 rows use 4 GPUs per node (tray/VM) with a 72-GPU NVLink domain; B300 `memory_gb` = 262 usable.

## 2. Standard node shapes

| Node | Accelerators → total GPU mem | Host CPU | Host RAM | Local NVMe | NICs (compute fabric) | Power / RU |
|---|---|---|---|---|---|---|
| DGX H100 | 8× H100 SXM → 640 GB; 4× NVSwitch | 2× Xeon 8480C 56 c (112 c) | 2 TB | OS 2×1.92 TB M.2; 8×3.84 TB U.2 | 8× ConnectX-7 400 Gb/s (1/GPU) + 2 dual-port CX-7 | 10.2 kW / 8U |
| DGX H200 | 8× H200 → 1,128 GB | 2× Xeon 8480C | 2 TB | same | 8× CX-7 400 Gb/s | 10.2 kW (CTS 14.3) / 8U |
| DGX B200 | 8× B200 → 1,440 GB; 14.4 TB/s NVSwitch | 2× Xeon 8570 (112 c) | 2 TB → 4 TB | 8×3.84 TB U.2 | 8× CX-7 400 Gb/s + 2× BlueField-3 | ~14.3 kW / 10U |
| DGX B300 | 8× B300 → 2.1 TB (page) / 2.3 TB (guide) | 2× Xeon 6776P (128 c) | 2 TB → 4 TB | 8×3.84 TB E1.S | 8× ConnectX-8 800 Gb/s + 2× BF-3 | ~14–14.5 kW / 10U |
| Dell XE9680 (6U air) | 8× HGX H100/H200 (640/1,128 GB), MI300X (1,536), Gaudi 3 (1,024) | 2× 5th-Gen Xeon ≤64 c | 4 TB | 8× 2.5" or 16× E3.S (122.88 TB) | 10× PCIe5 x16 (8 GPU-side) | 6× 2.8/3.2 kW |
| Dell XE9680L / XE9685L (4U DLC) | 8× HGX H200 or B200 (1,440 GB) | 2× Xeon ≤64 c / 2× EPYC 9005 ≤192 c | 4 TB / 3 TB | 8× U.2 | 12× PCIe5 x16 | 6× 3 kW |
| Dell XE9780 / XE9785L | 8× HGX B300 (Dell "270 GB" → 2,160 GB) or B200; XE9785L also 8× MI355X (2,304 GB) | Xeon 6 ≤86 c / EPYC 9005 ≤192 c | 4 TB / 6 TB | 16× E3.S | embedded 8× CX-8 800G | 12× 3.2 kW / 33 kW shelf |
| Dell XE8640 (4U) | 4× HGX H100 → 320 GB | 2× Xeon ≤56/64 c | 4 TB | 8× NVMe | 4× PCIe5 x16 | 4× 2.8 kW |
| Dell XE7745 (4U PCIe) | 8× DW PCIe ≤600 W: H200 NVL (1,128 GB), RTX PRO 6000 (768), H100 NVL, L40S (384); or 16× L4 | 2× EPYC 9005 ≤192 c | 3 TB | 8× E3.S | 8× PCIe5 x16 + OCP | ≤8× 3.2 kW |
| HPE XD685 (5U DLC/6U air) | 8× HGX H200 / B200 / B300 (2,304 GB) / MI355X (2,304) | 2× EPYC 9005 ≤96 c | 3–6 TB | 8× E3.S | 8× HHHL x16 GPU-attached + 4 FHHL; CX-7 400G, CX-8 800G | 12× 3 kW |
| HPE Cray XD670 (5U) | 8× HGX H100 (obsolete) / H200 (1,128 GB) | 2× Xeon ≤64 c | ≤4 TB | 8× U.2 | 8× PCIe5 HHHL (NDR/Slingshot) + 4 | 6× 3–3.6 kW |
| HPE XD690 (10U air) | 8× HGX B300 → 2,304 GB | 2× Xeon 6776P/6767P 64 c | 2–4 TB | 8× E1.S | 8× CX-8 800G embedded | 12× 3.2 kW; 14.3 kW cont. |
| HPE DL380a Gen12 (4U PCIe) | ≤10 DW PCIe: RTX PRO 6000 (8 → 768 GB), H200 NVL (8 → 1,128; 10 → 1,410), H100 NVL, L40S, L4 | 2× Xeon 6 ≤144 c | 8 TB | 8× SFF / 16× E3.S | 6× PCIe5 x16 + 2 OCP | 5–8× 2.4/3.2 kW |
| Lenovo SR680a V3 (8U) | 8× H100/H200 (withdrawn) or B200 (1,440 GB) | 2× 5th-Gen Xeon ≤64 c | 4 TB | 16× NVMe | 8× front x16 GPU-direct (CX-7 400G) | 8× 2.6/3.2 kW |
| Lenovo SR780a V3 (5U DWC) | 8× H100/H200/B200 | 2× Xeon ≤64 c | 4 TB | 12× 2.5" | 8× front x16 | 8× 2.6/3.2 kW |
| Lenovo SR685a V3 (8U) | 8× H100/H200/MI300X (1,536 GB) | 2× EPYC 9004/9005 ≤128 c | 3 TB | 16× NVMe | 8× x16 400 Gb/s | 8× 2.6 kW |
| Lenovo SR680a V4 (8U) | 8× HGX B300 288 GB 1,100 W → 2,304 GB | 2× Xeon 6700P ≤86 c | 4 TB | 8× NVMe | 8× OSFP 800G (CX-8) + 4 x16 | 8× 3.2 kW |
| Lenovo SR675 V3 (3U) | 4× HGX H100/H200 SXM (320/564 GB) or 4–8 DW PCIe | 2× EPYC 9004/9005 | 3–6 TB (sources differ) | 4–8 NVMe | ≤14 PCIe; SXM: 2× 400/800G OSFP | 4× 1.8–2.6 kW |
| Supermicro SYS-821GE-TNHR (8U) | 8× HGX H100/H200 | 2× Xeon ≤64 c | 4–8 TB | 12–16× NVMe | 8× x16 LP 1:1 GPU:NIC + 2 FHHL | 6× 3 kW |
| Supermicro SYS-A21GE-NBRT / 822GS-NBRT / 422GA-NBRT-LCC | 8× HGX B200 (1,440 GB) | Xeon ≤64 c / 6700 86 c / 6900P 128 c | 4–8 TB / 6 TB | 8–10× NVMe | 8× x16 LP 1:1 + 2 FHHL | 6× 5.25–6.6 kW / 4× 6.6 kW |
| Supermicro SYS-822GS-NB3RT / AS-8126GS-NB3RT (8U) | 8× HGX B300 → 2.3 TB | Xeon 6700 86 c / EPYC 9005 | 4–8 / 6 TB | 8× E1.S | 8× integrated CX-8 800G | 6× 6.6 kW |
| Supermicro SYS-421GU-TNXR (4U) | 4× HGX H100/H200 (320/564 GB), no NVSwitch | 2× Xeon ≤56 c | 8 TB | 6× NVMe | 8× x16 LP | 4× 3 kW |
| Supermicro SYS-521GE-TNRT (5U PCIe) | 8 DW/10 SW: H100/H200 NVL, L4, L40S, RTX PRO 6000 | 2× Xeon ≤64 c | 4–8 TB | 8–16 NVMe | 13× PCIe5 x16 | 4× 2.7 kW |
| AMD MI300X 8-OAM: Supermicro AS-8125GS-TNMR2 / Lenovo SR685a V3 / Dell XE9680 | 8× MI300X → 1,536 GB; IF full mesh 896 GB/s | 2× EPYC 9004/9005 (or Xeon on Dell) | 3–6 TB | 8–16× NVMe | 8× PCIe5 x16 GPU-direct (CX-7 400G) | 6–8× 2.6–3 kW |
| AMD MI325X/MI350X/MI355X 8-OAM: Supermicro AS-8126GS-TNMR, AS-4126GS-NMR-LCC, AS-A126GS-TNMR; HPE XD685; Dell XE9785L | 8× → 2,048 / 2,304 GB | 2× EPYC 9005 ≤192 c | 6 TB | 8× NVMe | 8× PCIe5 x16 LP + 2 FHHL (400G) | 6× 5.25 kW / 4–6× 6.6 kW |
| Intel Gaudi 3 8-OAM: Supermicro SYS-822GA-NGR3 / Dell XE9680 | 8× Gaudi 3 → 1,024 GB; 21× 200 GbE/card all-to-all | 2× Xeon 6900P ≤128 c / Xeon ≤64 c | 6 TB / 4 TB | 8× NVMe | 6× OSFP 800G scale-out from baseboard | 8× 3 kW / 6× 3 kW |

### Cloud instance map (on-demand USD/hr indicative; UNVERIFIED where no public row)

| Cloud instance | GPUs | Host CPU (vCPU) | RAM | Local NVMe | NICs / fabric | USD/hr | ≈ on-prem shape |
|---|---|---|---|---|---|---|---|
| AWS p4d / p4de.24xlarge | 8× A100 40 / 80 GB | Xeon 8275CL (96) | 1,152 GiB | 8×1 TB | 400 Gbps EFA | 21.96 / 27.45 | HGX A100 |
| AWS p5.48xlarge | 8× H100 | EPYC 7R13 (192) | 2,048 GiB | 8×3.84 TB | 3,200 Gbps EFA | 55.04 | HGX H100 |
| AWS p5e / p5en.48xlarge | 8× H200 | EPYC 7R13 / Xeon SPR (192) | 2 TiB | 8×3.84 TB | 3,200 Gbps EFA(v3) | UNVERIFIED / 63.30 | HGX H200 |
| AWS p6-b200.48xlarge | 8× B200 (179 GiB) | Xeon EMR (192) | 2,048 GiB | 8×3.84 TB | 3.2 Tbps EFAv4 (8×400) | 113.93 | HGX B200 |
| AWS p6-b300.48xlarge | 8× B300 (268 GiB) | Xeon EMR (192) | 4,096 GiB | 8×3.84 TB | 6.4 Tbps EFAv4 | 142.42 | HGX B300 |
| AWS p6e-gb200 (u-p6e-gb200x72) | 4× B200/VM; 72/UltraServer | Grace (144/VM) | 960 GiB/VM | 3×7.5 TB/VM | 400 Gbps/GPU | CB 761.90/72-GPU-hr | GB200 NVL72 |
| AWS P6e-GB300 | 72× B300 ≈20 TB | — | — | — | — | UNVERIFIED | GB300 NVL72 |
| AWS g6 / g6e / g7e.48xlarge | 8× L4 / 8× L40S / 8× RTX PRO 6000 | EPYC 7R13 / Xeon EMR (192) | 768 / 1,536 / 2,048 GiB | 8×940 GB / 4×1.9 TB / 4×3.8 TB | 100 / 400 / 1,600 Gbps | 13.35 / 30.13 / 33.14 | PCIe GPU server |
| GCP a3-highgpu-8g / a3-megagpu-8g | 8× H100 | Xeon SPR (208) | 1,872 GB | 6,000 GiB | 1,000 Gbps TCPX / 1,800 Gbps TCPXO | 88.49 / 93.40 | HGX H100 |
| GCP a3-ultragpu-8g | 8× H200 | Xeon EMR (224) | 2,952 GB | 12,000 GiB | 3,200 Gbps RoCE (8× CX-7) + 400 | 84.81 | HGX H200 |
| GCP a4-highgpu-8g | 8× B200 | Xeon EMR (224) | 3,968 GB | 12,000 GiB | 3,200 Gbps RoCE + 400 | OD n/a; Flex 64.44, Spot 39.63 | HGX B200 |
| GCP a4x-highgpu-4g / a4x-maxgpu-4g-metal | 4× B200 / 4× B300 + 2 Grace per VM; 72 per domain | Grace (140 / 144) | 884 / 960 GB | 12,000 GiB | 1,600 (4× CX-7) / 3,200 Gbps (4× CX-8) | UNVERIFIED | GB200 / GB300 NVL72 |
| GCP a2-ultragpu-8g / g2-standard-96 / g4-standard-384 | 8× A100 80 / 8× L4 / 8× RTX PRO 6000 | Cascade Lake (96) / (96) / EPYC Turin (384) | 1,360 / 384 / 1,440 GB | ≤3,000 / ≤3,000 / ≤12,000 GiB | 100 / 100 / 400 Gbps | 40.55 / 8.00 / 36.00 | HGX A100 / PCIe |
| Azure ND96asr_v4 / ND96amsr_A100_v4 | 8× A100 40 / 80 GB | EPYC 7V12 (96) | 900 / 1,900 GiB | 6,000 / 6,400 GiB | 8× 200 Gb/s HDR IB | 27.20 / 32.77 | HGX A100 |
| Azure ND96isr_H100_v5 / ND96isr_H200_v5 | 8× H100 / 8× H200 | Xeon SPR (96) | 1,900 / 1,850 GiB | 28 TiB NVMe | 8× 400 Gb/s Quantum-2 IB | 98.32 / 84.80 | HGX H100 / H200 |
| Azure ND128isr_NDR_GB200_v6 / ND128isr_GB300_v6 | 4× GB200 / 4× B300 + 2 Grace per VM; 18 VMs/rack | Grace (128) | 900 / 864 GiB | 16 TiB | 4× 400 / 4× 800 Gb/s IB per VM | 108.16 / UNVERIFIED | GB200 / GB300 NVL72 |
| Azure NC40ads/NC80adis_H100_v5; NC288ds_xl_RTXPRO6000BSE_v6; ND96isr_MI300X_v5 | 1–2× H100 NVL; 2× RTX PRO 6000; 8× MI300X | Genoa (40/80); Granite Rapids (288); SPR (96) | 320/640; 1,032; 1,850 GiB | 3.5/7.2 TiB; 12.8 TiB; 28 TB | 40/80 Gbps; 180 Gbps; 8× 400 Gb/s IB | 6.98/13.96; 11.00; — | PCIe / MI300X 8-OAM |
| OCI BM.GPU.H100.8 / H200.8 / B200.8 / B300.8 | 8× H100 / H200 / B200 / B300 (263 GB) | 2× Xeon 8480+ (112 OCPU) / 8592+ (128 OCPU) | 2,048 / 3,072 / 4,096 / 4,096 GB | 16× / 8× 3.84 TB | 3.2 Tb/s RDMA (B300: 8× 800 = 6.4) | 10 / 10 / 14 / 15 per GPU-hr | HGX |
| OCI BM.GPU.GB200.4 / GB300.4; MI300X.8 / MI355X.8; L40S.4; RTXPRO.8 | 4× B200/B300 + Grace; 8× MI300X / MI355X; 4× L40S; 8× RTX PRO 6000 | Grace 144 OCPU; Xeon 8480+ / EPYC; Xeon | 960 GB; 2,048 / 3,072 GB; 1,024; 3,072 | 4×7.68 TB; 8×3.84 / 7.68 TB | 4× 400 Gb/s; 8× 400 Gb/s RDMA | 16 / 18; —; 3.50; 4.50 per GPU-hr | NVL72 / MI 8-OAM / PCIe |

Per-GPU fabric norm: A100 200 Gb/s (Azure; AWS p4d 50); H100/H200/B200/GB200 400 Gb/s; B300/GB300 800 Gb/s (ConnectX-8); Rubin 1.6 Tb/s (announced).

## 3. Which GPU for which job

### 3a. Memory- vs compute-bound (ops:byte = dense BF16 TFLOPS ÷ HBM TB/s)

| Accelerator | ops:byte BF16 / FP8 | FP4 | Best fit |
|---|---|---|---|
| A100 80GB | 153 / n/a | no | legacy; small-model replicas |
| H100 SXM | 295 / 591 | no | balanced; FP8 prefill-heavy |
| H200 SXM | 206 / 412 | no | decode/latency, long context (1.43× H100 BW, 1.76× memory, same compute) |
| B200 | 281 / 563 | 9 PF | both; FP4 doubles effective throughput; decode ≈2.4× H100 |
| B300 | 281 / 563 | 13.5–15 PF | KV-heavy reasoning/agentic decode (288 GB), FP4 |
| MI300X / MI325X | 247 / 493; 218 / 436 | no | memory-heavy decode; 70B BF16 on one GPU |
| MI355X | 313 / 625 | 10.1 PF MXFP4 | Blackwell-class alternative, 288 GB |
| Gaudi 3 | 454 / 454 | no | compute-rich, bandwidth-poor: batch inference, training |
| RTX PRO 6000 SE | 313 / 625 | 2 PF | cheapest 96 GB; FP4/FP8 small–medium models; MIG 4 |
| L40S | 419 / 838 | no | small models, compute-bound prefill, batch |
| L4 | 403 / 807 | no | tiny models, embeddings, low power |

Decode at low concurrency is bandwidth-bound (~1–2 FLOP/byte): tok/s per GPU ≈ HBM BW ÷ weight bytes. It turns compute-bound only when batched decode tokens approach the ops:byte ratio (≈200–450 concurrent tokens); size prefill-heavy jobs (RAG long prompts, batch summarisation, embeddings) on dense FP8/FP4 TFLOPS, chat/agent/coding on bandwidth and KV headroom.

### 3b. Single-node fit thresholds (weights only)

Method = the calculator rule (`size.py`): usable = `gpu-memory-utilization` **0.90** × capacity (vLLM upstream default is 0.92; the calculator and RHOAI examples use 0.90); KV pool = usable − weights (framework overhead 0 unless profiled). Bytes/param = observed safetensors ratios, which size.py uses: BF16 **2.0**, FP8 **1.05**, INT4 / W4A16 / MXFP4 **0.56**, NVFP4 **0.58**. **Tight** = KV pool ≥ 0.10 × capacity (weights ≤ 0.80 × cap; batch 1–few at 8–16k). **Comfortable** = KV pool ≥ half the usable budget (≥ 0.45 × cap; weights ≤ 0.45 × cap; production concurrency). Translate pool → requests with measured KV/request: Llama-3.3-70B 16k BF16 KV = 5.37 GB/request; gpt-oss-120b 131k = 4.84 GB (size.py worked examples). B300 = 262 GB usable.

| Config | Cap GB | Usable @0.90 | Tight max params BF16 / FP8 / INT4 | Comfortable BF16 / FP8 / INT4 | Examples (weights from §4a of report; FP8 ×1.05, INT4 ×0.56 where not measured) |
|---|---|---|---|---|---|
| 1× L4 | 24 | 21.6 | 9.6B / 18B / 34B | 5.4B / 10B / 19B | Llama-3.1-8B BF16 (16 GB → 5.6 GB pool) tight; gpt-oss-20b MXFP4 (13.8 GB) tight; Granite-4.0-h-micro (6.4 GB) comfortable |
| 1× L40S | 48 | 43.2 | 19B / 37B / 69B | 11B / 21B / 39B | 8B BF16 comfortable; Qwen3-32B FP8 (34 GB → 9 GB pool) tight; Mistral-Small-24B BF16 (48 GB) does NOT fit → FP8 (≈25 GB) tight |
| 1× RTX PRO 6000 | 96 | 86.4 | 38B / 73B / 137B | 22B / 41B / 77B | Qwen3-32B BF16 (65.5 → 21 GB pool) tight; gpt-oss-120b (65 → 21 GB) tight; Llama-3.3-70B FP8 (73 → 13 GB, ≈2×16k requests) tight; 70B INT4 (39.5) comfortable |
| 1× H100 80GB | 80 | 72 | 32B / 61B / 114B | 18B / 34B / 64B | gpt-oss-120b (65 → 7 GB pool) tight; Qwen3-32B BF16 (65.5 → 6.5 GB) marginal; **Llama-3.3-70B FP8 (73 GB) does NOT fit 1×H100 with useful KV** → 2× H100 TP2, or INT4 (39.5 → 32 GB pool) comfortable |
| 1× H100 NVL 94GB | 94 | 84.6 | 38B / 72B / 134B | 21B / 40B / 76B | 70B FP8 (73 → 12 GB pool, ≈2×16k requests) tight |
| 1× Gaudi 3 | 128 | 115 | 51B / 98B / — (INT4 UNVERIFIED) | 29B / 55B / — | 70B FP8 (73 → 42 GB pool) comfortable-ish; 70B BF16 no |
| 1× H200 | 141 | 127 | 56B / 107B / 201B | 32B / 60B / 113B | 70B FP8 (73 → 54 GB pool, ≈10×16k requests) comfortable-ish; 70B BF16 (141) does NOT fit → 2× H200; Llama-4-Scout FP8 (115 → 12 GB) tight |
| 1× B200 | 180 | 162 | 72B / 137B / 257B | 40B / 77B / 145B | 70B BF16 (141 → 21 GB pool) tight; Scout FP8 (115 → 47 GB) comfortable-ish; Qwen3-235B INT4 (≈132) tight |
| 1× MI300X | 192 | 173 | 77B / 146B / 274B | 43B / 82B / 154B | 70B BF16 (141 → 32 GB) tight; 70B FP8 (73 → 100 GB) comfortable |
| 1× MI325X | 256 | 230 | 102B / 195B / 366B | 58B / 110B / 206B | Scout BF16 (217 → 13 GB) tight; 70B BF16 comfortable |
| 1× B300 (262 usable) / MI355X (288) | 262 / 288 | 236 / 259 | 105B / 200B / 374B; 115B / 219B / 411B | 59B / 112B / 210B; 65B / 123B / 231B | Scout BF16 (217 → 19 / 42 GB pool) tight; Qwen3-235B FP8 (≈247 GB) does NOT fit either with useful KV → 2 GPUs |
| 2× H100 (TP2) | 160 | 144 | 64B / 122B / 229B | 36B / 69B / 129B | 70B FP8 (73 → 71 GB pool) comfortable; 70B BF16 (141 → 3 GB) does NOT fit → 4× H100 |
| 4× H100 (TP4) | 320 | 288 | 128B / 244B / 457B | 72B / 137B / 257B | 70B BF16 (141 → 147 GB) comfortable; Scout BF16 (217 → 71 GB) tight-to-comfortable |
| 8× H100 (TP8) | 640 | 576 | 256B / 488B / 914B | 144B / 274B / 514B | 405B FP8 (410–487 → 89–166 GB pool) tight; 405B BF16 (812) does NOT fit; Qwen3-235B BF16 (470 → 106 GB) tight; DeepSeek-V3/R1 FP8 (689) does NOT fit → INT4 (371 → 205 GB) tight-to-comfortable; Maverick FP8 (≈422) tight |
| 8× H200 | 1,128 | 1,015 | 451B / 859B / 1.6T | 254B / 483B / 906B | 405B BF16 (812 → 203 GB) tight; DeepSeek FP8 (689 → 326 GB) tight-to-comfortable; 405B FP8 comfortable |
| 8× B200 | 1,440 | 1,296 | 576B / 1.1T / 2.1T | 324B / 617B / 1.16T | DeepSeek FP8 (689 → 607 GB) comfortable; 405B BF16 (812 → 484 GB) tight-to-comfortable; Maverick BF16 (803) same |
| 8× MI300X | 1,536 | 1,382 | 614B / 1.17T / 2.2T | 346B / 658B / 1.23T | DeepSeek FP8 comfortable; 405B BF16 (812 → 570 GB) comfortable |
| 8× B300 (2,096 usable) / 8× MI355X (2,304) | 2,096 / 2,304 | 1,886 / 2,074 | 838B / 1.6T / 3.0T; 921B / 1.76T / 3.3T | 472B / 898B / 1.68T; 518B / 987B / 1.85T | DeepSeek FP8, 405B/Maverick BF16 comfortable; DeepSeek BF16 (≈1.37 TB → 0.5–0.7 TB pool) tight-to-comfortable |
| GB200 / GB300 NVL72 | 13,392 / 20,736 | 12,053 / 18,662 | 5.4T / 10.2T; 8.3T / 15.8T | — | whole rack = one TP/EP domain (NVLink 130 TB/s; node = 4-GPU tray/VM in gpu-catalog.json); trillion-param MoE or very high concurrency |

Rules: 70B BF16 → ≥2 Hopper GPUs or one ≥180 GB GPU; **70B FP8 does not fit 1×H100 with useful KV** — it needs one 94–141 GB GPU (H100 NVL / RTX PRO 6000 tight, H200 comfortable-ish) or 2× H100; 70B INT4 → one 80 GB GPU. 120B MXFP4 MoE (gpt-oss-120b) → one 80–96 GB GPU (tight). 400B–700B → full 8-GPU node (8× H100 only for 405B FP8; DeepSeek FP8 needs 8× H200/B200/MI300X; 405B BF16 needs 8× H200+). Beyond one NVLink/IF domain → PP across nodes over RDMA or NVL72. Always confirm with `size.py inference`/`fit` — it applies the same rule with the model's real KV/token and the SLO.

### 3c. Cheapest viable for small models (≤32B)

| Need | Pick | Why |
|---|---|---|
| ≤8B BF16 / ≤20B INT4, low QPS, lowest power | L4 (24 GB, 0.3 TB/s, 72 W, ≈2–3k; g6, g2) | ≈9 % of H100 decode BW; no NVLink/MIG |
| ≤24B BF16 / ≤32B FP8, moderate QPS, PCIe | L40S (48 GB, 0.864 TB/s, 350 W, ≈7.6–9.5k; g6e) | 2.9× L4 BW, FP8; no FP4/NVLink/MIG |
| ≤32B BF16, ≤70B FP8 tight, gpt-oss-120b, FP4 models, MIG tenancy | RTX PRO 6000 SE (96 GB, 1.6 TB/s, 600 W, ≈13.8–15k; g7e, g4, NC RTXPRO6000 v6, OCI RTXPRO.8) | cheapest 96 GB; FP4/FP8; MIG 4 × 24 GB; PCIe P2P only → replicas over TP>2 |
| Same with HBM bandwidth / NVLink-bridge pairs | H200 NVL (141 GB, 4.8 TB/s, 600 W, ≈31–36k) | 3× RTX PRO 6000 BW; 2–4-way bridge 900 GB/s; MIG 7 |
| Many small replicas on one HGX node | H100/H200 MIG 7 (10 / 18 GB) or B200 7 × 23 GB | each slice = separate vLLM instance (own 2+N cores) |

## Sources
nvidia.com/en-us/data-center/{a100,h100,h200,l4,l40s,hgx,dgx-b200,dgx-b300,gb200-nvl72,gb300-nvl72,nvlink,rtx-pro-6000-blackwell-server-edition,vera-rubin-nvl72}/ · docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html · docs.nvidia.com/dgx/{dgxh100,dgxb200,dgxb300}-user-guide/ · resources.nvidia.com/en-us-dgx-systems/dgx-h200-datasheet · nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/{nvidia-a100-datasheet-us-nvidia-1758950-r4-web,A100-PCIE-Prduct-Brief}.pdf · nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf · developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/ · nvidianews.nvidia.com/news/{rubin-platform-ai-supercomputer,vera-rubin-full-production-agentic-ai-factory,nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference} · docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html · docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html · docs.vllm.ai/en/latest/configuration/engine_args.html · amd.com/en/products/accelerators/instinct/{mi300/mi300x,mi300/mi325x,mi350/mi350x,mi350/mi355x,mi350/mi350p,mi400/mi455x}.html and platform pages/datasheets · instinct.docs.amd.com/projects/amdgpu-docs/en/latest/gpu-partitioning/mi300x/overview.html · ir.amd.com press releases 1292/1294 · cdrdv2.intel.com/v1/dl/getContent/{817486,817487,817488} · newsroom.intel.com/artificial-intelligence/intel-gaudi-enables-lower-cost-choice-for-genai-2 · docs.habana.ai Virtualization/Configuring_VMs_on_Gaudi.html · dell.com/en-us/shop/ipovw/poweredge-{xe9680,xe9680l,xe9685l,xe9780,xe9785l,xe8640,xe7745} · hpe.com/us/en/collaterals/collateral.{a00073553enw,a50004292enw,a50009220enw,a00047453enw}.html · lenovopress.lenovo.com/{lp1909,lp2247,lp1980,lp1910,lp2264,lp1611,lp1943} · supermicro.com/en/products/system/gpu/... (821ge-tnhr, a21ge-nbrt, 822gs-nbrt, 422ga-nbrt-lcc, 822gs-nb3rt, as-8126gs-nb3rt, 421gu-tnxr, 521ge-tnrt, as-8125gs-tnmr2, as-8126gs-tnmr, as-4126gs-nmr-lcc, as-a126gs-tnmr, sys-822ga-ngr3) · docs.aws.amazon.com/ec2/latest/instancetypes/ac.html · aws.amazon.com/ec2/instance-types/{p4,p5,p6,g6,g6e,g7e}/ · aws.amazon.com/ec2/capacityblocks/pricing/ · docs.cloud.google.com/compute/docs/{accelerator-optimized-machines,gpus,gpus/gpu-network-bandwidth} · cloud.google.com/products/compute/pricing/accelerator-optimized · learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/{ndasra100v4,ndma100v4,ndh100v5,nd-h200-v5,nd-gb200-v6,nd-gb300-v6,ncadsh100v5,nc-rtxpro6000-bse-v6,ndmi300xv5}-series · prices.azure.com/api/retail/prices · docs.oracle.com/en-us/iaas/Content/Compute/References/computeshapes.htm · huggingface.co model cards / api/models (Llama-3.x, Llama-4, Qwen3, DeepSeek-V3, gpt-oss, RedHatAI quantized) · price/EOL secondary: trendforce.com (2024-03-21), intuitionlabs.ai/articles/nvidia-ai-gpu-pricing-guide, trgdatacenters.com/resource/nvidia-h200-price-guide/, gpupoet.com, asacomputers.com, cdw.com/product/.../8426124, tomshardware.com (H20, RTX PRO 6000 pricing, NVL72 prices), techspot.com/news/113460, viperatech.com EOL bulletin, onestopsystems.com EOL notice, microway.com/product/nvidia-dgx-h100/, newsletter.semianalysis.com/p/gb200-hardware-architecture-and-component, cnbc.com/2026/07/06 Kyber delay, gcn.com Vera Rubin shipping.
