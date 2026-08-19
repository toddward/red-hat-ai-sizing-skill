# Brief 06 — Cloud vs on-prem GPU economics and cost model

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/06-cost-cloud-and-economics.md

## Goal
Give the skill an indicative, clearly-dated cost model so a right-sizing report can say "≈ $X/month
cloud vs ≈ $Y amortised on-prem" and explain the crossover — the way gpu-calc's Cost and Hybrid tabs
do — while being honest that prices drift.

## Deliverables
1. **Cloud GPU pricing table (on-demand, per GPU-hour and per instance-hour, USD, Aug 2026)** for the
   main accelerators (A100 80GB, H100, H200, B200, GB200, L4, L40S, MI300X, MI325X/MI355X where
   offered) across AWS, Google Cloud, Microsoft Azure, Oracle OCI, CoreWeave, Lambda, Nebius,
   Crusoe, Together/RunPod if credible. Note instance names, GPUs/instance, region used, and the
   retrieval URL+date. Include typical 1-yr / 3-yr reserved or committed-use discount percentages and
   spot/preemptible discount ranges with sources. Mark anything UNVERIFIED rather than guessing.
2. **On-prem cost model**: indicative purchase price per GPU and per 8-GPU node (H100/H200/B200/
   MI300X/L40S) with sources or UNVERIFIED, typical node power draw (W) and PUE, electricity cost
   assumptions, rack/colocation cost ranges, support/maintenance %, amortisation period norms (3-5
   yrs), staffing/ops overhead heuristics. Provide the TCO formula (capex/yr + power + colo + support
   + ops) per GPU-hour at a given utilisation, and a worked example at 30%, 60%, 90% utilisation.
3. **Crossover analysis**: the utilisation/duration at which on-prem beats cloud for each GPU class,
   hybrid (own the base, rent the burst) reasoning, and how reserved pricing shifts it. Include
   Red Hat-relevant considerations (OpenShift subscriptions per node/core — just note that it exists
   and where to find pricing; do not guess numbers).
4. **API vs self-host economics (short)**: current list prices per 1M input/output tokens for the main
   hosted models (OpenAI, Anthropic, Google, and open-model hosts like Together/Fireworks/Groq) so the
   skill can compute a payback period for self-hosting given tokens/day — cite each price page.
5. **Formulas the calculator should implement** for monthly cloud cost, 3/5-yr on-prem TCO, cost per
   1M tokens served given achieved throughput and utilisation, and payback period. Provide default
   constants with sources.
6. **Networking/fabric cost notes** (brief): indicative cost of InfiniBand vs RoCE fabrics per GPU and
   when a sizing report should budget for them.
