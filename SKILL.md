---
name: ai-use-case-hardware-mapper
description: Use when someone needs to size or right-size GPU/compute infrastructure for an AI workload — mapping a use case (chatbot, RAG assistant, AI-assisted development / code completion, agentic workflows with tool calling or MCP, batch summarisation, embeddings, fine-tuning) to the GPUs, node shapes, CPU/RAM/storage/network, concurrency envelope, and open-weight models required, on Red Hat OpenShift AI / vLLM / llm-d or any Kubernetes or cloud. Trigger on phrases like "how many GPUs do we need", "what hardware for 400 developers", "right-size the cluster", "will our 4x L40S handle this", "which model should we run and why", "size an inference cluster", "fine-tuning hardware", or any question about Hugging Face model licence/origin (US-only, no Chinese models, Apache-only) for a deployment — even when the user does not say "sizing".
---

# AI use case → hardware mapper

Input: an engagement description ("we want a coding assistant for 400 developers on OpenShift AI").
Output, always: **two files plus a chat summary**.

1. `<engagement>-quick-reference.md` — GPUs first (count, SKU, per-node shape), then CPU / RAM / storage
   / network, the concurrency envelope, model picks with a one-line why, assumptions, what saturates first.
2. `<engagement>-sizing-report.md` — the same decisions with the reasoning: model selection and why,
   the calculator trace, concurrency model, node/network design, growth path, indicative cost, assumptions
   and a validation plan.

Four rules — they are what a reviewer checks first:

- **Every number is traceable.** GPU counts, KV cache, users/replica, tok/s, TTFT, fine-tune memory and
  hours, host BOM and cost come from `scripts/size.py` (`inference`, `fit`, `finetune`, `embed`, `host`,
  `cost`) or are inputs you state. When a figure comes from a written rule instead (e.g. a storage
  throughput rule in `references/node-and-network.md`), quote the rule and its inputs next to the number.
  Keep the `--explain` trace / JSON.
- **Every model pick comes from a live hf.co survey** (`scripts/hf_lookup.py`) cross-checked with the
  curated catalog, and carries a **why-this-model** blurb and a licence/origin verdict. Do not pick from
  memory: model releases outpace training data, and the survey takes seconds.
- **Every unknown becomes a stated default** (`A:` marker, from `references/use-case-profiles.md`), echoed
  back to the user in both outputs. Ask only questions whose answer changes the hardware. If the user
  is unavailable, proceed on defaults and list them — never stall.
- **Specs, prices and dates carry sources** (the reference JSONs record URL + retrieval date). Cost is
  always "indicative, <date>".

## When NOT to use

- Pure benchmarking / load-testing requests (use vLLM's benchmark tooling; this skill *plans*).
- Pre-training cluster design (thousands of GPUs, fabric-dominated) — say it is out of scope.
- Hosted-API-only decisions (no self-hosting) — `references/cost-model.md` has the API price table, but
  the sizing machinery is unnecessary.

## Workflow

`SKILL` = the directory containing this file; every path below is relative to it. Create a working
folder `<engagement>/` (kebab-case) in the current working directory — or where the user keeps the
engagement's files — for model profiles (`models/`), calculator JSON (`sizing/`), and the two outputs.

### 1. Classify the workload(s)

Read `references/use-case-profiles.md`. Map the request onto one or more profiles (calculator keys in
parentheses): internal chat/Q&A (`internal-chatbot`) · RAG assistant (`rag`) · customer-facing support
(`customer-support`) · IDE inline completion (`ide-fim`) · developer chat (`developer-chat`) · agentic
coding (`agentic-coding`) · agentic workflows/tools/MCP (`agentic-workflow`) · batch
summarisation/extraction (`summarization`) · classification/routing (`classification`) ·
embeddings+search (`embeddings`) · vision (`image`) · speech (`speech`) · fine-tuning (`finetune`
sub-command). Mixed engagements are normal (coding = `ide-fim` **and** `agentic-coding`; RAG = generator
**and** embedder **and** reranker) — size each tier separately, then combine.

### 2. Interview — only decision-changing questions

Follow `references/interview.md`: 15 candidate questions grouped in rounds of ≤4 (use the structured
question tool if the harness has one). Skip anything the opening message, telemetry, or policy already
answers — most engagements need 2–3 rounds. Core set: workload · demand evidence (measured peak vs total
seats) · peak pattern · context/ISL+OSL class · SLO class · capability gate · where it runs (on-prem /
cloud / hybrid; platform default RHOAI) · origin and licence restrictions · existing/preferred hardware ·
HA & growth horizon · auxiliary workloads (RAG ingestion, fine-tuning) · budget/power boundary. "I don't
know" → profile default, marked `A:`. After each round restate answers + defaults in one short block.

Record everything in an **Engagement brief** table (§2 of the report).

### 3. Shortlist models — live survey, then "why"

Follow `references/model-selection.md`:

```bash
python3 $SKILL/scripts/hf_lookup.py survey --task text-generation --search <term> [--origin US|--exclude-origin CN] [--license apache-2.0] [--no-gated] --limit 30
python3 $SKILL/scripts/hf_lookup.py survey --author RedHatAI --search <finalist>        # Red Hat quantised variants (FP8/INT4/NVFP4)
python3 $SKILL/scripts/hf_lookup.py inspect <hf-id> --check-tools --format json > <engagement>/models/<name>.json
```

Cross-check with `references/model-catalog.md` (curated ~35 models: licence restrictions, origin HQ map,
per-use-case primary / US-only / Apache-MIT-only picks with reusable rationale). Shortlist 2–3 per role
(completion model, chat/agent model, embedder, reranker, fine-tune base…). For each, write the why-blurb:
capability fit, origin + licence verdict for *this* engagement, size/precision and where it lands, the
trade-off vs the runner-up. Origin `UNKNOWN` or licence `other`: open the repo's LICENSE / model card,
state what you found, and ask the user if it is still unclear — never silently include or drop it. When
you later switch precision (FP8/INT4), switch the **model id** to the quantised variant and re-`inspect`.

### 4. Size — the calculator does the math

```bash
python3 $SKILL/scripts/size.py inference --model <hf-id|--profile models/x.json> --gpu H100-80GB \
    --use-case <key> (--concurrent <in-flight> | --total-users <N> | --items N --deadline-hours H) \
    [--input-tokens ISL --output-tokens OSL --context <served max-model-len>] [--weight-precision fp8] [--kv-precision fp8] \
    [--tp auto] [--prefix-hit 0.3] [--ttft-slo-s 2 --tok-s-per-user 20] [--ha-mode replica|node] \
    --compare-gpus H100-80GB,H200-141GB,B200-180GB --format md            # --explain / --format json to keep the trace
python3 $SKILL/scripts/size.py fit --model <id> --gpu L40S-48GB --gpus 4 --context 16384 --input-tokens 6000 --output-tokens 300 --tok-s-per-user 20 --format md   # existing hardware
python3 $SKILL/scripts/size.py finetune --model <id> --method lora|qlora|full --seq-len 4096 --tokens 200000000 --epochs 3 --gpu H100-80GB --format md
python3 $SKILL/scripts/size.py embed --model <embedder-id> --chunks 1200000 --avg-tokens 400 --deadline-hours 4 --qps 20 --gpu L40S-48GB
python3 $SKILL/scripts/size.py host --gpu H100-80GB --gpus 16 [--multi-node yes] --format md        # host RAM / cores / NVMe / NICs / power per node
python3 $SKILL/scripts/size.py cost --gpu H100-80GB --gpus 16 --provider aws --utilization 0.6 --years 5 [--tok-s 900] [--api-price openai/gpt-5.4 --tokens-in-per-day N --tokens-out-per-day M]
python3 $SKILL/scripts/size.py gpus --format md                                    # catalog keys (H100-80GB, H200-141GB, B200-180GB, L40S-48GB, MI300X-192GB, …)
```

How to read a run:
- `binding_constraint` (`inference`) / `what_saturates_first` (`fit`): memory (KV pool) · decode
  (bandwidth) · prefill (TTFT) · production_ha. That is the answer to "what saturates first".
- The **sensitivity block** (decode MBU 0.35 / 0.50 / 0.65) is the honest answer — quote the range, not
  the point. Throughput factors are `A:` UNVERIFIED planning defaults; the validation plan must include
  a load test at the profile's ISL/OSL.
- **Reserves already inside the number:** the 1.30 burst reserve on derived concurrency, the 0.20
  headroom, and `--ha-mode replica` (≥2 replicas). **Not inside:** rolling-update capacity (+1 replica's
  GPUs, or +100 % for RollingUpdate on RHOAI), one-node-down capacity (`--ha-mode node`), and growth.
  State which you added.
- `recommended_vllm_args` (`--max-model-len`, `--tensor-parallel-size`, `--gpu-memory-utilization`,
  `--kv-cache-dtype`, prefix caching, `--max-num-seqs`) go into the report's deployment section.
- Concurrency: use measured peak in-flight requests when available (`vllm:num_requests_running` +
  waiting, p95 over 1–5 min windows — see the telemetry section of `references/use-case-profiles.md`);
  otherwise `--total-users` + `--use-case` derives it with Little's law and says so. If both are given,
  `--concurrent` wins. Agentic work is sized in **model calls**, not humans: 15–60 calls per task at the
  profile's ISL (32K agentic coding, 16K agentic workflow) with fan-out.
- Run every finalist × every candidate GPU at the default TP/precision; then explore levers only for
  the leading pair. **Levers, cheapest first:** `--kv-precision fp8` → `--weight-precision fp8|int4`
  (switch to the RedHatAI variant id) → higher-memory GPU (H200/B200/MI300X) → more replicas → llm-d
  prefill/decode disaggregation. The growth path uses the same order.

### 5. Node, host, storage, network

`size.py host` gives the per-node host RAM / cores / NVMe / NIC / power figures (rules and sources:
`references/node-and-network.md`). Use `references/gpu-catalog.md` for accelerator specs, standard 4/8-GPU
node shapes and their cloud instance equivalents, NVLink domain sizes, and the which-GPU-for-which-job
table; keep TP inside one NVLink domain (the calculator penalises TP over PCIe and says `tp_over_pcie`).
For RHOAI, `references/redhat-ai-stack.md` gives supported accelerators/operators, control-plane and
RHOAI component overhead, model storage options (S3 / PVC / OCI ModelCar), ServingRuntime /
InferenceService knobs, autoscaling, and when llm-d helps. The BOM lists GPU worker nodes **and**, as
separate lines, control-plane / infra / RHOAI platform nodes. Speak neutral Kubernetes terms alongside
RHOAI ones.

### 6. Cost — indicative, dated

`size.py cost` + `references/cost-model.md`: cloud on-demand and reserved $/month, on-prem 3/5-yr
amortised $/month and $/GPU-hour, crossover utilisation; optionally $/1M tokens and API payback. On-prem
prices are planning defaults (labelled) unless the user has a quote — use the quote. Never invent
OpenShift subscription, colo or support numbers (quote fields). Cite the price page and date.

### 7. Write the two outputs + chat summary

Fill `references/output-templates.md` exactly (its section order wins over the summary in this file).
Quick reference: GPUs first → CPU/RAM/storage/network → concurrency envelope (in-flight requests,
users/replica, tok/s/user, TTFT/TPOT at peak, reserves included) → model picks with one-line whys →
assumptions → what saturates first → validation gate. Report: engagement brief, model selection and
why, calculator trace, concurrency model, deployable architecture (node BOM, vLLM args, platform
nodes), growth path, cost, **Assumptions & validation plan** (load test at the profile's ISL/OSL and
target concurrency before procurement). Finish with a 6–10 line chat summary: GPU answer, model picks,
the two biggest assumptions, the next validation step.

## Quick reference

| Need | Use |
|---|---|
| Workload defaults (ISL/OSL, residence time, active fraction, calls/task, SLOs), telemetry → inputs | `references/use-case-profiles.md` |
| Which questions, in what order, with defaults | `references/interview.md` |
| Survey hf.co, inspect a model, origin/licence/tool-calling | `scripts/hf_lookup.py` + `references/model-selection.md` |
| Curated model catalog, why-blurbs, licence restrictions, RedHatAI variants | `references/model-catalog.md` (+ `.json`) |
| Calculator (inference / fit / finetune / embed / host / cost / gpus) | `scripts/size.py <sub> --help`, `references/sizing-formulas.md` |
| GPU specs, node shapes, cloud instance map, fit thresholds | `references/gpu-catalog.md` (+ `.json`) |
| Host RAM/CPU/NVMe rules, storage, fabric | `references/node-and-network.md` |
| OpenShift AI / RHAIS / llm-d facts and knobs | `references/redhat-ai-stack.md` |
| Cost formulas and dated defaults | `references/cost-model.md` (+ `cost-defaults.json`) |
| Output skeletons | `references/output-templates.md` |

## Red flags — stop and fix

- A GPU count, tok/s, or $ figure in your draft that did not come out of `size.py` or a quoted rule.
- A model recommended without an `inspect` JSON in `<engagement>/models/` and a why-blurb.
- "Concurrent users" used without saying whether it means humans, sessions, or in-flight requests.
- Agentic workloads sized like chat (one call per human turn, short context).
- A US-origin / licence constraint applied from memory rather than the org map + catalog column.
- Quantisation assumed free (validate accuracy) or KV cache forgotten for long contexts.
- RAG sized without the embedder/reranker tier or the ingestion deadline.
- Fine-tuning sized by "a node for a few hours" instead of bytes/param + activations + tokens/s.
- Cost shown without a date and source, or an invented OpenShift/colo/support line.
- One of the two output files missing, or the quick reference not leading with GPUs.

## Common mistakes

| Mistake | Fix |
|---|---|
| Asking 15 questions up front | Ask the ones the opening message left open; default the rest with `A:` |
| Total seats → concurrency by a guessed % | Profile's Little's-law defaults, formula shown, flagged for telemetry |
| Sizing at the model's advertised 1M context | Size at the `--max-model-len` you will actually serve |
| TP across PCIe-only GPUs (L40S/L4/RTX PRO) | Prefer replicas; TP only inside NVLink/NVSwitch domains |
| One frontier model for everything | Per-tier models (small FIM model + agent model + embedder) — compare with the calculator, it is usually cheaper |
| "Fits in memory" = done | Check decode bandwidth and prefill TTFT at the SLO; report the binding constraint |
| Treating on-prem list prices as facts | Planning defaults / indicative only; use the quote in hand |
| Stacking reserves twice | Know which reserves the calculator already includes (above) |
