---
name: ai-use-case-hardware-mapper
description: Use when someone needs to size or right-size GPU/compute infrastructure for an AI workload — mapping a use case (chatbot, RAG assistant, AI-assisted development / code completion, agentic workflows with tool calling or MCP, batch summarisation, embeddings, fine-tuning) to the GPUs, node shapes, CPU/RAM/storage/network, concurrency envelope, and open-weight models required, on Red Hat OpenShift AI / vLLM / llm-d or any Kubernetes or cloud. Trigger on phrases like "how many GPUs do we need", "what hardware for 400 developers", "right-size the cluster", "will our 4x L40S handle this", "which model should we run and why", "size an inference cluster", "fine-tuning hardware", or any question about Hugging Face model licence/origin (US-only, no Chinese models, Apache-only) for a deployment — even when the user does not say "sizing".
---

# AI use case → hardware mapper

Turn a vague engagement ("we want a coding assistant for 400 developers on OpenShift AI") into a
defensible hardware plan. The work product is always **two files plus a chat summary**:

1. `<engagement>-quick-reference.md` — GPUs first (count, SKU, per-node shape), then CPU / RAM / storage
   / network, the concurrency envelope, model picks with a one-line why, assumptions, what saturates first.
2. `<engagement>-sizing-report.md` — the same decisions with the reasoning: model selection and why,
   the calculator trace, concurrency model, node/network design, growth path, indicative cost, assumptions
   and a validation plan.

Four rules make the output trustworthy — they are what a human reviewer checks first:

- **Every number comes from `scripts/size.py`** (or is an input you state). No mental arithmetic for KV
  cache, users/replica, tok/s, GPU counts, fine-tune memory, or cost. Paste the `--explain` trace.
- **Every model pick comes from a live hf.co survey** (`scripts/hf_lookup.py`) cross-checked with the
  curated catalog, and carries a **why-this-model** blurb and a licence/origin verdict. Never pick from
  memory — the landscape moves monthly and your training data is stale.
- **Every unknown becomes a stated default** (`A:` marker, from `references/use-case-profiles.md`), echoed
  back to the user in both outputs. Ask only the questions whose answer changes the hardware.
- **Specs, prices and dates carry sources** (the reference JSONs record URL + retrieval date). Cost is
  always "indicative, <date>".

## When NOT to use

- Pure benchmarking / load-testing requests (use vLLM's benchmark tooling instead; this skill *plans*).
- Pre-training cluster design (thousands of GPUs, fabric-dominated) — out of scope; say so.
- Choosing between hosted APIs only (no self-hosting at all) — the cost reference has the API price
  table, but the sizing machinery is unnecessary.

## Workflow

Set `SKILL=<directory containing this SKILL.md>` once; every path below is relative to it.
Create a working folder `<engagement>/` (kebab-case engagement name) next to the user's files for
model profiles, calculator JSON, and the two outputs.

### 1. Classify the workload(s)

Read `references/use-case-profiles.md`. Map what the user described onto one or more profiles:
internal chat/Q&A · RAG assistant · customer-facing support · IDE inline completion (FIM) · developer
chat · agentic coding · agentic workflows (tools/MCP) · batch summarisation/extraction ·
classification/routing · embeddings+search · vision · speech · fine-tuning. Mixed engagements are
normal (coding = completion **and** chat/agent; RAG = generator **and** embedder **and** reranker) —
size each tier separately, then combine.

### 2. Interview — only decision-changing questions

Follow `references/interview.md` — 15 candidate questions in 4 rounds of ≤4 (use the structured
question tool if the harness has one); most engagements need 2–3 rounds because the opening message
already answers several. Stop asking once telemetry or policy answers a question. The set is:
workload · demand evidence (measured peak vs total seats) · peak pattern · context/ISL+OSL class ·
SLO class · capability gate · where it runs (on-prem/cloud/hybrid, platform = RHOAI default) ·
origin and licence restrictions · existing/preferred hardware · HA & growth horizon · auxiliary
workloads (RAG ingestion, fine-tuning) · budget/power boundary. If the user says "I don't know",
take the profile default, mark it `A:`, and move on — never stall.

Write the answers + defaults into an **Engagement brief** table (it becomes §2 of the report).

### 3. Shortlist models — live survey, then "why"

Follow `references/model-selection.md`:

```bash
python3 $SKILL/scripts/hf_lookup.py survey --task text-generation --search <term> [--origin US|--exclude-origin CN] [--license apache-2.0] [--no-gated] --limit 30
python3 $SKILL/scripts/hf_lookup.py survey --author RedHatAI --search <finalist>        # Red Hat quantised variants
python3 $SKILL/scripts/hf_lookup.py inspect <hf-id> --check-tools --format json > <engagement>/models/<name>.json
```

Cross-check against `references/model-catalog.md` (curated ~35 models, licence restrictions, origin
HQ map, per-use-case primary / US-only / Apache-MIT-only picks with verbatim rationale). Shortlist 2–3
per role (e.g. completion model, chat/agent model, embedder, reranker, fine-tune base). For each,
write the why-blurb (capability fit, origin+licence verdict, size/precision, trade-off vs runner-up).
An origin of `UNKNOWN` or a licence of `other` is a flag to resolve, not to skip.

### 4. Size — the calculator does the math

```bash
# use-case keys: internal-chatbot rag customer-support ide-fim developer-chat agentic-coding agentic-workflow
#                summarization classification embeddings image speech   (each sets ISL/OSL/context/SLO defaults)
python3 $SKILL/scripts/size.py inference --model <hf-id|--profile models/x.json> --gpu H100-80GB \
    --use-case <key> (--concurrent <in-flight> | --total-users <N>) [--input-tokens ISL --output-tokens OSL --context <max-model-len>] \
    [--weight-precision fp8] [--kv-precision fp8] [--tp auto] [--prefix-hit 0.3] [--ttft-slo-s 2 --tok-s-per-user 20] \
    --compare-gpus H100-80GB,H200-141GB,B200-180GB --format md            # add --explain / --format json to keep the trace
python3 $SKILL/scripts/size.py fit --model <id> --gpu L40S-48GB --gpus 4 --context 16384 --input-tokens 6000 --output-tokens 300 --tok-s-per-user 20 --format md   # existing hardware
python3 $SKILL/scripts/size.py finetune --model <id> --method lora|qlora|full --seq-len 4096 --tokens 200000000 --epochs 3 --gpu H100-80GB --format md
python3 $SKILL/scripts/size.py embed --model <embedder-id> --chunks 1200000 --avg-tokens 400 --deadline-hours 4 --qps 20 --gpu L40S-48GB
python3 $SKILL/scripts/size.py cost --gpu H100-80GB --gpus 16 --provider aws --utilization 0.6 --years 5
python3 $SKILL/scripts/size.py gpus --format md                                     # catalog keys (H100-80GB, H200-141GB, B200-180GB, L40S-48GB, MI300X-192GB, …)
```

Every run prints the binding constraint (memory / decode / prefill / production_ha), a sensitivity block
(decode MBU 0.35–0.65 — quote the range, not a point), `recommended_vllm_args`, and with `--explain` the
equation trace. Throughput factors are **UNVERIFIED planning defaults**; say so and plan a load test.
Levers to try when the answer is too big, in order: `--kv-precision fp8` → `--weight-precision fp8|int4`
(Red Hat-quantised variant) → higher-memory GPU → more replicas → llm-d P/D disaggregation.

Derive `--concurrent` from measured peak in-flight requests when you have it; otherwise let the
calculator derive it from `--total-users` + `--use-case` (Little's law with the profile's active
fraction, request rate, residence time, calls/task and agent fan-out) and say so. For agentic
coding/workflows, size **model calls**, not humans: 15–60 calls per task at 16–32K+ ISL with fan-out
is the dominant load. Run every finalist × every candidate GPU; keep the JSON (`--format json`) in
`<engagement>/sizing/`. Read `references/sizing-formulas.md` once so you can explain each line of the
trace and its caveats (what the model does **not** capture).

The binding constraint the calculator reports (KV pool · decode bandwidth · prefill compute · SLO) is
the answer to "what saturates first"; the growth path is "add replicas / move to higher-memory GPU /
quantise / llm-d disaggregation", in that order of cost — justify which.

### 5. Node, host, storage, network

Use `references/gpu-catalog.md` (accelerator specs, standard 4/8-GPU node shapes and their cloud
equivalents, which-GPU-for-which-job) and `references/node-and-network.md` (host RAM vs GPU memory,
CPU cores per GPU, NVMe model cache and load-time throughput, checkpoint storage, NVLink domain vs
multi-node fabric, when IB/RoCE is actually needed). State the node count, per-node BOM, and
whether TP stays inside one NVLink domain. For RHOAI, apply `references/redhat-ai-stack.md`
(supported accelerators/operators, control-plane and RHOAI component overhead, model storage options,
vLLM ServingRuntime knobs: `--max-model-len`, `--gpu-memory-utilization`, `--tensor-parallel-size`,
`--kv-cache-dtype`, prefix caching, autoscaling, llm-d when it helps). Speak neutral Kubernetes terms
alongside RHOAI ones.

### 6. Cost — indicative, dated

`size.py cost` + `references/cost-model.md`. Show cloud on-demand and reserved $/month, on-prem 3/5-yr
amortised, and the crossover utilisation; cite the price page; never invent OpenShift subscription,
colo or support numbers (quote fields). If the user has a quote, use it instead of defaults.

### 7. Write the two outputs + chat summary

Fill `references/output-templates.md` exactly — the quick reference leads with GPUs, then CPU / RAM /
storage / network, then the concurrency envelope (in-flight requests, users/replica, tok/s, TTFT/TPOT
at peak), then model picks with one-line whys, then assumptions and "what saturates first". The
report carries the model-selection rationale, the calculator trace, the concurrency model, growth
path, cost, and an **Assumptions & validation plan** (load test with the profile's ISL/OSL at target
concurrency before procurement; production usually needs 15–30 % more than the plan for KV variance
and bursts). Finish with a 6–10 line chat summary: the GPU answer, the model picks, the two biggest
assumptions, and the next validation step.

## Quick reference

| Need | Use |
|---|---|
| Workload defaults (ISL/OSL, residence time, active fraction, calls/task, SLOs) | `references/use-case-profiles.md` |
| Which questions to ask, in what order, with defaults | `references/interview.md` |
| Survey hf.co, inspect a model, origin/licence/tool-calling | `scripts/hf_lookup.py` + `references/model-selection.md` |
| Curated model catalog, why-blurbs, licence restrictions, RedHatAI variants | `references/model-catalog.md` (+ `.json`) |
| Calculator (inference / fit / finetune / embed / cost / gpus) | `scripts/size.py --help`, `references/sizing-formulas.md` |
| GPU specs, node shapes, cloud instance map | `references/gpu-catalog.md` (+ `.json`) |
| Host RAM/CPU/NVMe rules, storage, fabric | `references/node-and-network.md` |
| OpenShift AI / RHAIS / llm-d facts and knobs | `references/redhat-ai-stack.md` |
| Cost formulas and dated defaults | `references/cost-model.md` (+ `cost-defaults.json`) |
| Output skeletons | `references/output-templates.md` |

## Red flags — stop and fix

- A GPU count, tok/s, or $ figure in your draft that did not come out of `size.py` or the user.
- A model recommended without an `inspect` JSON in `<engagement>/models/` and a why-blurb.
- "Concurrent users" used without saying whether it means humans, sessions, or in-flight requests.
- Agentic workloads sized like chat (one call per human turn, short context).
- A US-origin / licence constraint applied from memory rather than the org map + catalog column.
- Quantisation assumed free (it costs accuracy; validate) or KV cache forgotten for long contexts.
- RAG sized without the embedder/reranker tier or the ingestion deadline.
- Fine-tuning sized by "a node for a few hours" instead of bytes/param + activations + tokens/s.
- Cost shown without a date and source, or an invented OpenShift/colo/support line.
- One of the two output files missing, or the quick reference not leading with GPUs.

## Common mistakes

| Mistake | Fix |
|---|---|
| Asking 15 questions up front | Ask the 4–6 that change the answer; default the rest with `A:` |
| Total seats → concurrency by a guessed % | Use the profile's Little's-law defaults, show the formula, flag for telemetry |
| Sizing at the model's advertised 1M context | Size at the `--max-model-len` you will actually serve |
| TP across PCIe-only GPUs (L40S/L4) | Prefer replicas; TP only inside NVLink/NVSwitch domains |
| One giant model for everything | Per-tier models (small FIM model + larger agent model + embedder) usually beat one frontier model on cost |
| "Fits in memory" = done | Check decode bandwidth and prefill TTFT at the SLO; report the binding constraint |
| Treating on-prem list prices as facts | Indicative only; use the quote in hand |
