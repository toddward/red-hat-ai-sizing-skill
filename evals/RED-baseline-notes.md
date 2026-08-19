# RED phase — baseline behaviour without the skill (iteration 1, 2026-08-19, model: sonnet)

Three realistic prompts + simulated-user personas, run with NO skill. What the baseline did well and
where it fell short — the skill must address the shortfalls without breaking the strengths.

## What the baseline already does reasonably
- Asks clarifying questions (7–10) and answers them from the persona; flags assumptions.
- Produces both requested artefacts (quick reference + longer report) in sensible shapes.
- Gets licence/origin filtering roughly right (excludes CN-origin when asked; notes Llama community licence).
- Recognises L40S has no NVLink (prefers replicas over TP), uses vLLM, separates embedding/reranker.

## Shortfalls observed (verbatim-style examples)
1. **Stale model picks.** Recommends Granite Code 8B / Granite 3.1/3.2 / Qwen2.5-72B / Mistral-7B — 2024–25 models —
   in Aug 2026 when Granite 4.x, Qwen3.x, gpt-oss, Gemma 4, Nemotron 3.x, Mistral Small 4, Devstral 2 exist.
   No live hf.co survey was performed; picks came from memory.
2. **Hand-waved numbers.** "200+ concurrent low-latency completion streams", "on the order of 100+ concurrent
   full-length RAG requests", "computed as if running a dense 70B" — no KV-bytes/token, no users-per-replica,
   no decode tok/s or TTFT/TPOT estimate, no stated formula. A reviewer cannot check the arithmetic.
3. **Concurrency model is ad hoc.** Converts 150 open sessions → "15–30 generating" with no stated residence
   time / Little's-law basis; agentic coding treated like chat (8K sessions) rather than 15–60 model calls
   per task at 16–32K+ context with fan-out — the dominant load for coding agents.
4. **No source citations / dates** for specs or prices ("8x H100 node ≈ $220K–$300K" with no source);
   cloud prices "pulled August 2026" but URLs absent.
5. **Host-side sizing is generic** (2 TB RAM, "15–30 TB NVMe") without a rule tied to GPU memory/model size;
   storage throughput for model load and fabric choice not reasoned.
6. **Fine-tuning sized by rule of thumb** ("p4d for a few hours") without bytes/param, activation memory,
   or tokens/s → hours estimate.
7. **No growth/saturation analysis** tied to the first binding constraint (KV pool vs decode bandwidth vs prefill compute).

## Design consequences for the skill (GREEN targets)
- Force a live `scripts/hf_lookup.py survey` + `inspect` and a curated 2026 catalog; require a why-blurb per pick.
- Force `scripts/size.py` for every number; paste its formula trace into the report.
- Use `references/use-case-profiles.md` defaults (ISL/OSL, residence time, calls/task, fan-out) with `A:` markers.
- Require sources+dates for specs/prices (from references JSON) and an "Assumptions & validation plan" section.
- Quick reference must lead with GPUs then CPU/RAM/storage/network, then the concurrency envelope and "what saturates first".
