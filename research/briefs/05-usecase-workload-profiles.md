# Brief 05 — Use-case → workload profiles, concurrency models, and the questions a sizing interview must ask

Read /research/briefs/_common.md first and obey it.

Write your report to: /research/05-usecase-workload-profiles.md

## Goal
The skill starts from a vague engagement description ("we want a coding assistant for 400 developers")
and must (a) recognise the use case, (b) ask the few questions that actually change the hardware answer,
(c) fill the rest with well-sourced defaults. Produce those profiles, defaults, and the interview.

## Deliverables
1. **Workload profile per use case** — for each of: internal chatbot / Q&A, RAG knowledge assistant,
   customer-facing support bot, AI-assisted development (split: IDE inline completion/FIM; chat/explain;
   agentic coding e.g. Claude Code / Codex / Cursor-agent / Continue / Red Hat Developer Lightspeed),
   agentic workflows (multi-step tool-calling, MCP servers, planning loops), document summarisation /
   extraction (batch), classification/routing, embeddings + vector search, image/vision understanding,
   speech (short), fine-tuning. For each give, with sources or explicitly-labelled assumptions:
   typical input tokens per request, output tokens per request, total context per session, turns per
   session, requests per active user per hour, peak-concurrent-to-total-user ratio, acceptable TTFT and
   tokens/s per user (or batch completion time), burstiness, prefill:decode ratio, prefix-cache hit-rate
   potential (shared system prompts, repo context), and the model class typically used (params, context
   needs, tool-calling support required?). Where you find real telemetry (e.g. published GitHub Copilot
   / Cursor / Claude Code usage stats, Anthropic/OpenAI/Google usage reports, vLLM production blogs,
   ShareGPT/LMSYS dataset stats, Red Hat or NVIDIA sizing guides), cite it. Agentic coding in
   particular: document why it is so much heavier than chat (long contexts, many tool-call rounds per
   task, concurrent sub-agents) with numbers.
2. **Concurrency maths**: how to get from "N total users" to "peak concurrent requests" (Little's law
   with request duration, active-user ratios, diurnal peaks), what "concurrent users" means for an
   LLM server (in-flight sequences, not logged-in humans), how agent fan-out multiplies it, and how to
   add headroom. Give a worked example for each use case.
3. **Interview design**: the minimum decision-changing questions, in order, with multiple-choice
   options and the default the skill should assume if the user doesn't know — e.g. use case; total
   vs peak concurrent users; context length class; latency sensitivity; on-prem/cloud/hybrid; existing
   hardware or preferred vendor; data residency / model origin restrictions (US-only, EU-only, no
   Chinese-origin models); licence restrictions (commercial, Apache/MIT only, no gated); RHOAI vs
   other; growth horizon; fine-tuning needs; budget envelope. Explain for each question WHICH
   hardware decision it changes, so the skill only asks what matters. Also list questions that are
   tempting but do NOT change the answer (so the skill skips them).
4. **Red flags and anti-patterns** in sizing conversations (e.g. confusing total with concurrent users,
   sizing for average instead of peak, forgetting the KV cache for long-context agents, assuming
   quantisation is free, ignoring prefill cost of RAG, planning one giant model where two small
   ones fit better, forgetting embedding/reranker GPUs for RAG).
5. **Output-format guidance**: what a good "quick reference" sizing sheet and a good "right-sizing
   report" contain, based on the best public examples you can find (vendor sizing guides, reference
   architectures, consultancy deliverables). Propose concrete section templates for both.
