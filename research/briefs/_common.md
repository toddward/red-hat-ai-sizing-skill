# Common rules for every research agent (read first)

You are one of several research agents helping build a Claude Code *skill* that maps an AI use case
(chatbot, RAG assistant, AI-assisted development, agentic workflows, batch summarisation, embeddings,
fine-tuning) to the hardware required to run it: GPUs first, then CPU, host RAM, storage, networking,
plus concurrency and model selection. Framing is Red Hat-first (OpenShift AI / RHOAI, vLLM, llm-d,
Red Hat AI Inference Server) but the content must also work for vanilla Kubernetes / bare-metal vLLM.
The reference tool we are matching is https://nb-qbits.github.io/gpu-calc/ (inference sizing: KV cache,
concurrency, GPU count, cost). Today is 2026-08-19.

Rules (non-negotiable):
1. Use web search / fetch aggressively. Prefer PRIMARY sources: vendor spec sheets and product pages,
   official documentation (vLLM, llm-d, Red Hat, NVIDIA, AMD, Hugging Face), model cards and
   config.json on huggingface.co, peer-reviewed papers / arXiv, and first-party benchmark publications.
   Blog posts are acceptable only as secondary corroboration.
2. EVERY number, spec, price, formula or claim gets an inline source: `[src: <URL>, retrieved 2026-08-19]`.
   If two credible sources disagree, report both values and say which you trust and why.
3. If you cannot verify something, write **UNVERIFIED** next to it. Never invent a plausible value.
   A short, fully-sourced report beats a long one with guesses.
4. No filler. No marketing adjectives. No "in today's rapidly evolving landscape". No restating the brief.
   Write for an infrastructure engineer who will turn this into calculator inputs and reference tables.
5. Use markdown tables for anything tabular. Use exact units (GB vs GiB, TFLOPS dense vs sparse, etc.).
6. Write your report to the absolute path given in your brief. Do not create or modify any other file
   in the repository. Do not run `git`. You may create scratch files under /tmp if you need to.
7. Finish with a section `## Confidence & gaps` listing what is solid, what is shaky, and what you
   could not find. Then reply in the chat with ONLY the absolute path of the report file.
8. Budget: be thorough but converge. Aim to finish within ~25-40 minutes of work.
