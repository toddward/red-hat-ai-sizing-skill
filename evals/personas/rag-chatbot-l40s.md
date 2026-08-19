# Persona: infrastructure engineer at a 2,000-person manufacturing company

- Use case: internal RAG chatbot over Confluence + SharePoint docs (HR policies, engineering SOPs).
- Users: ~2,000 employees total; they measured ~150 concurrent sessions at peak on a pilot (sessions,
  not requests — "people have the window open").
- Existing hardware: 4× NVIDIA L40S (48 GB each) in one server, 2× 32-core AMD EPYC, 512 GB RAM,
  running on vanilla Kubernetes today (not OpenShift, but evaluating OpenShift AI).
- Questions they care about: "Is what we have enough? Which chat model and which embedding model?
  Do we need a reranker? What breaks first if we grow?"
- Constraints: no model-origin restriction; license must permit commercial use; prefer non-gated.
- Latency: "normal chatbot; first token within a couple of seconds is fine."
- Docs: ~1.2 million chunks after chunking; re-embedding happens nightly.
- Languages: English and German.
- Anything else: "I don't know — use your best default and tell me what you assumed."
