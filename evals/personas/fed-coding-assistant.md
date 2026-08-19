# Persona: platform lead at a US federal systems integrator

- Use case: AI-assisted development for ~400 developers — IDE inline completion AND a chat/agent
  coding assistant (Continue / Red Hat Developer Lightspeed style). Both at once.
- Platform: OpenShift AI (RHOAI) on-prem in their own data center. Already standardized on NVIDIA.
- Peak concurrency: they have not measured. If asked, they guess "maybe a quarter of devs active at
  once during core hours". They work in two US time zones.
- Constraints: models MUST be developed by a US-headquartered organization; no Chinese-origin models.
  Commercial use required; they are fine with the Llama community license and Apache/MIT. No gated
  models that require a per-developer HF account, but a one-time org acceptance is fine.
- Latency: inline completion must feel instant; chat can be "normal chatbot speed".
- Context: repos are large monorepos; they want the assistant to see a lot of code at once.
- Budget: "one or two GPU nodes if we can justify it; we'd rather buy H100/H200 than Blackwell right now
  because that's what procurement already has a quote for."
- Fine-tuning: not now.
- Growth: expect 800 developers within 18 months.
- Anything else: "I don't know — use your best default and tell me what you assumed."
