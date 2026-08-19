*New skill: `red-hat-ai-sizing-skill` (use case in, hardware plan out)*

If you have ever watched Vikas Grover's <https://nb-qbits.github.io/gpu-calc/|gpu.calc> turn "how many GPUs do I need?" into three questions and a shareable answer, you know the feeling I was chasing. Vikas built that tool because he kept opening the same spreadsheet for the same conversation. I kept running the same conversation inside Claude Code, so I turned it into a skill that runs the interview, does the math, and writes the two documents a customer asks for.

*What it does*
• Asks only the questions that change the hardware answer (peak concurrency, context length, latency target, model origin and licence rules, on-prem vs cloud, existing GPUs) and fills the rest with stated defaults.
• Surveys huggingface.co live, filters by licence, gating and country of origin (yes, "US-only" works), and writes a short "why this model" for each pick.
• Runs a deterministic calculator for KV cache, users per replica, tensor parallel, GPU count, fine-tuning memory and hours, host RAM/CPU/NVMe/NICs, and dated cloud vs on-prem cost. Same core math as gpu.calc, extended to fine-tuning, agents, RAG tiers and the rest of the node.
• Produces a one-page quick reference (GPUs first, then CPU, RAM, storage, network, concurrency, models) and a longer right-sizing report with the reasoning, growth path and a validation plan. Red Hat first: OpenShift AI, vLLM, llm-d, RedHatAI quantised models, with plain Kubernetes terms alongside.

*How it held up*
Three realistic engagements (a 400-developer coding assistant with US-only models, a RAG bot on 4x L40S, agentic workflows plus monthly fine-tuning on AWS). With the skill, every run passed all 16 checks. Without it, the same model scored 50 to 69 percent, picked two-generation-old models, mislabelled a licence, and sized a fine-tune eight times too large.

*Try it*
`git clone https://github.com/toddward/red-hat-ai-sizing-skill && ln -s $PWD/red-hat-ai-sizing-skill ~/.claude/skills/`, then ask something like "size a cluster for a RAG chatbot for 2,000 employees on RHOAI". Repo and eval results: https://github.com/toddward/red-hat-ai-sizing-skill. Credit to gpu.calc for the math and the idea that this should take three questions, and to the research fleet (Claude, Codex and Grok agents) that wrote the sourced reference tables behind it.

Feedback, bug reports and "that number is wrong" messages welcome. Throughput figures are labelled planning estimates with a range; the skill asks for a load test before anyone buys anything.
