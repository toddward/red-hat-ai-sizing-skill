# red-hat-ai-sizing-skill

An [agent skill](https://agentskills.io/specification) that maps an AI use case — chatbot, RAG
assistant, AI-assisted development, agentic workflows / MCP tool-calling, batch summarisation,
embeddings, fine-tuning — to the hardware required to run it: GPUs first, then CPU / RAM / storage /
network, the concurrency envelope, and the open-weight models to run (with a *why* for each pick and a
licence / origin verdict). Red Hat-first (OpenShift AI, vLLM, llm-d, Red Hat AI Inference Server),
usable on any Kubernetes or cloud. It does what <https://nb-qbits.github.io/gpu-calc/> does, as an
interview inside a skills-capable agent, and adds fine-tuning, host/network sizing, a live Hugging Face
survey, and cost.

Every engagement produces **two files**: `<engagement>-quick-reference.md` (GPUs → CPU/RAM/storage/
network → concurrency → models → assumptions → what saturates first) and `<engagement>-sizing-report.md`
(the reasoning, calculator trace, growth path, indicative cost, validation plan).

## Install

```bash
git clone https://github.com/toddward/red-hat-ai-sizing-skill ~/development/redhat/red-hat-ai-sizing-skill
ln -s ~/development/redhat/red-hat-ai-sizing-skill ~/.claude/skills/red-hat-ai-sizing-skill   # Claude Code
# Codex / Gemini / Cursor: ~/.agents/skills/red-hat-ai-sizing-skill
```

Python 3.9+ and network access to huggingface.co are the only requirements (stdlib only). Set
`HF_TOKEN` to read gated model configs directly (otherwise an un-gated mirror is used for architecture
numbers and the output says so).

## Layout

| Path | What |
|---|---|
| `SKILL.md` | The workflow the agent follows (interview → live hf.co survey → calculator → two outputs) |
| `scripts/size.py` | Deterministic calculator: `inference`, `fit`, `finetune`, `embed`, `host`, `cost`, `gpus` |
| `scripts/hf_lookup.py` | Hugging Face `survey` (filter by task/licence/origin/gated/params) and `inspect` (architecture fields for KV math, licence, gating, origin, tool-calling hint) |
| `references/` | Curated, sourced references the agent loads as needed: use-case profiles & concurrency defaults, interview, model catalog (+ JSON), GPU catalog (+ JSON), node & network rules, Red Hat AI stack, sizing formulas, cost model (+ JSON), output templates, org → origin map |
| `research/` | Raw research reports and briefs from the multi-agent research fleet that produced the references (provenance; not loaded by the skill) |
| `evals/` | Test prompts + simulated-user personas, baseline vs with-skill runs, grading |

## Try the calculator directly

```bash
python3 scripts/size.py inference --model meta-llama/Llama-3.3-70B-Instruct --gpu H100-80GB \
  --compare-gpus H100-80GB,H200-141GB --concurrent 60 --input-tokens 6000 --output-tokens 500 \
  --context 16384 --weight-precision fp8 --ttft-slo-s 2 --tok-s-per-user 20 --format md --explain
python3 scripts/size.py fit --model ibm-granite/granite-4.1-8b --gpu L40S-48GB --gpus 4 --context 16384 --format md
python3 scripts/hf_lookup.py survey --task text-generation --search coder --origin US --no-gated --limit 20
python3 scripts/hf_lookup.py inspect openai/gpt-oss-120b --check-tools
python3 -m unittest scripts/test_size.py scripts/test_hf_lookup.py
```

All throughput figures are labelled planning estimates with a sensitivity range; the skill always asks
for a load test before procurement. Prices are indicative and dated.
