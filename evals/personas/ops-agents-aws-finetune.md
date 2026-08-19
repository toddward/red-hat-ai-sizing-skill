# Persona: SRE manager at a SaaS company (AWS-native)

- Use case 1: agentic workflows for an ops-automation team — multi-step tool calling via MCP servers
  (query metrics, open tickets, run playbooks). 20 engineers use it; each engineer often has 2-3 agent
  runs going at once; a run does 10-30 tool calls with big JSON tool results.
- Use case 2: fine-tune a ~8B model on ~40k runbook/incident examples (SFT), retrain monthly.
- Platform: AWS. They'll use whatever GPU instances make sense; open to on-prem comparison but
  not planning it. They use EKS; OpenShift is "not off the table" but not the default.
- Constraints: prefer permissively licensed models (Apache/MIT); Chinese-origin models are acceptable
  for the agent workload but NOT for the fine-tuned model (the fine-tuned one will ship to customers).
- Latency: agents are background-ish; a few seconds TTFT is fine but total run time matters.
- Budget: want to know the monthly cloud number and whether reserved instances make sense.
- Anything else: "I don't know — use your best default and tell me what you assumed."
