<p align="center">
  <img src="https://raw.githubusercontent.com/ArathiS1/downshift/main/docs/assets/social-preview.png" alt="Downshift: every model change, proven on your own traffic" width="820">
</p>

<p align="center">
  <a href="https://github.com/ArathiS1/downshift/actions/workflows/ci.yml"><img src="https://github.com/ArathiS1/downshift/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/downshift-llm/"><img src="https://img.shields.io/pypi/v/downshift-llm" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://arathis1.github.io/downshift/"><img src="https://img.shields.io/badge/website-live-0E7A4A" alt="Website"></a>
</p>

<p align="center">
  <a href="https://arathis1.github.io/downshift/"><b>Website</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="https://github.com/ArathiS1/downshift/blob/main/docs/case-studies/sarvam-2026-11.md"><b>Real-world case study</b></a> ·
  <a href="https://github.com/ArathiS1/downshift/blob/main/CHANGELOG.md"><b>Changelog</b></a>
</p>

# Downshift

**Every model change, proven on your own traffic.**

LLM apps change models constantly: to cut cost, because a provider retires a model, or because a new release looks better. Every switch is a gamble, because benchmarks don't tell you how a model behaves on *your* traffic.

**Downshift is the open-source, local-first safety layer for model changes.** It proves a change on your real traffic, routes each task to the cheapest proven model, watches live quality, reverts on its own, caps runaway spend, and leaves an audit-ready record of every decision.

> **Routers guess. Eval tools measure. Downshift proves, switches, watches, reverts and keeps the receipts.**

<p align="center"><img src="https://raw.githubusercontent.com/ArathiS1/downshift/main/docs/assets/demo.svg" alt="downshift demo output" width="820"></p>

## Real result, not just a demo

On a real support-ticket workload on Sarvam's API ([full case study](https://github.com/ArathiS1/downshift/blob/main/docs/case-studies/sarvam-2026-11.md)):

- **Ticket triage proven SAFE** on a cheaper model: 100% no-worse (95% CI 92.9–100%) at about **half the cost per request**, then routed live with **8/8 shadow checks** passing.
- The model with the **cheapest token price cost 2.6× more per answer**, because reasoning tokens are billed as output.
- **2 of 3 task types were correctly held back.** A safety tool that says yes to everything isn't one.
- Mid-test, a candidate model was **retired by its provider**, the exact problem `downshift migrate` exists for.

## Why it's different

| Category | Examples | What they do | What they don't do |
| --- | --- | --- | --- |
| Model routers | Martian, Not Diamond | Pick a model per request | No proof on *your* traffic |
| AI gateways | Portkey, LiteLLM | Route, cache, fail over on errors | Don't decide which model is *safe* |
| Eval / observability | Langfuse, Braintrust, LangSmith | Tests and traces you set up | You build the tests; they alert but don't switch or revert |
| Logs → cheaper model | OpenPipe, Predibase | Fine-tuning from logs | No longer independent (acquired in 2025) |
| **Downshift** | | **Proves, switches, watches, reverts, records** | Neutral, open source, your data stays local |

Downshift doesn't replace your gateway or tracing. It **imports** your traces and **exports** routes to them.

## Built for 2027

| 2027 reality | What Downshift does |
| --- | --- |
| Teams won't rewrite code to try a tool | **Drop-in proxy:** change one base URL. Record traffic first, route it later (`downshift serve`) |
| Traces are standardising on OpenTelemetry GenAI conventions | **Import** OTel GenAI, OpenInference and Langfuse traces (`downshift import`) |
| AI regulation and audits want records of changes (EU AI Act high-risk duties from Dec 2027) | **Change records** with SHA-256 evidence, approvals and tamper checks (`approve`, `verify`, `gate --require-approval`) |
| Agent projects get cancelled over cost and risk | **Cost per completed task**, an **hourly spend cap**, and **cost-spike alerts** in the live router |
| Agents connect to tools through MCP | **MCP server:** agents check verdicts and routes before switching models (`downshift mcp`) |
| A new model every few weeks | **Scout** cheaper candidates priced on your token mix, then prove them (`downshift scout`) |
| Providers retire models on short notice | **Migration readiness** before the deadline (`downshift watch`, `downshift migrate`) |

## Quick start

```bash
pip install "downshift-llm[all]"     # the command is still `downshift`
downshift doctor
downshift demo                       # the whole loop offline, about 10 seconds, no API keys
```

From source:

```bash
git clone https://github.com/ArathiS1/downshift.git
cd downshift
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -e ".[all]"
```

Open `downshift-demo/report.html`. Demo numbers come from simulated models; they show how it works, not what you'll save.

## The adoption path, step by step

**1. Collect real traffic.** Pick whichever fits:

```bash
# a) Zero code changes: run the proxy and point your app's base_url at it
downshift serve --log traffic.jsonl
#    OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="any")

# b) You already trace with OpenTelemetry / Phoenix / Langfuse
downshift import traces.json --from otel -o traffic.jsonl      # or --from langfuse

# c) Record from code
#    from downshift.capture import Recorder; Recorder("traffic.jsonl").completion(model, messages, task="triage")

# d) No app yet: realistic traffic from public datasets, or through the proxy, answered by a real model
python examples/make_real_logs.py --model gpt-4.1 --n 150 --out traffic.jsonl
python examples/send_test_traffic.py --model gpt-4.1-mini --n 180      # sends through a running proxy
```

*(Model names here and below are examples.)*

**2. Find and prove cheaper models.**

```bash
downshift init                                  # prices.json, retirements.json, .gitignore
downshift scout traffic.jsonl --top 5           # cheaper candidates priced on your token mix
downshift run traffic.jsonl -c gpt-4.1-mini,ollama/qwen3:4b --judge gpt-4.1 --prices prices.json --max-cost 5
```

**3. Trust, then sign off.**

```bash
downshift labelset downshift-out --n 60         # label pairs: set "human" to A, B or TIE
downshift calibrate labels_todo.jsonl --judge gpt-4.1 --record downshift-out
downshift approve downshift-out --by "Your Name" --note "Reviewed report"
downshift verify downshift-out
```

**4. Route safely in production.**

```bash
downshift serve --log traffic.jsonl --routes downshift-out --max-cost-per-hour 20
```

The proxy only reroutes requests for the model the routes were proven against; everything else passes through. It shadow-checks a sample against the old model, reverts a task automatically when there's evidence of harm, blocks calls past the hourly cap (HTTP 429), and logs everything to `downshift-out/ledger.jsonl`.

**5. Keep it safe.**

```bash
downshift gate downshift-out --judge gpt-4.1 --require-approval    # in CI on every PR
downshift ledger downshift-out/ledger.jsonl                        # verified savings, reverts, cost alerts
```

## How verdicts work

- **Task types** come from clustering prompts (TF-IDF + k-means), from `meta.task` labels (`--group-by task`), or from agent steps (`--group-by step`).
- **Judging:**
  - JSON: field by field (order of plain lists ignored).
  - Labels: exact match.
  - Free text: a pairwise LLM judge run twice with the answer order swapped.
- **SAFE** only when the 95% Wilson lower bound of the "no worse" rate clears the threshold (default 90%). **RISKY** means it looks good but there isn't enough evidence yet. **KEEP** means stay put.
- **Cost** is per *successful* request. For agents (lines with `trace_id` and `step`) it reports **cost per completed task**, including retries.
- **Live revert** happens only when even the *upper* bound of a task's live rate falls below the threshold: evidence of harm, not noise.
- Replayed answers are cached in `.downshift-cache/`, so re-runs don't pay twice. `--max-cost` stops a run before it overspends.

## Use from Python

```python
from downshift import GuardedRouter
import litellm

def call_llm(model, messages):
    return litellm.completion(model=model, messages=messages).choices[0].message.content

guard = GuardedRouter("downshift-out", call_llm, shadow_rate=0.05,
                      ledger_path="ledger.jsonl", max_cost_per_hour=20)
answer = guard.complete(messages)
```

## Use from AI agents (MCP)

```json
{"mcpServers": {"downshift": {"command": "downshift", "args": ["mcp"]}}}
```

| Tool | What it does |
| --- | --- |
| `downshift_verdicts` | Per-task verdicts and savings from a run |
| `downshift_route` | Which model a prompt would go to |
| `downshift_change_record` | The audit record, and whether its files still verify |
| `downshift_ledger` | Live savings, reverts and cost alerts |
| `downshift_run` | Run an analysis; spends money, so it requires `max_cost` |

## All commands

| Command | Purpose |
| --- | --- |
| `doctor` / `init` | Check setup / create starter files |
| `serve` | OpenAI-compatible proxy: record mode, or route mode with spend cap |
| `import` | OTel GenAI, OpenInference or Langfuse traces → Downshift logs |
| `scout` | Cheaper candidates worth proving |
| `run` | Prove candidates; writes report, routes, LiteLLM config, change record |
| `labelset` / `calibrate` | Human labels → judge agreement (optionally stored in the record) |
| `approve` / `verify` | Sign off a change record; detect tampering |
| `gate` | CI regression check (`--require-approval` also needs a valid sign-off) |
| `distill` | Fine-tuning data for task types no cheap model passed |
| `watch` / `migrate` | Retirement detection and replacement proof |
| `ledger` | Verified savings, reverts, cost alerts, outcome fee |
| `share` | Anonymised, opt-in Downshift Index contribution |
| `route` | Which model a request would go to |
| `mcp` | MCP server for agents |
| `demo` | The whole loop offline |

## Honest limits

- The verdict is only as good as the judge. Calibrate it on 50–100 pairs you've labelled yourself.
- "No worse than the current model" is relative: if the current model is wrong, a candidate that copies it still counts as no worse.
- The proxy doesn't stream yet; streaming requests get a clear error.
- OpenTelemetry's GenAI conventions are still evolving, and many tracers don't record message content by default. Turn content capture on for import.
- Change records are evidence for audits and reviews. They are not legal advice or a compliance certificate.
- Replay sends prompts to candidate providers. Use local models or redact logs if that's a problem.

## Roadmap

- [ ] Streaming support in the proxy
- [ ] Embedding-based clustering option
- [ ] Full agent re-runs with tool sandboxes
- [ ] Hosted Downshift Cloud: scheduled re-proofs, new-model alerts, team ledger and approvals
- [ ] Public Downshift Index site

## Contributing and license

See [CONTRIBUTING.md](https://github.com/ArathiS1/downshift/blob/main/CONTRIBUTING.md) and [CHANGELOG.md](https://github.com/ArathiS1/downshift/blob/main/CHANGELOG.md). MIT licence. Built by [Arathi Sivaraj](https://linkedin.com/in/arathisivaraj).
[![M8ven Score](https://m8ven.ai/badge/mcp/arathis1-downshift-jfhqaq?v=e173289c80cf77779a1517a326dbc434)](https://m8ven.ai/mcp/arathis1-downshift-jfhqaq?s=readme)
