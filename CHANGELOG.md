# Changelog

## 0.4.0 — 2027 edition

Published on PyPI as **`downshift-llm`**; the command is still `downshift`.

### Fixes from the first real-provider run ([case study](docs/case-studies/sarvam-2026-11.md))

- **Empty answers.** Logged calls with an empty answer are skipped with a warning. Reasoning models can spend a small `max_tokens` budget entirely on thinking.
- **Code-fenced JSON.** Code-fenced JSON (```` ```json … ``` ````) is detected and compared field by field.
- **Deterministic judging.** LLM judge decisions are cached, so the same answers always get the same verdict and re-runs cost nothing.
- **Unknown prices fail clearly.** They now stop `run`, `migrate` and route-mode `serve` with a message, instead of dropping proxy connections.
- **`examples/send_test_traffic.py`.** Sends realistic traffic through the proxy and shows which model answered.
- **CI.** Runs on Windows, macOS and Linux, on Python 3.10–3.13. Tagged releases publish to PyPI and GitHub Releases automatically.

### New features

- **Drop-in proxy (`downshift serve`).** An OpenAI-compatible endpoint. Record mode logs traffic with zero code changes. Route mode sends each task to its proven model, shadow-checks, auto-reverts and logs to the ledger. It only reroutes requests for the model the routes were proven against, binds to localhost by default, and needs `--key` on public addresses.
- **Trace importers (`downshift import`).** OpenTelemetry GenAI semantic conventions (OTLP/JSON or flat spans, including span events), OpenInference (`llm.*`) and Langfuse generation exports.
- **Change records.** Every `run` and `migrate` writes `change_record.json` and `.md`: input and output SHA-256 hashes, method, per-task decisions and evidence. `approve` adds a sign-off bound to the content hash, `verify` detects tampering, `calibrate --record` stores judge agreement, and `gate --require-approval` blocks unapproved changes.
- **Cost guard.** `GuardedRouter(max_cost_per_hour=…)` blocks calls past an hourly cap (HTTP 429 from the proxy), and per-task cost-spike alerts appear in the ledger.
- **Scout (`downshift scout`).** Suggests cheaper candidates priced on your real token mix, from LiteLLM's price table or your own.
- **MCP server (`downshift mcp`).** Tools for verdicts, routes, change records, the ledger and capped runs; works with MCP SDK 1.x and 2.x.
- **`answers.jsonl`.** Every replayed answer is saved, which is what feeds `labelset` and the change record.

## 0.3.0

- **Replay cache.** Answers are stored in `.downshift-cache/` and reused, so re-runs cost nothing for calls already made. `--no-cache` forces fresh calls.
- **`--max-cost`.** `run` and `migrate` stop before replaying if the estimated cost is above your limit.
- **`downshift doctor`.** Checks Python, optional extras, API keys (names only) and a local Ollama server.
- **`downshift init`.** Creates `prices.json`, `retirements.json` and `.gitignore` entries.
- **`downshift labelset`.** Exports free-text answer pairs for human labelling, to calibrate the judge.
- **Capture.** `downshift.capture.Recorder` and `record()` log any app's LLM calls in Downshift's format.
- **Real-data generator.** `examples/make_real_logs.py` builds real traffic from public datasets (banking77, sql-create-context, CNN/DailyMail).
- **Terminal output.** Summaries print as clean tables.
- **JSON judging.** The order of plain lists in JSON outputs no longer counts as a difference.
- **Windows fix.** Every file is read and written as UTF-8, and console output can no longer crash on symbols.

## 0.2.0

- The loop: prove, make (`distill`), route, watch and revert (`GuardedRouter`), plus a savings ledger.
- Agent traces: step-level routing and cost per completed task, including retries.
- Retirement checks: `watch` and `migrate`.
- `share`: anonymised Downshift Index contributions.
- Redesigned HTML report.

## 0.1.0

- First release: replay, cluster, judge, confidence-interval verdicts, HTML report, LiteLLM config export, CI gate.
