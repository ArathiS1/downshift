# Security policy

Downshift handles prompts, model answers and API keys, so security reports matter.

## Reporting a vulnerability

Please **don't open a public issue**. Use GitHub's private reporting (Security → Report a vulnerability) on this repository. Expect a reply within 5 working days.

## How Downshift protects your data

- Runs locally; logs, caches and reports stay on your machine.
- `downshift doctor` shows which API key *names* are set, never their values.
- The proxy binds to `127.0.0.1` by default and refuses a public address without `--key`.
- Example failures in reports have emails, phone numbers and card-like numbers redacted.
- `downshift share` exports aggregates only: no prompts, outputs or task names.

Replaying traffic sends prompts to the candidate providers you choose. Use local models (Ollama, vLLM) or redact logs if that matters for your data.
