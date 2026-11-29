# Contributing to Downshift

Thanks for helping. Downshift's promise is that its verdicts can be trusted, so changes to judging or statistics need a test that shows the behaviour.

## Set up

```bash
git clone https://github.com/ArathiS1/downshift.git
cd downshift
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"
pytest -q
downshift demo
```

## Ground rules

- **No network in tests.** Use `mock/*` models or a fake completion function (see `tests/`).
- **Statistics changes** (`stats.py`, verdict rules, the revert rule) need a test for the false-positive case as well as the true-positive one.
- **Always set `encoding="utf-8"`** when reading or writing files.
- **Keep user data local.** Nothing may send prompts anywhere except the model calls the user asked for.

## Good first issues

- A log importer for Langfuse, LiteLLM or OpenTelemetry exports.
- An embedding-based clustering option.
- More task-specific scorers (for example, executing SQL against a test database).

## Reporting a bug

Include `downshift doctor` output, the command you ran, and the full error. Never paste API keys or private prompts.
