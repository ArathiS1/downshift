"""Record LLM calls in Downshift's log format, from any app.

Option 1: let Downshift make the call (uses LiteLLM, so any provider works):

    from downshift.capture import Recorder
    rec = Recorder("logs.jsonl")
    text = rec.completion("gpt-4.1", messages, task="ticket_triage")

Option 2: you already have the answer from your own client; just log it:

    from downshift.capture import record
    record("logs.jsonl", model="gpt-4.1", messages=messages, response=text, task="ticket_triage")

For agents, pass the same trace_id for every step of one run and a step name for each call.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

_lock = threading.Lock()


def record(path: str | Path, *, model: str, messages: list[dict], response: str,
           prompt_tokens: int | None = None, completion_tokens: int | None = None,
           task: str | None = None, trace_id: str | None = None, step: str | None = None,
           id: str | None = None) -> dict:
    row = {
        "id": id or uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "messages": messages,
        "response": response,
    }
    if prompt_tokens is not None:
        row["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        row["completion_tokens"] = completion_tokens
    if trace_id:
        row["trace_id"] = trace_id
    if step:
        row["step"] = step
    if task:
        row["meta"] = {"task": task}
    with _lock, open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


class Recorder:
    """Calls a model through LiteLLM and logs the call. Errors are raised, not logged."""

    def __init__(self, path: str | Path, completion_fn: Callable | None = None, **defaults):
        self.path = Path(path)
        self.defaults = defaults  # e.g. temperature=0
        if completion_fn is None:
            import litellm

            completion_fn = litellm.completion
        self._completion = completion_fn

    def completion(self, model: str, messages: list[dict], *, task: str | None = None,
                   trace_id: str | None = None, step: str | None = None, **kwargs) -> str:
        resp = self._completion(model=model, messages=messages, **{**self.defaults, **kwargs})
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        record(self.path, model=model, messages=messages, response=text,
               prompt_tokens=getattr(usage, "prompt_tokens", None),
               completion_tokens=getattr(usage, "completion_tokens", None),
               task=task, trace_id=trace_id, step=step)
        return text
