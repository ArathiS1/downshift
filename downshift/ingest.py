"""Load LLM request/response logs into a common Record format."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Record:
    id: str
    model: str
    messages: list[dict]
    response: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    timestamp: str | None = None
    kind: str = "text"  # "json" | "label" | "text"
    meta: dict = field(default_factory=dict)
    trace_id: str | None = None  # agent run this call belongs to
    step: str | None = None      # agent step name, e.g. "plan", "tool_args"

    @property
    def prompt_text(self) -> str:
        return "\n".join(
            str(m.get("content", "")) for m in self.messages if m.get("role") != "assistant"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "model": self.model,
            "messages": self.messages,
            "response": self.response,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "timestamp": self.timestamp,
            "kind": self.kind,
            "meta": self.meta,
            "trace_id": self.trace_id,
            "step": self.step,
        }


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token)."""
    return max(1, len(text) // 4)


def strip_fences(text: str) -> str:
    """Remove a Markdown code fence (```json ... ```) that many models wrap JSON in."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def infer_kind(response: str) -> str:
    text = strip_fences(response)
    if text.startswith(("{", "[")):
        try:
            json.loads(text)
            return "json"
        except ValueError:
            pass
    if len(text.split()) <= 4 and "." not in text.rstrip(".") and "\n" not in text:
        return "label"
    return "text"


def _parse_line(obj: dict[str, Any], idx: int) -> Record:
    # Format A: native Downshift format
    if "messages" in obj and "response" in obj:
        messages, response, model = obj["messages"], obj["response"], obj.get("model", "unknown")
        usage = obj
    # Format B: OpenAI-style request/response pair
    elif "request" in obj and "response" in obj and isinstance(obj["response"], dict):
        req, resp = obj["request"], obj["response"]
        messages = req.get("messages", [])
        model = req.get("model") or resp.get("model", "unknown")
        response = resp["choices"][0]["message"]["content"]
        u = resp.get("usage", {})
        usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
    # Format C: simple input/output
    elif "input" in obj and "output" in obj:
        messages = [{"role": "user", "content": obj["input"]}]
        response, model = obj["output"], obj.get("model", "unknown")
        usage = obj
    else:
        raise ValueError(f"line {idx + 1}: unrecognised log format (keys: {sorted(obj)})")

    if not isinstance(response, str):
        response = json.dumps(response)
    prompt = "\n".join(str(m.get("content", "")) for m in messages)
    return Record(
        id=str(obj.get("id", idx)),
        model=model,
        messages=messages,
        response=response,
        prompt_tokens=int(usage.get("prompt_tokens") or estimate_tokens(prompt)),
        completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(response)),
        timestamp=obj.get("timestamp"),
        kind=obj.get("kind") or infer_kind(response),
        meta=obj.get("meta", {}),
        trace_id=obj.get("trace_id"),
        step=obj.get("step"),
    )


def load_logs(path: str | Path) -> list[Record]:
    records: list[Record] = []
    with open(path, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            records.append(_parse_line(json.loads(line), idx))
    if not records:
        raise ValueError(f"no records found in {path}")
    # An empty answer can't be a baseline: a candidate would be graded against nothing.
    good = [r for r in records if r.response.strip()]
    skipped = len(records) - len(good)
    if skipped:
        import sys
        print(f"Skipped {skipped} of {len(records)} logged calls with an empty answer "
              "(often a reasoning model that used its whole token budget thinking).", file=sys.stderr)
    if not good:
        raise ValueError(f"every answer in {path} is empty")
    return good


def save_records(records: list[Record], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict()) + "\n")
