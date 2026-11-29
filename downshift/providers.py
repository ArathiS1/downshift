"""Call candidate models. `mock/*` models run offline for demos and tests;
everything else goes through LiteLLM (OpenAI, Anthropic, Gemini, Groq, Ollama, vLLM, ...)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

from .ingest import Record, estimate_tokens


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    error: str | None = None


def _unit(*parts: str) -> float:
    """Deterministic pseudo-random number in [0, 1)."""
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


# Per-task accuracy of the simulated models (used only by mock/*).
# "mock/small-ft" stands for a small model fine-tuned on the `downshift distill` export.
MOCK_SKILL = {
    "mock/frontier": {"default": 1.0},
    "mock/mid": {"invoice_extraction": 0.99, "ticket_triage": 0.99, "support_reply": 0.93,
                 "sql_generation": 0.86, "agent_plan": 0.9, "agent_tool_args": 0.995,
                 "agent_final_answer": 0.95, "default": 0.92},
    "mock/small": {"invoice_extraction": 0.995, "ticket_triage": 0.995, "support_reply": 0.72,
                   "sql_generation": 0.55, "agent_plan": 0.6, "agent_tool_args": 0.995,
                   "agent_final_answer": 0.8, "default": 0.75},
    "mock/small-ft": {"invoice_extraction": 0.995, "ticket_triage": 0.995, "support_reply": 0.995,
                      "sql_generation": 0.9, "agent_plan": 0.85, "agent_tool_args": 0.995,
                      "agent_final_answer": 0.995, "default": 0.9},
}
MOCK_LATENCY_MS = {"mock/frontier": 1800, "mock/mid": 650, "mock/small": 280, "mock/small-ft": 300}

# Simulated silent provider update: {model: {task: new_skill}}. Used by the demo's live-drift stage.
MOCK_DRIFT: dict[str, dict[str, float]] = {}


def _corrupt(record: Record, seed: float) -> str:
    resp = record.response
    if record.kind == "json":
        try:
            data = json.loads(resp)
            if isinstance(data, dict) and data:
                key = sorted(data)[int(seed * len(data)) % len(data)]
                val = data[key]
                data[key] = (val * 10 if isinstance(val, (int, float)) else "UNKNOWN")
                return json.dumps(data)
        except ValueError:
            pass
        return resp[: len(resp) // 2]
    if record.kind == "label":
        options = ["billing", "bug", "feature_request", "account", "other"]
        wrong = [o for o in options if o != resp.strip()]
        return wrong[int(seed * len(wrong)) % len(wrong)]
    return "Thanks for reaching out. We will look into this and get back to you soon."


def mock_complete(model: str, record: Record) -> Completion:
    task = record.meta.get("task", "default")
    skills = {**MOCK_SKILL.get(model, {"default": 0.8}), **MOCK_DRIFT.get(model, {})}
    skill = skills.get(task, skills["default"])
    salt = record.meta.get("_salt", "")
    roll = _unit(model, record.id, salt)
    text = record.response if roll < skill else _corrupt(record, _unit("c", model, record.id, salt))
    base = MOCK_LATENCY_MS.get(model, 900)
    latency = base * (0.7 + 0.6 * _unit("lat", model, record.id))
    return Completion(text, record.prompt_tokens, estimate_tokens(text), latency)


def litellm_complete(model: str, record: Record, timeout: float = 60.0) -> Completion:
    try:
        import litellm  # imported lazily: heavy dependency, optional for demo/tests
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Real models need LiteLLM: pip install 'downshift[llm]'") from exc
    start = time.perf_counter()
    try:
        resp = litellm.completion(model=model, messages=record.messages, timeout=timeout, temperature=0)
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", None) or record.prompt_tokens
        ct = getattr(usage, "completion_tokens", None) or estimate_tokens(text)
        return Completion(text, pt, ct, (time.perf_counter() - start) * 1000)
    except Exception as exc:  # network/provider errors count as a failed sample
        return Completion("", record.prompt_tokens, 0, (time.perf_counter() - start) * 1000, error=str(exc))


_CACHE = None  # set by set_cache(); mock models are never cached


def set_cache(cache) -> None:
    global _CACHE
    _CACHE = cache


def complete(model: str, record: Record) -> Completion:
    if model.startswith("mock/"):
        return mock_complete(model, record)
    if _CACHE is not None:
        hit = _CACHE.get(model, record.messages)
        if hit is not None:
            return Completion(hit["text"], hit["prompt_tokens"], hit["completion_tokens"], hit["latency_ms"])
    comp = litellm_complete(model, record)
    if _CACHE is not None and comp.error is None:
        _CACHE.put(model, record.messages, {"text": comp.text, "prompt_tokens": comp.prompt_tokens,
                                            "completion_tokens": comp.completion_tokens,
                                            "latency_ms": comp.latency_ms})
    return comp
