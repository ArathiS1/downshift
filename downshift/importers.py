"""Convert traces you already have into Downshift logs.

Supported inputs (JSON or JSONL files):

- **otel**: OpenTelemetry spans following the GenAI semantic conventions (`gen_ai.*` attributes), either as
  OTLP/JSON exports (`resourceSpans -> scopeSpans -> spans`) or as flat span objects with an `attributes` dict.
  OpenInference attributes (`llm.*`, used by Arize Phoenix and others) are understood too.
- **langfuse**: Langfuse observation exports; only `GENERATION` observations are kept.

The GenAI conventions are still marked "development" upstream and SDKs differ, so this importer is tolerant:
it reads the common attribute spellings and skips spans it can't turn into a prompt/answer pair.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def _read_any(path: str | Path) -> list[Any]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    if text[0] == "{":
        try:
            obj = json.loads(text)
            return [obj]
        except ValueError:
            pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _otlp_value(v: dict) -> Any:
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in v:
            return int(v[key]) if key == "intValue" else v[key]
    if "arrayValue" in v:
        return [_otlp_value(x) for x in v["arrayValue"].get("values", [])]
    return None


def _attrs(span: dict) -> dict:
    a = span.get("attributes", {})
    if isinstance(a, list):  # OTLP/JSON: [{"key": ..., "value": {...}}]
        return {x["key"]: _otlp_value(x.get("value", {})) for x in a}
    return dict(a)


def _iter_spans(items: list[Any]) -> Iterator[dict]:
    for it in items:
        if isinstance(it, dict) and "resourceSpans" in it:
            for rs in it["resourceSpans"]:
                for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
                    yield from ss.get("spans", [])
        elif isinstance(it, dict) and ("attributes" in it or "name" in it):
            yield it


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _content_of(msg: Any) -> str:
    """Text of one message in any of the shapes the conventions have used."""
    if isinstance(msg, str):
        return msg
    if not isinstance(msg, dict):
        return ""
    if isinstance(msg.get("content"), str):
        return msg["content"]
    parts = msg.get("parts") or msg.get("content") or []
    out = []
    for p in parts if isinstance(parts, list) else []:
        if isinstance(p, dict) and isinstance(p.get("content", p.get("text")), str):
            out.append(p.get("content", p.get("text")))
    return "\n".join(out)


def _messages_from(value: Any) -> list[dict]:
    value = _maybe_json(value)
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, dict) and "messages" in value:
        value = value["messages"]
    if isinstance(value, list):
        msgs = []
        for m in value:
            if isinstance(m, dict):
                msgs.append({"role": m.get("role", "user"), "content": _content_of(m)})
            elif isinstance(m, str):
                msgs.append({"role": "user", "content": m})
        return [m for m in msgs if m["content"]]
    return []


def _openinference_messages(a: dict, prefix: str) -> list[dict]:
    msgs, i = [], 0
    while f"{prefix}.{i}.message.content" in a or f"{prefix}.{i}.message.role" in a:
        msgs.append({"role": a.get(f"{prefix}.{i}.message.role", "user"),
                     "content": a.get(f"{prefix}.{i}.message.content", "")})
        i += 1
    return msgs


def _span_events(span: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for ev in span.get("events", []) or []:
        out.setdefault(ev.get("name", ""), []).append(_attrs(ev))
    return out


def otel_to_rows(items: list[Any]) -> list[dict]:
    rows = []
    for span in _iter_spans(items):
        a = _attrs(span)
        model = a.get("gen_ai.response.model") or a.get("gen_ai.request.model") or a.get("llm.model_name")
        if not model:
            continue
        msgs = (_messages_from(a.get("gen_ai.input.messages"))
                or _messages_from(a.get("gen_ai.prompt"))
                or _openinference_messages(a, "llm.input_messages"))
        out_msgs = (_messages_from(a.get("gen_ai.output.messages"))
                    or _messages_from(a.get("gen_ai.completion"))
                    or _openinference_messages(a, "llm.output_messages"))
        events = _span_events(span)
        if not msgs:  # older convention: content carried on span events
            for name, role in (("gen_ai.system.message", "system"), ("gen_ai.user.message", "user")):
                for ev in events.get(name, []):
                    if ev.get("content"):
                        msgs.append({"role": role, "content": str(ev["content"])})
        if not out_msgs:
            for ev in events.get("gen_ai.choice", []):
                msg = _maybe_json(ev.get("message"))
                text = _content_of(msg) if msg else ev.get("content")
                if text:
                    out_msgs.append({"role": "assistant", "content": str(text)})
        if not msgs or not out_msgs:
            continue
        system = a.get("gen_ai.system_instructions")
        if system and not any(m["role"] == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": _content_of(_maybe_json(system)) or str(system)})
        row = {
            "id": span.get("spanId") or span.get("span_id") or span.get("context", {}).get("span_id"),
            "model": model,
            "messages": [m for m in msgs if m["role"] != "assistant"],
            "response": out_msgs[-1]["content"],
            "trace_id": span.get("traceId") or span.get("trace_id") or span.get("context", {}).get("trace_id"),
            "step": a.get("gen_ai.agent.name") or span.get("name"),
        }
        pt = a.get("gen_ai.usage.input_tokens") or a.get("llm.token_count.prompt")
        ct = a.get("gen_ai.usage.output_tokens") or a.get("llm.token_count.completion")
        if pt:
            row["prompt_tokens"] = int(pt)
        if ct:
            row["completion_tokens"] = int(ct)
        ts = span.get("startTimeUnixNano") or span.get("start_time")
        if ts:
            row["timestamp"] = _iso(ts)
        rows.append(row)
    return _number_ids(rows)


def langfuse_to_rows(items: list[Any]) -> list[dict]:
    flat: list[dict] = []
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("data"), list):
            flat.extend(it["data"])
        elif isinstance(it, dict) and isinstance(it.get("observations"), list):
            flat.extend(it["observations"])
        else:
            flat.append(it)
    rows = []
    for o in flat:
        if not isinstance(o, dict) or str(o.get("type", "GENERATION")).upper() != "GENERATION" or not o.get("model"):
            continue
        msgs = _messages_from(o.get("input"))
        out = _maybe_json(o.get("output"))
        text = _content_of(out) if isinstance(out, dict) else (out if isinstance(out, str) else
                                                                 json.dumps(out) if out is not None else "")
        if not msgs or not text:
            continue
        usage = o.get("usageDetails") or o.get("usage") or {}
        row = {"id": o.get("id"), "model": o["model"], "messages": [m for m in msgs if m["role"] != "assistant"],
               "response": text, "trace_id": o.get("traceId"), "step": o.get("name"),
               "timestamp": o.get("startTime")}
        pt = usage.get("input") or usage.get("promptTokens") or usage.get("prompt_tokens")
        ct = usage.get("output") or usage.get("completionTokens") or usage.get("completion_tokens")
        if pt:
            row["prompt_tokens"] = int(pt)
        if ct:
            row["completion_tokens"] = int(ct)
        rows.append({k: v for k, v in row.items() if v is not None})
    return _number_ids(rows)


def _iso(ts: Any) -> str | None:
    from datetime import datetime, timezone

    try:
        n = int(ts)
        return datetime.fromtimestamp(n / 1e9, tz=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return str(ts)


def _number_ids(rows: list[dict]) -> list[dict]:
    for i, r in enumerate(rows):
        r["id"] = str(r.get("id") or f"imported_{i:06d}")
    return rows


FORMATS = {"otel": otel_to_rows, "langfuse": langfuse_to_rows}


def convert(path: str | Path, fmt: str, dest: str | Path) -> int:
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    rows = FORMATS[fmt](_read_any(path))
    with open(dest, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)
