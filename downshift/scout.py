"""New-model scout: which cheaper models are worth testing against the ones in your logs?

Uses LiteLLM's public price table by default (or a JSON table you pass), weighs input/output prices by your
real token mix, and suggests candidates. It only *suggests*: `downshift run` proves.
"""
from __future__ import annotations

from collections import defaultdict

from .ingest import Record


def default_table() -> dict[str, dict]:
    try:
        import litellm
    except ImportError as exc:
        raise SystemExit('Scout needs LiteLLM\'s price table: pip install -e ".[llm]" (or pass --table)') from exc
    out = {}
    for name, info in litellm.model_cost.items():
        if info.get("mode") != "chat" or "input_cost_per_token" not in info:
            continue
        out[name] = {"input": info["input_cost_per_token"] * 1e6, "output": info["output_cost_per_token"] * 1e6,
                     "provider": info.get("litellm_provider", "")}
    return out


def scout(records: list[Record], table: dict[str, dict], top: int = 5, providers: set[str] | None = None) -> list[dict]:
    mix: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in records:
        m = mix[r.model]
        m[0] += r.prompt_tokens
        m[1] += r.completion_tokens
        m[2] += 1
    results = []
    for model, (pt, ct, n) in sorted(mix.items(), key=lambda x: -x[1][2]):
        current = table.get(model) or table.get(model.split("/", 1)[-1])
        if not current:
            results.append({"model": model, "requests": n, "note": "price unknown; add it to the table"})
            continue
        unit = (pt * current["input"] + ct * current["output"]) / max(n, 1) / 1e6
        options = []
        for name, p in table.items():
            if name in (model, model.split("/", 1)[-1]):
                continue
            if providers and p.get("provider", "") not in providers:
                continue
            cost = (pt * p["input"] + ct * p["output"]) / max(n, 1) / 1e6
            if 0 < cost < unit:
                options.append({"model": name, "cost_ratio": round(cost / unit, 4), "provider": p.get("provider", "")})
        options.sort(key=lambda o: o["cost_ratio"], reverse=True)  # closest in price first: most likely to pass
        results.append({"model": model, "requests": n, "cost_per_request": unit, "candidates": options[:top]})
    return results
