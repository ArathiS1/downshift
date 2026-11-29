"""Model prices in USD per 1M tokens: (input, output).

Lookup order: your --prices JSON file -> built-in mock prices -> LiteLLM's price table.
Provider prices change often; pass a --prices file to use your negotiated rates.
"""
from __future__ import annotations

import json
from pathlib import Path

MOCK_PRICES = {
    "mock/frontier": (5.00, 15.00),
    "mock/mid": (0.80, 3.20),
    "mock/small": (0.10, 0.40),
    "mock/small-ft": (0.20, 0.80),
}


class PriceUnknown(ValueError):
    """No price is known for a model. Add it to a prices file."""


def load_overrides(path: str | Path | None) -> dict[str, tuple[float, float]]:
    if not path:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (float(v["input"]), float(v["output"])) for k, v in raw.items() if not k.startswith("_")}


def price_for(model: str, overrides: dict[str, tuple[float, float]]) -> tuple[float, float]:
    if model in overrides:
        return overrides[model]
    if model in MOCK_PRICES:
        return MOCK_PRICES[model]
    try:
        import litellm

        info = litellm.model_cost.get(model) or litellm.model_cost.get(model.split("/", 1)[-1])
        if info:
            return info["input_cost_per_token"] * 1e6, info["output_cost_per_token"] * 1e6
    except ImportError:
        pass
    raise PriceUnknown(
        f"No price known for '{model}'. Add it to a prices file, e.g.\n"
        f'  {{"{model}": {{"input": 0.15, "output": 0.60}}}}\nand pass --prices prices.json'
    )


def cost(model: str, prompt_tokens: int, completion_tokens: int, overrides) -> float:
    pin, pout = price_for(model, overrides)
    return (prompt_tokens * pin + completion_tokens * pout) / 1e6


def check_known(models, overrides) -> list[str]:
    """Return the models that have no price, so callers can fail early with a clear message."""
    missing = []
    for m in dict.fromkeys(models):
        try:
            price_for(m, overrides)
        except PriceUnknown:
            missing.append(m)
    return missing
