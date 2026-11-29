"""Build an anonymised, opt-in contribution to the public Downshift Index.

Only aggregates leave: kind of task, model pair, sample size, rates and cost ratio.
No prompts, outputs, task names or company names. Review the file before sharing it.
"""
from __future__ import annotations

import json
from pathlib import Path


def _bucket(n: int) -> str:
    for edge in (100, 1_000, 10_000, 100_000):
        if n < edge:
            return f"<{edge:,}"
    return ">=100,000"


def build(out_dir: str | Path, domain: str | None = None) -> dict:
    out = Path(out_dir)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    entries = []
    for c in res["clusters"]:
        kind = max(c["kinds"], key=c["kinds"].get)
        unit = "agent_step" if c.get("steps") else "request"
        for m in c["candidates"]:
            entries.append({
                "task_kind": kind, "unit": unit, "domain": domain, "volume_bucket": _bucket(c["size"]),
                "baseline_model": c["baseline_model"], "candidate_model": m["model"], "n": m["n"],
                "no_worse_rate": round(m["no_worse_rate"], 4),
                "ci95": [round(m["ci_low"], 4), round(m["ci_high"], 4)], "verdict": m["verdict"],
                "cost_ratio": round(m["cost_per_request"] / c["baseline_cost_per_request"], 4)
                if c["baseline_cost_per_request"] else None,
                "judge": res["judge"],
            })
    payload = {"schema": "downshift-index/v1", "threshold": res["threshold"], "entries": entries}
    (out / "index_contribution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
