"""Model retirements: find which of your models are retiring (watch) and prove the replacement (migrate)."""
from __future__ import annotations

import json
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

from .engine import RunResult
from .ingest import Record


def load_feed(source: str) -> list[dict]:
    """A retirement feed: JSON list of {"model", "provider", "shutdown": "YYYY-MM-DD", "replacement", "source"}.

    `source` is a file path or an http(s) URL (for a feed you or the community maintain).
    """
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=20) as resp:  # noqa: S310 - user-supplied feed
            return json.loads(resp.read().decode())
    return json.loads(Path(source).read_text(encoding="utf-8"))


def _matches(log_model: str, feed_model: str) -> bool:
    a, b = log_model.lower(), feed_model.lower()
    a_short = a.split("/", 1)[-1]
    return a == b or a_short == b or a_short.startswith(b + "-")


def watch(records: list[Record], feed: list[dict], today: date | None = None) -> list[dict]:
    today = today or date.today()
    usage = Counter(r.model for r in records)
    total = sum(usage.values())
    rows = []
    for model, n in usage.most_common():
        hits = [f for f in feed if _matches(model, f["model"])]
        if not hits:
            rows.append({"model": model, "share": n / total, "status": "no notice"})
            continue
        f = min(hits, key=lambda h: h["shutdown"])
        days = (date.fromisoformat(f["shutdown"]) - today).days
        status = "RETIRED" if days < 0 else ("URGENT" if days <= 30 else "PLAN")
        rows.append({"model": model, "share": n / total, "status": status, "shutdown": f["shutdown"],
                     "days_left": days, "replacement": f.get("replacement"), "source": f.get("source")})
    return rows


def migration_summary(result: RunResult, source: str, target: str, deadline: str | None) -> tuple[str, bool]:
    labels = {"SAFE": "READY", "RISKY": "CHECK", "KEEP": "BLOCKED"}
    ready = True
    lines = [f"## Migration readiness: `{source}` -> `{target}`", ""]
    if deadline:
        days = (date.fromisoformat(deadline) - date.today()).days
        lines += [f"Deadline: **{deadline}** ({days} days left).", ""]
    lines += ["| Task type | Traffic | Verdict | No-worse rate (95% CI) | Cost change | p95 latency |",
              "| --- | --- | --- | --- | --- | --- |"]
    blockers = []
    for c in sorted(result.clusters, key=lambda c: -c.share):
        cand = next(x for x in c.candidates if x.model == target)
        label = labels[cand.verdict]
        ready &= label == "READY"
        change = (cand.cost_per_request / c.baseline_cost_per_request - 1) if c.baseline_cost_per_request else 0
        lines.append(f"| {c.name} | {c.share:.0%} | {label} | {cand.no_worse_rate:.1%} "
                     f"({cand.ci_low:.1%}–{cand.ci_high:.1%}) | {change:+.0%} | {cand.latency_p95_ms:.0f} ms |")
        if label != "READY":
            reasons = Counter(f["reason"].split(":")[0] for f in cand.failures)
            top = ", ".join(f"{r} ({n})" for r, n in reasons.most_common(3)) or "low agreement"
            blockers.append(f"- **{c.name}**: {top}. Fix the prompt for `{target}`, try another replacement, "
                            f"or `downshift distill` this task.")
    lines += ["", "**Overall: READY to migrate.**" if ready else "**Overall: NOT READY.** Blocking task types:"]
    lines += blockers
    return "\n".join(lines) + "\n", ready
