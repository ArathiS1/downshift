"""Live safety net: route to proven models, shadow-check them, auto-revert on quality drops, keep a ledger.

    from downshift import GuardedRouter

    def call_llm(model, messages):            # your client: LiteLLM, OpenAI SDK, ...
        return litellm.completion(model=model, messages=messages).choices[0].message.content

    guard = GuardedRouter("downshift-out", call_llm, shadow_rate=0.05, ledger_path="ledger.jsonl")
    text = guard.complete(messages)
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from . import pricing
from .ingest import Record, estimate_tokens, infer_kind
from .judge import get_judge, score
from .router import Router
from .stats import wilson_interval


class CostLimitExceeded(RuntimeError):
    """Raised when the hourly spend cap is reached (protects against cost-exhaustion attacks and runaway agents)."""


class GuardedRouter:
    def __init__(self, out_dir: str | Path, complete_fn: Callable[[str, list], str], *,
                 shadow_rate: float = 0.05, window: int = 100, min_samples: int = 20,
                 threshold: float | None = None, judge_model: str | None = None,
                 ledger_path: str | Path | None = None, prices: dict | None = None,
                 background: bool = True, seed: int | None = None,
                 max_cost_per_hour: float | None = None, spike_factor: float | None = 5.0,
                 clock: Callable[[], float] = time.time):
        self.router = Router.load(out_dir)
        data = json.loads((Path(out_dir) / "routes.json").read_text(encoding="utf-8"))
        self.threshold = threshold if threshold is not None else data["threshold"]
        self.complete_fn = complete_fn
        self.shadow_rate = shadow_rate
        self.min_samples = min_samples
        self.judge = get_judge(judge_model)
        self.prices = prices or {}
        self.windows: dict[str, deque] = {}
        self.window = window
        self.tripped: dict[str, str] = {}  # cluster -> reason
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self._lock = threading.RLock()
        self._rng = random.Random(seed)
        self._pool = ThreadPoolExecutor(max_workers=4) if background else None
        # cost guard
        self.max_cost_per_hour = max_cost_per_hour
        self.spike_factor = spike_factor
        self._clock = clock
        self._spend: deque = deque()            # (ts, cost) over the last hour, all tasks
        self._task_costs: dict[str, deque] = {}  # recent per-call cost per task
        self._task_base: dict[str, float] = {}   # typical per-call cost per task (first 50 calls)
        self._alerted: dict[str, float] = {}

    # ---- public API -------------------------------------------------------------------------
    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_info(messages)[0]

    def spend_last_hour(self) -> float:
        now = self._clock()
        with self._lock:
            while self._spend and now - self._spend[0][0] > 3600:
                self._spend.popleft()
            return sum(c for _, c in self._spend)

    def complete_with_info(self, messages: list[dict]) -> tuple[str, str, str]:
        """Answer the request; returns (text, model used, task name)."""
        if self.max_cost_per_hour is not None and self.spend_last_hour() >= self.max_cost_per_hour:
            self._log({"event": "cost_block", "limit_per_hour": self.max_cost_per_hour})
            raise CostLimitExceeded(f"hourly LLM spend limit ${self.max_cost_per_hour:.2f} reached")
        cid = str(self.router.cluster_for(messages))
        route = self.router.routes.get(cid) or {"model": self.router.default, "baseline_model": self.router.default,
                                                "name": "unrouted"}
        baseline = route["baseline_model"]
        switched = route["model"] != baseline and cid not in self.tripped
        model = route["model"] if switched else baseline

        text = self.complete_fn(model, messages)
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") != "assistant")
        pt, ct = estimate_tokens(prompt_text), estimate_tokens(text)
        cost = self._cost(model, pt, ct)
        base_cost = self._cost(baseline, pt, ct)
        self._log({"event": "call", "task": route["name"], "cluster": cid, "model": model, "baseline": baseline,
                   "cost": cost, "baseline_cost": base_cost, "saved": base_cost - cost})
        self._track_cost(route["name"], cost)

        if switched and self._rng.random() < self.shadow_rate:
            args = (cid, route, messages, text, prompt_text)
            if self._pool:
                self._pool.submit(self._shadow, *args)
            else:
                self._shadow(*args)
        return text, model, route["name"]

    def status(self) -> dict:
        out = {}
        for cid, route in self.router.routes.items():
            w = self.windows.get(cid, deque())
            ok = sum(1 for x in w if x != "loss")
            lo, hi = wilson_interval(ok, len(w)) if w else (None, None)
            out[route["name"]] = {"model": route["model"], "shadow_checks": len(w), "ci_low": lo,
                                  "tripped": self.tripped.get(cid)}
        return out

    def reset(self, task_name: str) -> None:
        """Re-enable a route after you have fixed the cause (re-run `downshift run` first)."""
        for cid, route in self.router.routes.items():
            if route["name"] == task_name:
                with self._lock:
                    self.tripped.pop(cid, None)
                    self.windows.pop(cid, None)
                self._log({"event": "reset", "task": task_name, "cluster": cid})

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)

    # ---- internals --------------------------------------------------------------------------
    def _cost(self, model: str, pt: int, ct: int) -> float:
        """Price a call; an unknown price is logged once and counted as 0 instead of breaking the request."""
        try:
            return pricing.cost(model, pt, ct, self.prices)
        except pricing.PriceUnknown:
            if model not in getattr(self, "_unpriced", set()):
                self._unpriced = getattr(self, "_unpriced", set()) | {model}
                self._log({"event": "price_unknown", "model": model})
            return 0.0

    def _track_cost(self, task: str, cost: float) -> None:
        now = self._clock()
        with self._lock:
            self._spend.append((now, cost))
            recent = self._task_costs.setdefault(task, deque(maxlen=50))
            recent.append(cost)
            if task not in self._task_base and len(recent) == 50:
                self._task_base[task] = sum(recent) / 50
            base = self._task_base.get(task)
            if not (base and self.spike_factor) or len(recent) < 10:
                return
            avg = sum(list(recent)[-10:]) / 10
            if avg > base * self.spike_factor and now - self._alerted.get(task, 0) > 3600:
                self._alerted[task] = now
                self._log({"event": "cost_alert", "task": task, "avg_cost_last_10": avg, "typical_cost": base,
                           "factor": round(avg / base, 1)})

    def _shadow(self, cid, route, messages, text, prompt_text):
        base_text = self.complete_fn(route["baseline_model"], messages)
        rec = Record(id="live", model=route["baseline_model"], messages=messages, response=base_text,
                     kind=infer_kind(base_text))
        outcome = score(rec, text, self.judge).result
        pt, ct = estimate_tokens(prompt_text), estimate_tokens(base_text)
        self._log({"event": "shadow", "task": route["name"], "cluster": cid, "outcome": outcome,
                   "shadow_cost": self._cost(route["baseline_model"], pt, ct)})
        with self._lock:
            w = self.windows.setdefault(cid, deque(maxlen=self.window))
            w.append(outcome)
            if len(w) >= self.min_samples and cid not in self.tripped:
                ok = sum(1 for x in w if x != "loss")
                _, hi = wilson_interval(ok, len(w))
                # Revert only on evidence of harm: even the optimistic (upper) bound is below the bar.
                if hi < self.threshold:
                    reason = (f"live no-worse rate {ok}/{len(w)} = {ok / len(w):.1%}, 95% upper bound {hi:.1%} "
                              f"< {self.threshold:.0%}")
                    self.tripped[cid] = reason
                    self._log({"event": "revert", "task": route["name"], "cluster": cid,
                               "from": route["model"], "to": route["baseline_model"], "reason": reason})

    def _log(self, entry: dict) -> None:
        if not self.ledger_path:
            return
        entry["ts"] = time.time()
        with self._lock, open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def summarize_ledger(path: str | Path, fee: float = 0.15) -> str:
    calls = routed = 0
    saved = shadow_cost = 0.0
    outcomes: Counter = Counter()
    reverts = []
    cost_alerts: list = []
    blocks = 0
    per_task: dict[str, float] = Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e["event"] == "call":
            calls += 1
            routed += e["model"] != e["baseline"]
            saved += e["saved"]
            per_task[e["task"]] += e["saved"]
        elif e["event"] == "shadow":
            outcomes[e["outcome"]] += 1
            shadow_cost += e.get("shadow_cost", 0.0)
        elif e["event"] == "revert":
            reverts.append(e)
        elif e["event"] == "cost_alert":
            cost_alerts.append(e)
        elif e["event"] == "cost_block":
            blocks += 1
    net = saved - shadow_cost
    checks = sum(outcomes.values())
    lines = ["## Downshift savings ledger", "",
             f"- Calls: **{calls:,}** ({routed:,} on a cheaper proven model)",
             f"- Gross savings: **${saved:,.2f}**; shadow-check cost: ${shadow_cost:,.2f}; "
             f"**net verified savings: ${net:,.2f}**",
             f"- Shadow checks: {checks:,} ({outcomes['win'] + outcomes['tie']:,} no worse, "
             f"{outcomes['loss']:,} worse)",
             f"- Automatic reverts: {len(reverts)}"]
    for r in reverts:
        lines.append(f"    - `{r['task']}`: {r['from']} -> {r['to']} ({r['reason']})")
    lines.append(f"- Cost alerts: {len(cost_alerts)}; calls blocked by the hourly cap: {blocks}")
    for a in cost_alerts:
        lines.append(f"    - `{a['task']}`: recent calls cost {a['factor']}x the usual")
    lines += ["", "| Task type | Net saved |", "| --- | --- |"]
    lines += [f"| {t} | ${v:,.2f} |" for t, v in sorted(per_task.items(), key=lambda x: -x[1])]
    if fee:
        lines += ["", f"Outcome fee at {fee:.0%} of net verified savings: **${max(net, 0) * fee:,.2f}**"]
    return "\n".join(lines) + "\n"
