"""The core loop: sample -> replay -> judge -> verdict -> savings (per request and per completed task)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import pricing
from .ingest import Record
from .judge import score
from .providers import complete
from .stats import percentile, wilson_interval


@dataclass
class CandidateResult:
    model: str
    n: int
    wins: int
    ties: int
    losses: int
    errors: int
    no_worse_rate: float
    ci_low: float
    ci_high: float
    cost_per_request: float
    latency_p50_ms: float
    latency_p95_ms: float
    verdict: str  # SAFE | RISKY | KEEP
    failures: list[dict] = field(default_factory=list)

    @property
    def effective_cost(self) -> float:
        """Cost per *successful* request: a model that fails more must be retried more."""
        return self.cost_per_request / max(self.no_worse_rate, 1e-6)


@dataclass
class ClusterResult:
    id: int
    name: str
    size: int
    share: float
    kinds: dict
    baseline_model: str
    baseline_cost_per_request: float
    candidates: list[CandidateResult]
    recommended_model: str
    recommended_verdict: str
    recommended_success_rate: float
    recommended_cost_per_request: float
    monthly_savings: float
    steps: list[str] = field(default_factory=list)


@dataclass
class TaskEconomics:
    """Agent view: cost per completed task (one trace = one task)."""
    traces: int
    avg_steps: float
    baseline_cost_per_task: float
    naive_cost_per_task: float          # new routes, ignoring failures
    projected_cost_per_task: float      # new routes, divided by P(all steps succeed)
    projected_success_rate: float
    monthly_tasks: float
    monthly_savings: float


@dataclass
class RunResult:
    mode: str  # "optimize" | "migrate"
    total_requests: int
    monthly_requests: float
    volume_note: str
    threshold: float
    judge: str
    baseline_monthly_cost: float
    projected_monthly_cost: float
    clusters: list[ClusterResult]
    tasks: TaskEconomics | None = None
    logs_path: str | None = None
    migration: dict | None = None

    @property
    def monthly_savings(self) -> float:
        return self.baseline_monthly_cost - self.projected_monthly_cost

    def to_dict(self) -> dict:
        d = asdict(self)
        d["monthly_savings"] = self.monthly_savings
        return d


def monthly_volume(records: list[Record], assume_days: float) -> tuple[float, str, float]:
    stamps = []
    for r in records:
        if r.timestamp:
            try:
                stamps.append(datetime.fromisoformat(str(r.timestamp).replace("Z", "+00:00")))
            except ValueError:
                pass
    if len(stamps) >= 2:
        span_days = max((max(stamps) - min(stamps)).total_seconds() / 86400, 1.0)
        return len(records) / span_days * 30, f"extrapolated from {span_days:.1f} days of timestamps", span_days
    return len(records) / assume_days * 30, f"assumed logs cover {assume_days:g} days (no timestamps)", assume_days


def sample_clusters(records, cluster_ids, per_cluster: int, seed: int = 0) -> dict[int, list[Record]]:
    rng = random.Random(seed)
    by_cluster: dict[int, list[Record]] = {}
    for r, c in zip(records, cluster_ids):
        by_cluster.setdefault(c, []).append(r)
    return {c: rng.sample(rs, min(per_cluster, len(rs))) for c, rs in sorted(by_cluster.items())}


def estimate_replay_cost(samples: dict[int, list[Record]], candidates: list[str], overrides) -> float:
    total = 0.0
    for recs in samples.values():
        for r in recs:
            for m in candidates:
                total += pricing.cost(m, r.prompt_tokens, r.completion_tokens, overrides)
    return total


def evaluate_candidate(model, recs, judge, overrides, threshold, workers=8, answers=None) -> CandidateResult:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        completions = list(pool.map(lambda r: complete(model, r), recs))
    outcomes, failures, costs, latencies, errors = [], [], [], [], 0
    for r, comp in zip(recs, completions):
        if comp.error:
            errors += 1
            outcomes.append("loss")
            failures.append({"id": r.id, "reason": f"error: {comp.error[:200]}"})
            continue
        out = score(r, comp.text, judge)
        outcomes.append(out.result)
        if answers is not None:
            answers.append({"id": r.id, "model": model, "kind": r.kind, "prompt": r.prompt_text,
                            "baseline": r.response, "candidate": comp.text, "outcome": out.result})
        if out.result == "loss" and len(failures) < 5:
            failures.append({"id": r.id, "reason": out.detail, "prompt": r.prompt_text[:400],
                             "expected": r.response[:400], "got": comp.text[:400]})
        costs.append(pricing.cost(model, comp.prompt_tokens, comp.completion_tokens, overrides))
        latencies.append(comp.latency_ms)
    c = Counter(outcomes)
    n = len(recs)
    ok = c["win"] + c["tie"]
    lo, hi = wilson_interval(ok, n)
    rate = ok / n if n else 0.0
    verdict = "SAFE" if lo >= threshold else ("RISKY" if rate >= threshold else "KEEP")
    return CandidateResult(
        model=model, n=n, wins=c["win"], ties=c["tie"], losses=c["loss"], errors=errors,
        no_worse_rate=rate, ci_low=lo, ci_high=hi,
        cost_per_request=sum(costs) / len(costs) if costs else 0.0,
        latency_p50_ms=percentile(latencies, 50), latency_p95_ms=percentile(latencies, 95),
        verdict=verdict, failures=failures,
    )


def _task_economics(records, cluster_ids, clusters: list[ClusterResult], overrides, span_days) -> TaskEconomics | None:
    traced = [(r, c) for r, c in zip(records, cluster_ids) if r.trace_id]
    if not traced:
        return None
    by_id = {c.id: c for c in clusters}
    traces: dict[str, list[tuple[Record, int]]] = defaultdict(list)
    for r, c in traced:
        traces[r.trace_id].append((r, c))
    base_total = naive_total = projected_total = success_sum = 0.0
    for steps in traces.values():
        base = naive = 0.0
        p_success = 1.0
        for r, cid in steps:
            own = pricing.cost(r.model, r.prompt_tokens, r.completion_tokens, overrides)
            base += own
            cl = by_id[cid]
            if cl.recommended_model == cl.baseline_model:
                naive += own
            else:
                naive += cl.recommended_cost_per_request
                p_success *= cl.recommended_success_rate
        base_total += base
        naive_total += naive
        projected_total += naive / max(p_success, 1e-6)
        success_sum += p_success
    n = len(traces)
    monthly_tasks = n / span_days * 30
    return TaskEconomics(
        traces=n, avg_steps=len(traced) / n,
        baseline_cost_per_task=base_total / n, naive_cost_per_task=naive_total / n,
        projected_cost_per_task=projected_total / n, projected_success_rate=success_sum / n,
        monthly_tasks=monthly_tasks,
        monthly_savings=monthly_tasks * (base_total - projected_total) / n,
    )


def run(records, cluster_ids, names, candidates, judge, overrides, *, per_cluster=50,
        threshold=0.9, assume_days=30.0, monthly_requests=None, require_cheaper=True,
        mode="optimize", progress=None, answers=None) -> tuple[RunResult, dict[int, list[Record]]]:
    samples = sample_clusters(records, cluster_ids, per_cluster)
    monthly, note, span_days = monthly_volume(records, assume_days)
    if monthly_requests:
        span_days = span_days * monthly / float(monthly_requests)
        monthly, note = float(monthly_requests), "set with --monthly-requests"
    total = len(records)
    sizes = Counter(cluster_ids)
    clusters: list[ClusterResult] = []
    base_month = proj_month = 0.0

    for cid, recs in samples.items():
        members = [r for r, c in zip(records, cluster_ids) if c == cid]
        baseline_model = Counter(r.model for r in members).most_common(1)[0][0]
        base_cost = sum(pricing.cost(r.model, r.prompt_tokens, r.completion_tokens, overrides)
                        for r in members) / len(members)
        results = []
        for m in candidates:
            if progress:
                progress(f"'{names[cid]}' -> {m} ({len(recs)} samples)")
            results.append(evaluate_candidate(m, recs, judge, overrides, threshold, answers=answers))
        safe = [c for c in results if c.verdict == "SAFE"
                and (not require_cheaper or c.effective_cost < base_cost)]
        best = min(safe, key=lambda c: c.effective_cost) if safe else None
        share = sizes[cid] / total
        cluster_month = share * monthly
        rec_cost = best.effective_cost if best else base_cost
        base_month += cluster_month * base_cost
        proj_month += cluster_month * rec_cost
        clusters.append(ClusterResult(
            id=cid, name=names[cid], size=sizes[cid], share=share,
            kinds=dict(Counter(r.kind for r in members)), baseline_model=baseline_model,
            baseline_cost_per_request=base_cost, candidates=results,
            recommended_model=best.model if best else baseline_model,
            recommended_verdict="SAFE" if best else "KEEP",
            recommended_success_rate=best.no_worse_rate if best else 1.0,
            recommended_cost_per_request=best.cost_per_request if best else base_cost,
            monthly_savings=cluster_month * (base_cost - rec_cost),
            steps=sorted({r.step for r in members if r.step}),
        ))

    result = RunResult(mode, total, monthly, note, threshold, judge.name, base_month, proj_month, clusters)
    result.tasks = _task_economics(records, cluster_ids, clusters, overrides, span_days)
    return result, samples
