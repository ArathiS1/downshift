"""CI gate: re-check every switched route on the saved eval set; fail the build on regressions."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .engine import evaluate_candidate
from .ingest import load_logs


def run_gate(out_dir: str | Path, judge, overrides, threshold: float | None = None) -> tuple[bool, str]:
    out = Path(out_dir)
    routes_data = json.loads((out / "routes.json").read_text(encoding="utf-8"))
    threshold = threshold if threshold is not None else routes_data["threshold"]
    records = load_logs(out / "evalset.jsonl")
    by_cluster = defaultdict(list)
    for r in records:
        by_cluster[str(r.meta["downshift_cluster"])].append(r)

    rows, ok = [], True
    for cid, route in routes_data["routes"].items():
        if route["model"] == route["baseline_model"]:
            rows.append(f"| {route['name']} | {route['model']} | kept on baseline | - |")
            continue
        res = evaluate_candidate(route["model"], by_cluster[cid], judge, overrides, threshold)
        passed = res.ci_low >= threshold
        ok &= passed
        rows.append(f"| {route['name']} | {route['model']} | {res.no_worse_rate:.1%} "
                    f"(95% CI {res.ci_low:.1%}–{res.ci_high:.1%}) | {'PASS' if passed else 'FAIL'} |")

    summary = "\n".join([
        f"### Downshift gate: {'passed' if ok else 'FAILED'}",
        "",
        f"Each switched task type must stay \"no worse\" than the baseline with a 95% lower bound >= {threshold:.0%}.",
        "",
        "| Task type | Routed model | No-worse rate | Result |",
        "| --- | --- | --- | --- |",
        *rows,
    ])
    (out / "gate_summary.md").write_text(summary + "\n", encoding="utf-8")
    return ok, summary


def calibrate(labels_path: str | Path, judge) -> dict:
    """Agreement between the judge and human labels.

    labels file (JSONL): {"prompt": ..., "a": ..., "b": ..., "human": "A" | "B" | "TIE"}
    """
    agree = total = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with open(labels_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            want = row["human"].strip().upper()
            if want not in ("A", "B", "TIE"):
                continue  # unlabelled row
            got = judge.compare(row["prompt"], row["a"], row["b"])
            confusion[want][got] += 1
            agree += got == want
            total += 1
    return {"n": total, "agreement": agree / total if total else 0.0,
            "confusion": {k: dict(v) for k, v in confusion.items()}}

