"""Audit-ready model change records.

Every `run` / `migrate` writes `change_record.json` (+ a readable `change_record.md`): what was evaluated, on which
data (SHA-256 of every input and output file), by which judge and threshold, what was decided per task, and who
approved it. `verify` re-hashes the files so tampering is visible; `approve` adds a sign-off bound to the record's
content hash. These records support the record-keeping, monitoring and change-management evidence that audits and
AI regulation ask for. They are evidence, not legal advice or a compliance certificate.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import __version__

TRACKED = ["results.json", "routes.json", "evalset.jsonl", "answers.jsonl", "litellm_config.yaml", "report.html"]


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(record: dict) -> str:
    body = {k: v for k, v in record.items() if k not in ("approvals", "content_sha256")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def write_change_record(out: str | Path, result, *, logs_path: str | None, candidates: list[str], judge: str,
                        calibration: dict | None = None) -> dict:
    out = Path(out)
    decisions = []
    for c in result.clusters:
        best = next((m for m in c.candidates if m.model == c.recommended_model), None)
        decisions.append({
            "task": c.name, "traffic_share": round(c.share, 4), "from": c.baseline_model,
            "to": c.recommended_model, "verdict": c.recommended_verdict,
            "evidence": None if best is None else {
                "n": best.n, "no_worse_rate": round(best.no_worse_rate, 4),
                "ci95": [round(best.ci_low, 4), round(best.ci_high, 4)],
                "cost_per_request": best.cost_per_request},
        })
    record = {
        "schema": "downshift-change-record/v1",
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tool": f"downshift {__version__}",
        "mode": result.mode,
        "migration": result.migration,
        "inputs": {"logs": logs_path, "logs_sha256": _sha256(Path(logs_path)) if logs_path else None,
                   "requests": result.total_requests},
        "method": {"candidates": candidates, "judge": judge, "threshold": result.threshold,
                   "rule": "SAFE when the 95% Wilson lower bound of the no-worse rate >= threshold",
                   "judge_calibration": calibration},
        "decisions": decisions,
        "projected": {"baseline_monthly_cost": result.baseline_monthly_cost,
                      "projected_monthly_cost": result.projected_monthly_cost,
                      "monthly_savings": result.monthly_savings},
        "artifacts": {name: _sha256(out / name) for name in TRACKED},
        "approvals": [],
    }
    record["content_sha256"] = _canonical(record)
    (out / "change_record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "change_record.md").write_text(render_md(record), encoding="utf-8")
    return record


def render_md(r: dict) -> str:
    lines = [f"# Model change record `{r['id'][:12]}`", "",
             f"- Created: {r['created_at']} by {r['tool']} ({r['mode']})",
             f"- Input: {r['inputs']['logs']} ({r['inputs']['requests']} requests), "
             f"sha256 `{(r['inputs']['logs_sha256'] or '')[:16]}…`",
             f"- Method: candidates {', '.join(r['method']['candidates'])}; judge {r['method']['judge']}; "
             f"threshold {r['method']['threshold']:.0%}",
             f"- Judge calibration: {r['method']['judge_calibration'] or 'not recorded'}",
             f"- Content hash: `{r['content_sha256']}`", "",
             "| Task | Traffic | From | To | Verdict | No-worse (95% CI) |", "| --- | --- | --- | --- | --- | --- |"]
    for d in r["decisions"]:
        ev = d["evidence"]
        ci = f"{ev['no_worse_rate']:.1%} ({ev['ci95'][0]:.1%}-{ev['ci95'][1]:.1%})" if ev else "-"
        lines.append(f"| {d['task']} | {d['traffic_share']:.0%} | {d['from']} | {d['to']} | {d['verdict']} | {ci} |")
    lines += ["", "## Approvals", ""]
    lines += [f"- {a['by']} at {a['at']}: {a.get('note') or ''}" for a in r["approvals"]] or ["- none yet"]
    return "\n".join(lines) + "\n"


def load(out: str | Path) -> dict:
    return json.loads((Path(out) / "change_record.json").read_text(encoding="utf-8"))


def approve(out: str | Path, by: str | None = None, note: str | None = None) -> dict:
    out = Path(out)
    r = load(out)
    if _canonical(r) != r["content_sha256"]:
        raise ValueError("change record was modified after it was written; re-run the analysis")
    r["approvals"].append({"by": by or getpass.getuser(), "at": datetime.now(timezone.utc).isoformat(),
                           "note": note, "content_sha256": r["content_sha256"]})
    (out / "change_record.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "change_record.md").write_text(render_md(r), encoding="utf-8")
    return r


def verify(out: str | Path) -> tuple[bool, list[str]]:
    out = Path(out)
    r = load(out)
    problems = []
    if _canonical(r) != r["content_sha256"]:
        problems.append("record content changed after it was written")
    for name, expected in r["artifacts"].items():
        if expected and _sha256(out / name) != expected:
            problems.append(f"{name} changed since the record was written")
    logs = r["inputs"].get("logs")
    if logs and r["inputs"].get("logs_sha256") and Path(logs).exists() and _sha256(Path(logs)) != r["inputs"]["logs_sha256"]:
        problems.append("the input log file changed since the analysis")
    for a in r["approvals"]:
        if a.get("content_sha256") != r["content_sha256"]:
            problems.append(f"approval by {a['by']} was for a different record")
    return not problems, problems


def is_approved(out: str | Path) -> bool:
    try:
        r = load(out)
    except FileNotFoundError:
        return False
    ok, _ = verify(out)
    return ok and any(a.get("content_sha256") == r["content_sha256"] for a in r["approvals"])
