"""MCP server: let AI agents and coding assistants ask Downshift before they change a model.

    downshift mcp            # stdio; add it to Claude Code, Cursor or any MCP client

Example client config:
    {"mcpServers": {"downshift": {"command": "downshift", "args": ["mcp"]}}}

Read-only tools by default. `downshift_run` spends money on replays, so it requires an explicit max_cost.
"""
from __future__ import annotations

import json
from pathlib import Path


def tool_verdicts(out_dir: str = "downshift-out") -> dict:
    """Per-task verdicts, routes and projected savings from a Downshift run."""
    r = json.loads((Path(out_dir) / "results.json").read_text(encoding="utf-8"))
    return {
        "monthly_savings": round(r["monthly_savings"], 2),
        "baseline_monthly_cost": round(r["baseline_monthly_cost"], 2),
        "threshold": r["threshold"],
        "tasks": [{"task": c["name"], "traffic_share": round(c["share"], 3), "from": c["baseline_model"],
                   "to": c["recommended_model"], "verdict": c["recommended_verdict"],
                   "monthly_savings": round(c["monthly_savings"], 2)} for c in r["clusters"]],
    }


def tool_route(prompt: str, out_dir: str = "downshift-out") -> dict:
    """Which model Downshift would use for this prompt, and the task type it belongs to."""
    from .router import Router

    router = Router.load(out_dir)
    cid = str(router.cluster_for(prompt))
    route = router.routes.get(cid, {})
    return {"task": route.get("name"), "model": route.get("model"), "verdict": route.get("verdict"),
            "baseline_model": route.get("baseline_model")}


def tool_change_record(out_dir: str = "downshift-out") -> dict:
    """The audit record for a run: inputs, method, decisions, approvals, and whether files still verify."""
    from .audit import load, verify

    rec = load(out_dir)
    ok, problems = verify(out_dir)
    return {"id": rec["id"], "created_at": rec["created_at"], "decisions": rec["decisions"],
            "approvals": rec["approvals"], "verified": ok, "problems": problems}


def tool_ledger(path: str = "ledger.jsonl") -> str:
    """Verified savings, shadow checks, reverts and cost alerts from a live ledger (markdown)."""
    from .guard import summarize_ledger

    return summarize_ledger(path, fee=0)


def tool_run(logs: str, candidates: str, max_cost: float, out_dir: str = "downshift-out",
             judge: str | None = None, group_by: str = "auto") -> dict:
    """Replay logs on candidate models (comma-separated) and return verdicts. Spends money: max_cost in USD caps it."""
    from typer.testing import CliRunner

    from .cli import app

    args = ["run", logs, "-c", candidates, "--out", out_dir, "--max-cost", str(max_cost), "--yes",
            "--group-by", group_by]
    if judge:
        args += ["--judge", judge]
    res = CliRunner().invoke(app, args)
    if res.exit_code != 0:
        return {"ok": False, "exit_code": res.exit_code, "output": res.output[-2000:]}
    return {"ok": True, **tool_verdicts(out_dir)}


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as Server  # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server  # mcp 1.x
        except ImportError as exc:
            raise SystemExit('The MCP server needs the MCP SDK: pip install -e ".[mcp]"') from exc
    server = Server("downshift", instructions="Prove model changes on real traffic before making them. "
                                              "Check verdicts and routes before switching any LLM model.")
    for fn, name in ((tool_verdicts, "downshift_verdicts"), (tool_route, "downshift_route"),
                     (tool_change_record, "downshift_change_record"), (tool_ledger, "downshift_ledger"),
                     (tool_run, "downshift_run")):
        server.tool(name=name)(fn)
    return server


def main() -> None:
    build_server().run("stdio")
