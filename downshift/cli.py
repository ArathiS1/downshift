"""downshift: every model change, proven on your own traffic."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional

import typer

from . import pricing
from .cluster import cluster_records
from .engine import estimate_replay_cost, sample_clusters
from .engine import run as run_engine
from .gate import calibrate as calibrate_judge
from .gate import run_gate
from .ingest import load_logs, save_records
from .judge import get_judge
from .report import write_report
from .router import Router, export_routes

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)


def _say(msg: str) -> None:
    typer.echo(msg, err=True)


def _analyse(records, logs: Path, candidates: list[str], out: Path, *, sample=50, threshold=0.9, k=None,
             group_by="auto", judge_model=None, prices=None, days=30.0, monthly_requests=None, yes=False,
             require_cheaper=True, mode="optimize", quiet=False, max_cost=None, use_cache=True):
    from .cache import ReplayCache
    from .providers import set_cache

    out.mkdir(parents=True, exist_ok=True)
    cache = ReplayCache() if use_cache else None
    set_cache(cache)
    overrides = pricing.load_overrides(prices)
    cluster_ids, cmodel = cluster_records(records, k=k, group_by=group_by)
    _say(f"Found {len(cmodel.names)} task types: {', '.join(cmodel.names.values())}")

    missing = pricing.check_known(list(candidates) + [r.model for r in records], overrides)
    if missing:
        _say("No price known for: " + ", ".join(missing) + "\nAdd them to a prices file (USD or your currency "
             "per 1M tokens) and pass --prices prices.json. Example entry:\n"
             f'  "{missing[0]}": {{"input": 1.0, "output": 2.0}}')
        raise typer.Exit(2)
    samples = sample_clusters(records, cluster_ids, sample)
    est = estimate_replay_cost(samples, candidates, overrides)
    n = sum(len(v) for v in samples.values()) * len(candidates)
    _say(f"Replaying {n} calls on {len(candidates)} candidate(s); estimated cost ${est:.2f} (+ judge calls)"
         + ("; cached answers are reused for free" if cache else ""))
    if max_cost is not None and est > max_cost:
        _say(f"Stopped: estimated cost ${est:.2f} is above --max-cost ${max_cost:.2f}. "
             "Lower --sample or test fewer candidates.")
        raise typer.Exit(2)
    if not yes and not all(c.startswith("mock/") for c in candidates):
        typer.confirm("Continue?", abort=True)

    answers: list[dict] = []
    result, samples = run_engine(records, cluster_ids, cmodel.names, candidates, get_judge(judge_model), overrides,
                                 per_cluster=sample, threshold=threshold, assume_days=days,
                                 monthly_requests=monthly_requests, require_cheaper=require_cheaper, mode=mode,
                                 progress=None if quiet else (lambda m: _say(f"  · {m}")), answers=answers)
    result.logs_path = str(logs.resolve())
    if cache and (cache.hits or cache.misses):
        _say(f"Replay cache: {cache.hits} reused, {cache.misses} new calls")

    evalset = []
    for cid, recs in samples.items():
        for r in recs:
            r.meta["downshift_cluster"] = cid
            evalset.append(r)
    save_records(evalset, out / "evalset.jsonl")
    with open(out / "answers.jsonl", "w", encoding="utf-8") as fh:
        for a in answers:
            fh.write(json.dumps(a) + "\n")
    (out / "assignments.json").write_text(json.dumps({r.id: c for r, c in zip(records, cluster_ids)}), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    export_routes(result, cmodel, out)
    write_report(result, out / "report.html")
    from .audit import write_change_record

    write_change_record(out, result, logs_path=result.logs_path, candidates=candidates,
                        judge=get_judge(judge_model).name)
    return result


def _print_summary(result, out: Path) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console(highlight=False)
    pct = 100 * result.monthly_savings / result.baseline_monthly_cost if result.baseline_monthly_cost else 0
    console.print(f"\n[bold]Projected savings:[/bold] [bold green]${result.monthly_savings:,.0f}/month[/bold green] "
                  f"({pct:.0f}% of ${result.baseline_monthly_cost:,.0f})")
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for col, kw in (("Verdict", {}), ("Task type", {}), ("Today", {}), ("Route", {}), ("Saves/mo", {"justify": "right"})):
        table.add_column(col, **kw)
    colors = {"SAFE": "green", "RISKY": "yellow", "KEEP": "dim"}
    for c in sorted(result.clusters, key=lambda c: -c.monthly_savings):
        route = c.recommended_model if c.recommended_model != c.baseline_model else "stay"
        table.add_row(f"[{colors[c.recommended_verdict]}]{c.recommended_verdict}[/]", c.name, c.baseline_model,
                      route, f"${c.monthly_savings:,.0f}")
    console.print(table)
    if result.tasks:
        t = result.tasks
        console.print(f"[bold]Agent cost per completed task:[/bold] ${t.baseline_cost_per_task:.4f} -> "
                      f"${t.projected_cost_per_task:.4f} incl. retries (naive: ${t.naive_cost_per_task:.4f})")
    console.print(f"Report: {out / 'report.html'}")


@app.command()
def run(
    logs: Path = typer.Argument(..., exists=True, help="JSONL log file"),
    candidates: str = typer.Option(..., "--candidates", "-c", help="Comma-separated models to test"),
    out: Path = typer.Option(Path("downshift-out"), "--out", "-o"),
    sample: int = typer.Option(50, help="Requests sampled per task type"),
    threshold: float = typer.Option(0.9, help="Min 95%-lower-bound 'no worse' rate for SAFE"),
    k: Optional[int] = typer.Option(None, help="Number of task clusters (default: auto)"),
    group_by: str = typer.Option("auto", help="auto (cluster prompts) | task (meta.task) | step (agent steps)"),
    judge_model: Optional[str] = typer.Option(None, "--judge", help="Model for pairwise judging of free text"),
    prices: Optional[Path] = typer.Option(None, help="JSON file of prices per 1M tokens"),
    days: float = typer.Option(30.0, help="Days the logs cover, if they have no timestamps"),
    monthly_requests: Optional[float] = typer.Option(None, help="Override monthly request volume"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the cost confirmation"),
    max_cost: Optional[float] = typer.Option(None, help="Stop before replaying if the estimate exceeds this, in USD"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Call every model fresh instead of reusing answers"),
):
    """Prove which task types (and agent steps) can move to cheaper models."""
    records = load_logs(logs)
    _say(f"Loaded {len(records)} requests from {logs}")
    result = _analyse(records, logs, [c.strip() for c in candidates.split(",") if c.strip()], out, sample=sample,
                      threshold=threshold, k=k, group_by=group_by, judge_model=judge_model, prices=prices,
                      days=days, monthly_requests=monthly_requests, yes=yes, max_cost=max_cost,
                      use_cache=not no_cache)
    _print_summary(result, out)
    typer.echo(f"LiteLLM config: {out / 'litellm_config.yaml'}\nCI gate: downshift gate {out}")


@app.command()
def watch(
    logs: Path = typer.Argument(..., exists=True),
    feed: str = typer.Option(..., help="Retirement feed: JSON file path or URL"),
):
    """List which models in your logs are being retired, and how soon."""
    from .migrate import load_feed, watch as do_watch

    rows = do_watch(load_logs(logs), load_feed(feed))
    for r in rows:
        if r["status"] == "no notice":
            typer.echo(f"  ok       {r['model']:32} {r['share']:>6.1%} of traffic")
        else:
            typer.echo(f"  {r['status']:8} {r['model']:32} {r['share']:>6.1%} of traffic  shuts down {r['shutdown']}"
                       f" ({r['days_left']} days)  replacement: {r.get('replacement') or 'see provider'}")
    urgent = [r for r in rows if r["status"] in ("URGENT", "RETIRED", "PLAN")]
    for r in urgent:
        if r.get("replacement"):
            typer.echo(f"\nNext: downshift migrate {logs} --from {r['model']} --to {r['replacement']} "
                       f"--deadline {r['shutdown']}")


@app.command()
def migrate(
    logs: Path = typer.Argument(..., exists=True),
    from_model: str = typer.Option(..., "--from"),
    to_model: str = typer.Option(..., "--to"),
    deadline: Optional[str] = typer.Option(None, help="Shutdown date, YYYY-MM-DD"),
    out: Path = typer.Option(Path("downshift-migration"), "--out", "-o"),
    sample: int = typer.Option(60),
    threshold: float = typer.Option(0.9),
    group_by: str = typer.Option("auto"),
    judge_model: Optional[str] = typer.Option(None, "--judge"),
    prices: Optional[Path] = typer.Option(None),
    yes: bool = typer.Option(False, "--yes", "-y"),
    max_cost: Optional[float] = typer.Option(None, help="Stop before replaying if the estimate exceeds this, in USD"),
    no_cache: bool = typer.Option(False, "--no-cache"),
):
    """Prove a forced model replacement before the deadline. Exits 1 if not ready."""
    from .migrate import migration_summary

    records = [r for r in load_logs(logs) if r.model == from_model]
    if not records:
        raise typer.BadParameter(f"no requests in the logs use {from_model}")
    _say(f"{len(records)} requests use {from_model}")
    result = _analyse(records, logs, [to_model], out, sample=sample, threshold=threshold, group_by=group_by,
                      judge_model=judge_model, prices=prices, yes=yes, require_cheaper=False, mode="migrate",
                      max_cost=max_cost, use_cache=not no_cache)
    result.migration = {"from": from_model, "to": to_model, "deadline": deadline}
    (out / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    write_report(result, out / "report.html")
    from .audit import write_change_record

    write_change_record(out, result, logs_path=result.logs_path, candidates=[to_model],
                        judge=get_judge(judge_model).name)
    text, ready = migration_summary(result, from_model, to_model, deadline)
    (out / "migration.md").write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"Report: {out / 'report.html'}")
    raise typer.Exit(0 if ready else 1)


@app.command()
def distill(
    out: Path = typer.Argument(Path("downshift-out"), exists=True),
    logs: Optional[Path] = typer.Option(None, help="Log file (default: the one used by `run`)"),
    min_examples: int = typer.Option(50),
):
    """Export fine-tuning datasets for task types no cheap model passed (eval set held out)."""
    from .distill import export

    for s in export(out, logs, min_examples=min_examples):
        typer.echo(f"  {s['task']:28} {s['available']:>6} examples  {s['status']}")
    typer.echo(f"\nNext steps: {out / 'distill' / 'README.md'}")


@app.command()
def gate(
    out: Path = typer.Argument(Path("downshift-out"), exists=True, help="Output folder of a previous run"),
    judge_model: Optional[str] = typer.Option(None, "--judge"),
    prices: Optional[Path] = typer.Option(None),
    threshold: Optional[float] = typer.Option(None),
    require_approval: bool = typer.Option(False, help="Also fail unless the change record is approved and verifies"),
):
    """Re-check every switched route; exit 1 if quality regressed (use in CI)."""
    ok, summary = run_gate(out, get_judge(judge_model), pricing.load_overrides(prices), threshold)
    if require_approval:
        from .audit import is_approved

        approved = is_approved(out)
        ok = ok and approved
        summary += ("\nChange record: approved and verified.\n" if approved else
                    "\nChange record: NOT approved or files changed. Run `downshift approve` after review.\n")
    typer.echo(summary)
    raise typer.Exit(0 if ok else 1)


@app.command()
def ledger(path: Path = typer.Argument(..., exists=True), fee: float = typer.Option(0.15)):
    """Summarise verified savings, shadow checks and automatic reverts from a GuardedRouter ledger."""
    from .guard import summarize_ledger

    typer.echo(summarize_ledger(path, fee))


@app.command()
def share(out: Path = typer.Argument(Path("downshift-out"), exists=True),
          domain: Optional[str] = typer.Option(None, help="Optional industry label, e.g. fintech")):
    """Write an anonymised, opt-in Downshift Index contribution (no prompts, no outputs, no names)."""
    from .index import build

    payload = build(out, domain)
    typer.echo(f"Wrote {len(payload['entries'])} aggregate entries to {out / 'index_contribution.json'}. "
               "Review it before sharing.")


@app.command()
def labelset(
    out: Path = typer.Argument(Path("downshift-out"), exists=True, help="Output folder of a previous run"),
    n: int = typer.Option(60, help="How many pairs to label (50-100 is a good calibration set)"),
    dest: Path = typer.Option(Path("labels_todo.jsonl"), help="Where to write the pairs"),
):
    """Export free-text answer pairs for you to label by hand, then run `calibrate` on them."""
    import random

    rows = [json.loads(l) for l in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows = [r for r in rows if r["kind"] == "text" and r["candidate"].strip() != r["baseline"].strip()]
    if not rows:
        raise typer.BadParameter("no free-text pairs with different answers in this run")
    rng = random.Random(0)
    rng.shuffle(rows)
    with open(dest, "w", encoding="utf-8") as fh:
        for r in rows[:n]:
            a, b = (r["baseline"], r["candidate"]) if rng.random() < 0.5 else (r["candidate"], r["baseline"])
            fh.write(json.dumps({"prompt": r["prompt"], "a": a, "b": b, "human": ""}, ensure_ascii=False) + "\n")
    typer.echo(f"Wrote {min(n, len(rows))} pairs to {dest}.\n"
               "For each line, set \"human\" to \"A\", \"B\" or \"TIE\" (which answer is better), then run:\n"
               f"  downshift calibrate {dest} --judge <your judge model>")


@app.command()
def calibrate(labels: Path = typer.Argument(..., exists=True),
              judge_model: Optional[str] = typer.Option(None, "--judge"),
              record: Optional[Path] = typer.Option(None, help="Run folder whose change record should store this result")):
    """Measure how often the judge agrees with human labels."""
    res = calibrate_judge(labels, get_judge(judge_model))
    if res["n"] == 0:
        typer.echo('No labelled rows yet: set "human" to A, B or TIE on each line first.')
        return
    if record:
        from .audit import _canonical, load, render_md

        rec = load(record)
        rec["method"]["judge_calibration"] = {"labels": res["n"], "agreement": round(res["agreement"], 4),
                                              "judge": get_judge(judge_model).name}
        rec["approvals"] = []
        rec["content_sha256"] = _canonical(rec)
        (record / "change_record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        (record / "change_record.md").write_text(render_md(rec), encoding="utf-8")
        typer.echo(f"Saved to {record / 'change_record.json'} (any earlier approvals were cleared).")
    typer.echo(f"Judge agreement with humans: {res['agreement']:.1%} on {res['n']} labels")
    typer.echo(json.dumps(res["confusion"], indent=2))
    if res["agreement"] < 0.8:
        typer.echo("Warning: below 80% agreement. Don't trust free-text verdicts from this judge yet.")


@app.command()
def route(out: Path = typer.Argument(..., exists=True), text: str = typer.Argument(...)):
    """Show which model a request would be routed to."""
    typer.echo(Router.load(out).model_for(text))


@app.command(name="import")
def import_traces(
    src: Path = typer.Argument(..., exists=True, help="Trace export (JSON or JSONL)"),
    fmt: str = typer.Option(..., "--from", help="otel (OpenTelemetry GenAI / OpenInference) | langfuse"),
    dest: Path = typer.Option(Path("imported_logs.jsonl"), "--out", "-o"),
):
    """Convert traces you already collect (OpenTelemetry GenAI, OpenInference, Langfuse) into Downshift logs."""
    from .importers import convert

    n = convert(src, fmt, dest)
    if n == 0:
        typer.echo("No LLM calls with both a prompt and an answer were found. Make sure your tracer records "
                   "message content (often off by default).")
        raise typer.Exit(1)
    typer.echo(f"Imported {n} LLM calls -> {dest}\nNext: downshift run {dest} -c <cheaper models>")


@app.command()
def serve(
    log: Path = typer.Option(Path("traffic.jsonl"), help="Where every proxied call is logged"),
    routes: Optional[Path] = typer.Option(None, help="Run folder to route with (omit for record-only mode)"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8787),
    key: Optional[str] = typer.Option(None, envvar="DOWNSHIFT_PROXY_KEY", help="Require this bearer key from clients"),
    max_cost_per_hour: Optional[float] = typer.Option(None, help="Block calls once this USD/hour is spent"),
    shadow_rate: float = typer.Option(0.05),
    judge_model: Optional[str] = typer.Option(None, "--judge"),
    prices: Optional[Path] = typer.Option(None),
):
    """Run an OpenAI-compatible proxy: record traffic now, route it safely later. No code changes in your app."""
    from .serve import serve as start

    if host not in ("127.0.0.1", "localhost") and not key:
        raise typer.BadParameter("binding to a public address needs --key (or DOWNSHIFT_PROXY_KEY)")
    if routes:
        routes_data = json.loads((routes / "routes.json").read_text(encoding="utf-8"))["routes"].values()
        models = [r["model"] for r in routes_data] + [r["baseline_model"] for r in routes_data]
        missing = pricing.check_known(models, pricing.load_overrides(prices))
        if missing:
            typer.echo("Route mode needs a price for every routed model, to record savings. Missing: "
                       + ", ".join(missing) + "\nStart it again with --prices prices.json")
            raise typer.Exit(2)
    httpd, guard = start(log, routes, host, port, key, max_cost_per_hour, shadow_rate, judge_model,
                         prices=pricing.load_overrides(prices))
    mode = f"ROUTE using {routes}" if routes else "RECORD only"
    typer.echo(f"Downshift proxy on http://{host}:{port}/v1  ({mode}); logging to {log}. Ctrl+C to stop.")
    typer.echo(f'  Point your app at it: OpenAI(base_url="http://{host}:{port}/v1", api_key="{"<your --key>" if key else "any"}")')
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if guard:
            guard.close()


@app.command()
def approve(out: Path = typer.Argument(Path("downshift-out"), exists=True),
            by: Optional[str] = typer.Option(None, help="Approver name (default: your login)"),
            note: Optional[str] = typer.Option(None)):
    """Sign off a run's change record after review (bound to its content hash)."""
    from .audit import approve as do_approve

    rec = do_approve(out, by, note)
    typer.echo(f"Approved record {rec['id'][:12]} as {rec['approvals'][-1]['by']}. See {out / 'change_record.md'}")


@app.command()
def verify(out: Path = typer.Argument(Path("downshift-out"), exists=True)):
    """Check a run's change record: files unchanged, approvals valid. Exit 1 on any problem."""
    from .audit import verify as do_verify

    ok, problems = do_verify(out)
    if ok:
        typer.echo("Change record verified: inputs, outputs and approvals match.")
        return
    for p in problems:
        typer.echo(f"  PROBLEM: {p}")
    raise typer.Exit(1)


@app.command()
def scout(logs: Path = typer.Argument(..., exists=True),
          top: int = typer.Option(5),
          providers: Optional[str] = typer.Option(None, help="Only these providers, comma-separated (e.g. openai,gemini)"),
          table: Optional[Path] = typer.Option(None, help="Your own price table JSON instead of LiteLLM's")):
    """Suggest cheaper models worth proving, priced on your real token mix."""
    from .scout import default_table, scout as do_scout

    tbl = json.loads(table.read_text(encoding="utf-8")) if table else default_table()
    rows = do_scout(load_logs(logs), tbl, top, set(providers.split(",")) if providers else None)
    for r in rows:
        if "note" in r:
            typer.echo(f"{r['model']} ({r['requests']} requests): {r['note']}")
            continue
        typer.echo(f"{r['model']} ({r['requests']} requests, ${r['cost_per_request']:.5f}/request). Candidates:")
        for c in r["candidates"]:
            typer.echo(f"   {c['cost_ratio']:>6.0%} of the cost  {c['model']}")
        if r["candidates"]:
            typer.echo(f"   Prove them: downshift run {logs} -c {','.join(c['model'] for c in r['candidates'][:3])}")


@app.command()
def mcp():
    """Run Downshift as an MCP server (stdio) so AI agents can check verdicts and routes before switching models."""
    from .mcp_server import main as run_mcp

    run_mcp()


@app.command()
def doctor():
    """Check your setup: Python, optional extras, API keys (never printed) and a local Ollama server."""
    import importlib.util
    import os
    import platform
    import urllib.request

    from . import __version__

    ok = True

    def line(status: str, label: str, detail: str = "") -> None:
        typer.echo(f"  [{status:^4}] {label}{(' - ' + detail) if detail else ''}")

    typer.echo(f"Downshift {__version__} on Python {platform.python_version()} ({platform.system()})")
    if sys.version_info < (3, 10):
        ok = False
        line("FAIL", "Python 3.10+ required")
    else:
        line(" OK ", "Python version")
    for mod, extra, why in (("litellm", "llm", "call real models"), ("datasets", "data", "make_real_logs.py"),
                            ("mcp", "mcp", "run `downshift mcp`")):
        if importlib.util.find_spec(mod):
            line(" OK ", f"{mod} installed")
        else:
            line("WARN", f"{mod} missing", f'pip install -e ".[{extra}]" to {why}')
    keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "MISTRAL_API_KEY",
            "TOGETHERAI_API_KEY", "OPENROUTER_API_KEY"]
    found = [k for k in keys if os.environ.get(k)]
    line(" OK " if found else "WARN", "API keys", ", ".join(found) if found else "none (fine if you only use Ollama)")
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as resp:
            models = [m["name"] for m in json.loads(resp.read().decode()).get("models", [])]
        line(" OK ", "Ollama running", ", ".join(f"ollama/{m}" for m in models[:8]) or "no models pulled yet")
    except Exception:
        line("INFO", "Ollama not running", "only needed for free local models")
    for f in ("prices.json", "retirements.json"):
        line(" OK " if Path(f).exists() else "INFO", f, "found" if Path(f).exists() else "run `downshift init` to create")
    typer.echo("\nAll required checks passed." if ok else "\nFix the FAIL items above first.")
    raise typer.Exit(0 if ok else 1)


@app.command()
def init(force: bool = typer.Option(False, help="Overwrite files that already exist")):
    """Create starter files in this folder: prices.json, retirements.json and .gitignore entries."""
    files = {
        "prices.json": json.dumps({
            "_note": "USD per 1M tokens. Replace the placeholders with your providers' current prices.",
            "your-current-model": {"input": 2.0, "output": 8.0},
            "your-cheaper-model": {"input": 0.15, "output": 0.6},
            "ollama/qwen3:4b": {"input": 0.0, "output": 0.0},
        }, indent=2) + "\n",
        "retirements.json": json.dumps([{
            "model": "o3", "provider": "openai", "shutdown": "2026-12-11", "replacement": None,
            "source": "https://developers.openai.com/api/docs/deprecations",
            "note": "Example entry. Add the models you use and check each provider's deprecations page.",
        }], indent=2) + "\n",
    }
    for name, content in files.items():
        p = Path(name)
        if p.exists() and not force:
            typer.echo(f"  skip   {name} (exists)")
            continue
        p.write_text(content, encoding="utf-8")
        typer.echo(f"  wrote  {name}")
    gi = Path(".gitignore")
    # raw logs and caches stay out of git; run folders (with change records) can be committed for the CI gate
    wanted = [".downshift-cache/", "downshift-demo/", "real_logs.jsonl", "traffic.jsonl", "ledger.jsonl",
              "labels_todo.jsonl", "imported_logs.jsonl"]
    have = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
    add = [w for w in wanted if w not in have]
    if add:
        with open(gi, "a", encoding="utf-8") as fh:
            fh.write(("\n" if have and have[-1] else "") + "# Downshift\n" + "\n".join(add) + "\n")
        typer.echo(f"  update .gitignore (+{len(add)}: logs and outputs stay out of git)")
    typer.echo("\nNext: edit prices.json, then `downshift doctor`, then `downshift run <logs> -c <models>`.")


@app.command()
def demo(out: Path = typer.Option(Path("downshift-demo"), "--out", "-o")):
    """The whole loop offline (no API keys): prove, make, route, watch, revert, migrate."""
    from .demo import demo_feed, generate, simulate_live
    from .distill import export
    from .guard import summarize_ledger
    from .migrate import migration_summary, watch as do_watch

    out.mkdir(parents=True, exist_ok=True)
    logs = out / "demo_logs.jsonl"
    generate(str(logs))
    records = load_logs(logs)
    common = dict(sample=60, threshold=0.9, monthly_requests=1_500_000, yes=True, quiet=True)

    typer.echo("\n[1/5] PROVE  off-the-shelf cheaper models on 7 task types (4 request types + 3 agent steps)")
    first = _analyse(records, logs, ["mock/mid", "mock/small"], out / "stage1-prove", **common)
    _print_summary(first, out / "stage1-prove")

    typer.echo("\n[2/5] MAKE   distillation datasets for the task types that stayed on the frontier model")
    for s in export(out / "stage1-prove", min_examples=50):
        typer.echo(f"  {s['task']:28} {s['available']:>4} examples  {s['status']}")
    typer.echo("  (simulating a small model fine-tuned on that export: mock/small-ft)")

    typer.echo("\n[3/5] PROVE again, now including the fine-tuned model")
    final = _analyse(records, logs, ["mock/mid", "mock/small", "mock/small-ft"], out, **common)
    _print_summary(final, out)

    typer.echo("\n[4/5] ROUTE + WATCH live traffic; halfway through, the provider silently degrades mock/small")
    ledger_path = out / "ledger.jsonl"
    ledger_path.unlink(missing_ok=True)
    simulate_live(out, records, ledger_path)
    typer.echo("  (4,000 simulated calls; dollar figures are for this sample, not a month)")
    typer.echo(summarize_ledger(ledger_path))

    typer.echo("[5/5] MIGRATE  pretend notice: mock/frontier retires in 14 days -> prove mock/mid")
    for r in do_watch(records, demo_feed(date.today())):
        typer.echo(f"  {r['status']}: {r['model']} ({r['share']:.0%} of traffic) shuts down {r.get('shutdown')}")
    mig = _analyse(records, logs, ["mock/mid"], out / "stage5-migrate", require_cheaper=False, mode="migrate",
                   **common)
    text, _ = migration_summary(mig, "mock/frontier", "mock/mid", demo_feed(date.today())[0]["shutdown"])
    (out / "stage5-migrate" / "migration.md").write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"Open {out / 'report.html'} for the final report.")


def main() -> None:  # pragma: no cover
    # Windows consoles default to a legacy code page; make output UTF-8 so symbols never crash the CLI.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.exit(app())
