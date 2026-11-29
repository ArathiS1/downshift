import json

from typer.testing import CliRunner

from downshift import Router
from downshift.cli import app
from downshift.ingest import Record, infer_kind, load_logs
from downshift.judge import MockJudge, score_json, score_label, score_text
from downshift.stats import wilson_interval


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(50, 50)
    assert 0.92 < lo < 0.94 and hi == 1.0
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi < 0.35


def test_infer_kind():
    assert infer_kind('{"a": 1}') == "json"
    assert infer_kind("billing") == "label"
    assert infer_kind("Hello there. Thanks for writing in, we will help.") == "text"


def test_score_json_detects_wrong_field():
    base = json.dumps({"vendor": "Acme", "total": 10.5})
    assert score_json(base, json.dumps({"total": 10.5, "vendor": " acme "})).result == "tie"
    out = score_json(base, json.dumps({"vendor": "Acme", "total": 105}))
    assert out.result == "loss" and "total" in out.detail
    assert score_json(base, "not json").result == "loss"


def test_score_label():
    assert score_label("billing", "Billing.").result == "tie"
    assert score_label("billing", "bug").result == "loss"


def test_pairwise_judge_swaps_order():
    long = "Thanks for writing in. I have refunded the duplicate charge and you will see it in 3-5 days."
    assert score_text("p", long, long, MockJudge()).result == "tie"
    assert score_text("p", long, "ok", MockJudge()).result == "loss"
    assert score_text("p", long, "", MockJudge()).result == "loss"


def test_load_openai_format(tmp_path):
    p = tmp_path / "logs.jsonl"
    p.write_text(json.dumps({
        "request": {"model": "gpt-x", "messages": [{"role": "user", "content": "hi"}]},
        "response": {"choices": [{"message": {"content": "hello"}}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
    }) + "\n", encoding="utf-8")
    [r] = load_logs(p)
    assert isinstance(r, Record) and r.model == "gpt-x" and r.prompt_tokens == 3


def test_demo_end_to_end(tmp_path):
    out = tmp_path / "demo"
    res = CliRunner().invoke(app, ["demo", "--out", str(out)])
    assert res.exit_code == 0, res.output
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["monthly_savings"] > 0
    verdicts = {c["recommended_verdict"] for c in results["clusters"]}
    assert "SAFE" in verdicts and "KEEP" in verdicts
    assert (out / "report.html").exists() and (out / "litellm_config.yaml").exists()

    gate = CliRunner().invoke(app, ["gate", str(out)])
    assert gate.exit_code == 0, gate.output
    assert "passed" in gate.output

    router = Router.load(out)
    model = router.model_for("Classify this support ticket into one of: billing, bug. Ticket: charged twice")
    assert model.startswith("mock/")


def test_gate_fails_on_regression(tmp_path):
    out = tmp_path / "demo"
    CliRunner().invoke(app, ["demo", "--out", str(out)])
    routes = json.loads((out / "routes.json").read_text(encoding="utf-8"))
    for r in routes["routes"].values():  # force a known-bad model onto the free-text route
        if r["verdict"] == "KEEP":
            r["model"] = "mock/small"
    (out / "routes.json").write_text(json.dumps(routes), encoding="utf-8")
    gate = CliRunner().invoke(app, ["gate", str(out)])
    assert gate.exit_code == 1 and "FAIL" in gate.output


# ---------------- v2 features ----------------
import pytest

from downshift.demo import demo_feed, generate, simulate_live
from downshift.guard import summarize_ledger
from downshift.migrate import watch


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2") / "demo"
    res = CliRunner().invoke(app, ["demo", "--out", str(out)])
    assert res.exit_code == 0, res.output
    return out


def test_agent_cost_per_completed_task(demo_dir):
    t = json.loads((demo_dir / "results.json").read_text(encoding="utf-8"))["tasks"]
    assert t["traces"] == 150 and t["avg_steps"] == 3
    assert t["projected_cost_per_task"] < t["baseline_cost_per_task"]
    assert t["projected_cost_per_task"] >= t["naive_cost_per_task"]  # retries can only add cost


def test_distill_holds_out_eval_set(demo_dir):
    stage1 = demo_dir / "stage1-prove"
    held = {json.loads(l)["id"] for l in (stage1 / "evalset.jsonl").read_text(encoding="utf-8").splitlines()}
    folders = [p for p in (stage1 / "distill").iterdir() if p.is_dir()]
    assert folders
    for f in folders:
        for line in (f / "train.jsonl").read_text(encoding="utf-8").splitlines():
            msgs = json.loads(line)["messages"]
            assert msgs[-1]["role"] == "assistant"
    # no eval prompt leaks into training data
    eval_prompts = {json.loads(l)["messages"][0]["content"] for l in (stage1 / "evalset.jsonl").read_text(encoding="utf-8").splitlines()}
    train_prompts = {json.loads(l)["messages"][0]["content"] for f in folders for l in (f / "train.jsonl").read_text(encoding="utf-8").splitlines()}
    assert held and not (eval_prompts & train_prompts)


def test_fine_tuned_model_turns_keep_into_safe(demo_dir):
    first = json.loads((demo_dir / "stage1-prove" / "results.json").read_text(encoding="utf-8"))
    final = json.loads((demo_dir / "results.json").read_text(encoding="utf-8"))
    assert final["monthly_savings"] > first["monthly_savings"]
    assert any(c["recommended_model"] == "mock/small-ft" for c in final["clusters"])


def test_guarded_router_reverts_only_the_drifted_route(demo_dir, tmp_path):
    from downshift.ingest import load_logs

    ledger = tmp_path / "ledger.jsonl"
    records = load_logs(demo_dir / "demo_logs.jsonl")
    status = simulate_live(demo_dir, records, ledger)
    tripped = [name for name, s in status.items() if s["tripped"]]
    assert len(tripped) == 1
    summary = summarize_ledger(ledger)
    assert "Automatic reverts: 1" in summary and "net verified savings" in summary


def test_watch_flags_retiring_model(demo_dir):
    from datetime import date

    from downshift.ingest import load_logs

    rows = watch(load_logs(demo_dir / "demo_logs.jsonl"), demo_feed(date.today()))
    assert rows[0]["status"] == "URGENT" and rows[0]["days_left"] == 14


def test_migrate_exit_code_reflects_readiness(demo_dir, tmp_path):
    res = CliRunner().invoke(app, ["migrate", str(demo_dir / "demo_logs.jsonl"), "--from", "mock/frontier",
                                   "--to", "mock/small", "--out", str(tmp_path / "mig"), "--yes"])
    assert res.exit_code == 1 and "NOT READY" in res.output
    assert (tmp_path / "mig" / "migration.md").exists()


def test_share_contains_no_prompts_or_names(demo_dir):
    res = CliRunner().invoke(app, ["share", str(demo_dir)])
    assert res.exit_code == 0
    text = (demo_dir / "index_contribution.json").read_text(encoding="utf-8")
    assert "invoice" not in text.lower() and "ORD-" not in text and "messages" not in text


def test_recorder_writes_downshift_format(tmp_path):
    from types import SimpleNamespace

    from downshift.capture import Recorder

    def fake_completion(model, messages, **kw):
        msg = SimpleNamespace(content="billing")
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=1)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    path = tmp_path / "logs.jsonl"
    rec = Recorder(path, completion_fn=fake_completion)
    assert rec.completion("gpt-x", [{"role": "user", "content": "charged twice"}], task="triage") == "billing"
    [r] = load_logs(path)
    assert r.model == "gpt-x" and r.kind == "label" and r.meta["task"] == "triage" and r.prompt_tokens == 12


def test_json_lists_compare_ignoring_order():
    a = json.dumps({"people": ["Ann", "Bob"], "locations": ["Delhi"]})
    b = json.dumps({"people": ["bob", "Ann"], "locations": ["Delhi"]})
    assert score_json(a, b).result == "tie"


def test_labelset_exports_pairs(tmp_path):
    out = tmp_path / "demo"
    CliRunner().invoke(app, ["demo", "--out", str(out)])
    dest = tmp_path / "labels.jsonl"
    res = CliRunner().invoke(app, ["labelset", str(out / "stage1-prove"), "--n", "20", "--dest", str(dest)])
    assert res.exit_code == 0, res.output
    rows = [json.loads(l) for l in dest.read_text(encoding="utf-8").splitlines()]
    assert 0 < len(rows) <= 20 and all(r["human"] == "" for r in rows)
    res = CliRunner().invoke(app, ["calibrate", str(dest)])  # nothing labelled yet -> 0 rows, no crash
    assert res.exit_code == 0


def test_replay_cache_reuses_answers(tmp_path, monkeypatch):
    from downshift import providers
    from downshift.cache import ReplayCache
    from downshift.providers import Completion

    calls = {"n": 0}

    def fake_litellm(model, record, timeout=60.0):
        calls["n"] += 1
        return Completion("billing", 10, 1, 120.0)

    monkeypatch.setattr(providers, "litellm_complete", fake_litellm)
    cache = ReplayCache(tmp_path / "cache")
    providers.set_cache(cache)
    try:
        rec = Record(id="1", model="gpt-x", messages=[{"role": "user", "content": "hi"}], response="billing")
        assert providers.complete("cheap-model", rec).text == "billing"
        assert providers.complete("cheap-model", rec).text == "billing"
        assert calls["n"] == 1 and cache.hits == 1
    finally:
        providers.set_cache(None)


def test_max_cost_stops_before_spending(tmp_path):
    out = tmp_path / "d"
    CliRunner().invoke(app, ["demo", "--out", str(out)])
    res = CliRunner().invoke(app, ["run", str(out / "demo_logs.jsonl"), "-c", "mock/mid", "--max-cost", "0.0001",
                                   "--out", str(tmp_path / "x")])
    assert res.exit_code == 2


def test_init_and_doctor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["init"])
    assert res.exit_code == 0 and (tmp_path / "prices.json").exists() and (tmp_path / "retirements.json").exists()
    from downshift.pricing import load_overrides
    assert "_note" not in load_overrides(tmp_path / "prices.json")
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 0 and "Python version" in res.output


# ---------------- v4 (2027 edition) ----------------
import threading
import urllib.request


def test_import_otel_otlp_json(tmp_path):
    from downshift.importers import convert

    span = {"traceId": "t1", "spanId": "s1", "name": "chat gpt-x", "startTimeUnixNano": "1764000000000000000",
            "attributes": [
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-x"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "42"}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "3"}},
                {"key": "gen_ai.input.messages", "value": {"stringValue": json.dumps(
                    [{"role": "user", "parts": [{"type": "text", "content": "Classify: charged twice"}]}])}},
                {"key": "gen_ai.output.messages", "value": {"stringValue": json.dumps(
                    [{"role": "assistant", "parts": [{"type": "text", "content": "billing"}]}])}}]}
    src = tmp_path / "otlp.json"
    src.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}), encoding="utf-8")
    assert convert(src, "otel", tmp_path / "out.jsonl") == 1
    [r] = load_logs(tmp_path / "out.jsonl")
    assert r.model == "gpt-x" and r.response == "billing" and r.prompt_tokens == 42 and r.trace_id == "t1"


def test_import_openinference_and_langfuse(tmp_path):
    from downshift.importers import convert

    flat = {"name": "llm", "attributes": {"llm.model_name": "m1", "llm.input_messages.0.message.role": "user",
                                          "llm.input_messages.0.message.content": "hello",
                                          "llm.output_messages.0.message.content": "hi there"}}
    (tmp_path / "oi.jsonl").write_text(json.dumps(flat) + "\n", encoding="utf-8")
    assert convert(tmp_path / "oi.jsonl", "otel", tmp_path / "a.jsonl") == 1
    lf = {"data": [{"id": "g1", "type": "GENERATION", "model": "m2", "traceId": "tr",
                    "input": [{"role": "user", "content": "sum 2+2"}], "output": {"role": "assistant", "content": "4"},
                    "usage": {"input": 5, "output": 1}},
                   {"id": "s1", "type": "SPAN", "model": None}]}
    (tmp_path / "lf.json").write_text(json.dumps(lf), encoding="utf-8")
    assert convert(tmp_path / "lf.json", "langfuse", tmp_path / "b.jsonl") == 1
    [r] = load_logs(tmp_path / "b.jsonl")
    assert r.response == "4" and r.prompt_tokens == 5


def test_change_record_approve_verify_and_gate(demo_dir, tmp_path):
    import shutil

    from downshift.audit import approve, is_approved, verify

    out = tmp_path / "run"
    shutil.copytree(demo_dir, out)
    assert (out / "change_record.json").exists() and (out / "change_record.md").exists()
    assert verify(out)[0] and not is_approved(out)
    res = CliRunner().invoke(app, ["gate", str(out), "--require-approval"])
    assert res.exit_code == 1 and "NOT approved" in res.output
    approve(out, by="Arathi", note="reviewed report")
    assert is_approved(out)
    assert CliRunner().invoke(app, ["gate", str(out), "--require-approval"]).exit_code == 0
    (out / "routes.json").write_text((out / "routes.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    ok, problems = verify(out)
    assert not ok and any("routes.json" in p for p in problems)


def _demo_guard(demo_dir, records, **kw):
    from downshift.guard import GuardedRouter
    from downshift.providers import mock_complete

    by_prompt = {r.messages[0]["content"]: r for r in records}
    return GuardedRouter(demo_dir, lambda m, msgs: mock_complete(m, by_prompt[msgs[0]["content"]]).text,
                         background=False, shadow_rate=0.0, **kw)


def test_cost_cap_blocks_and_spike_alerts(demo_dir, tmp_path):
    from downshift.guard import CostLimitExceeded

    records = load_logs(demo_dir / "demo_logs.jsonl")
    t = {"now": 1000.0}
    g = _demo_guard(demo_dir, records, max_cost_per_hour=0.01, clock=lambda: t["now"],
                    ledger_path=tmp_path / "l.jsonl")
    blocked = False
    for r in records:
        try:
            g.complete(r.messages)
        except CostLimitExceeded:
            blocked = True
            break
    assert blocked
    t["now"] += 4000  # an hour later the budget is available again
    g.complete(records[0].messages)
    assert "blocked by the hourly cap: 1" in summarize_ledger(tmp_path / "l.jsonl")


def test_proxy_record_and_route_modes(demo_dir, tmp_path):
    from http.server import ThreadingHTTPServer

    from downshift.serve import make_handler

    records = load_logs(demo_dir / "demo_logs.jsonl")

    def fake_call(model, messages, **params):
        return "billing", 10, 1

    def post(port, body, key=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    # record mode, with a client key
    log1 = tmp_path / "rec.jsonl"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(log_path=log1, api_key="s3cret", call=fake_call))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        msg = {"model": "gpt-x", "messages": [{"role": "user", "content": "charged twice"}]}
        assert post(port, msg)[0] == 401
        code, body = post(port, msg, key="s3cret")
        assert code == 200 and body["choices"][0]["message"]["content"] == "billing"
        assert post(port, {**msg, "stream": True}, key="s3cret")[0] == 400
    finally:
        httpd.shutdown()
    assert load_logs(log1)[0].model == "gpt-x"

    # route mode: requests for the proven baseline model are rerouted to the cheaper SAFE model
    log2 = tmp_path / "route.jsonl"
    guard = _demo_guard(demo_dir, records)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(log_path=log2, guard=guard, call=fake_call))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        inv = next(r for r in records if r.meta.get("task") == "invoice_extraction")
        code, body = post(port, {"model": "mock/frontier", "messages": inv.messages})
        assert code == 200 and body["model"] != "mock/frontier"
        code, body = post(port, {"model": "other-model", "messages": inv.messages})  # not proven: pass through
        assert code == 200 and body["model"] == "other-model"
    finally:
        httpd.shutdown()


def test_scout_suggests_cheaper_models():
    from downshift.scout import scout

    recs = [Record(id=str(i), model="big", messages=[{"role": "user", "content": "x"}], response="y",
                   prompt_tokens=1000, completion_tokens=100) for i in range(5)]
    table = {"big": {"input": 5, "output": 15}, "mid": {"input": 1, "output": 4},
             "tiny": {"input": 0.1, "output": 0.4}, "pricier": {"input": 10, "output": 30}}
    [row] = scout(recs, table)
    names = [c["model"] for c in row["candidates"]]
    assert names == ["mid", "tiny"]


def test_mcp_tools(demo_dir):
    from downshift import mcp_server

    v = mcp_server.tool_verdicts(str(demo_dir))
    assert v["monthly_savings"] > 0 and any(t["verdict"] == "SAFE" for t in v["tasks"])
    r = mcp_server.tool_route("Extract vendor, invoice_number, date and total as JSON from this invoice.", str(demo_dir))
    assert r["model"]
    assert mcp_server.tool_change_record(str(demo_dir))["verified"] is True
    try:
        import mcp  # noqa: F401
    except ImportError:
        return
    assert mcp_server.build_server() is not None


def test_fenced_json_is_recognised_and_compared():
    from downshift.ingest import infer_kind

    fenced = '```json\n{"customer": "Priya", "urgent": false}\n```'
    assert infer_kind(fenced) == "json"
    assert score_json(fenced, '{"urgent": false, "customer": "priya"}').result == "tie"


def test_llm_judge_verdicts_are_cached(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from downshift import providers
    from downshift.cache import ReplayCache
    from downshift.judge import LLMJudge

    calls = {"n": 0}

    def completion(model, messages, **kw):
        calls["n"] += 1
        winner = "A" if calls["n"] == 1 else "B"  # a flaky judge
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'{{"winner": "{winner}"}}'))])

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    providers.set_cache(ReplayCache(tmp_path / "c"))
    try:
        j = LLMJudge("judge-model")
        assert j.compare("p", "x", "y") == "A"
        assert j.compare("p", "x", "y") == "A"  # same data -> same verdict, no second call
        assert calls["n"] == 1
    finally:
        providers.set_cache(None)


def test_unknown_prices_fail_clearly(demo_dir, tmp_path):
    import shutil

    out = tmp_path / "r"
    shutil.copytree(demo_dir, out)
    routes = json.loads((out / "routes.json").read_text(encoding="utf-8"))
    for r in routes["routes"].values():
        r["baseline_model"] = "unpriced/model"
    (out / "routes.json").write_text(json.dumps(routes), encoding="utf-8")
    res = CliRunner().invoke(app, ["serve", "--routes", str(out), "--port", "0"])
    assert res.exit_code == 2 and "unpriced/model" in res.output and "--prices" in res.output
    res = CliRunner().invoke(app, ["run", str(demo_dir / "demo_logs.jsonl"), "-c", "unpriced/x", "--yes",
                                   "--out", str(tmp_path / "o")])
    assert res.exit_code == 2
