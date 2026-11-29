"""Synthetic production logs for the offline demo (no API keys needed)."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

VENDORS = ["Acme Steel", "Northwind Foods", "Globex Logistics", "Initech Software", "Umbrella Supplies",
           "Stark Components", "Wayne Textiles", "Hooli Cloud", "Pied Piper Media", "Soylent Farms"]
ISSUES = {
    "billing": ["I was charged twice for my subscription this month", "My invoice shows the wrong plan price",
                "Why did my card get charged after I cancelled", "I need a refund for the annual plan"],
    "bug": ["The export button crashes the app on Android", "Dashboard charts are blank since the update",
            "Login page keeps redirecting in a loop", "CSV upload fails with a timeout error"],
    "feature_request": ["Please add dark mode to the mobile app", "Can you support SSO with Okta",
                        "We need an API endpoint for bulk invoices", "Add Hindi language support please"],
    "account": ["How do I change the email on my account", "I want to add three more seats to my team",
                "Please delete my account and data", "Transfer ownership of the workspace to my colleague"],
}
TABLES = ["orders", "customers", "invoices", "shipments", "products"]


def _invoice(rng, i):
    vendor = rng.choice(VENDORS)
    num = f"INV-{rng.randint(10000, 99999)}"
    total = round(rng.uniform(120, 9800), 2)
    date = f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}"
    text = (f"Extract vendor, invoice_number, date and total as JSON from this invoice.\n\n"
            f"{vendor}\nTax invoice {num}\nIssued on {date}\nItems: consulting services, hardware\n"
            f"Amount due (incl. GST): {total} INR")
    resp = json.dumps({"vendor": vendor, "invoice_number": num, "date": date, "total": total})
    return "invoice_extraction", text, resp, 420, 45


def _ticket(rng, i):
    label = rng.choice(list(ISSUES))
    msg = rng.choice(ISSUES[label])
    text = (f"Classify this support ticket into one of: billing, bug, feature_request, account, other. "
            f"Reply with the label only.\n\nTicket: {msg}")
    return "ticket_triage", text, label, 180, 3


NAMES = ["Priya", "Rahul", "Ananya", "Vikram", "Meera", "Arjun", "Kavya", "Rohan", "Sneha", "Aditya",
         "Emma", "Liam", "Sofia", "Noah", "Mia", "Lucas"]
PLANS = ["Starter", "Team", "Business", "Enterprise"]


def _reply(rng, i):
    label = rng.choice(list(ISSUES))
    msg = rng.choice(ISSUES[label])
    name, plan = rng.choice(NAMES), rng.choice(PLANS)
    acct = f"ACC-{rng.randint(10000, 99999)}"
    text = (f"You are a friendly support agent. Write a helpful reply to this customer message, "
            f"apologise if needed and give clear next steps.\n\nCustomer {name} ({plan} plan, account {acct}) "
            f"writes: {msg}")
    resp = (f"Hi {name}, thanks for reaching out and sorry for the trouble. Regarding \"{msg.lower()}\" on account {acct}: "
            f"I have checked your account and opened a case with our {label.replace('_', ' ')} team. "
            f"You will get an update by email within 24 hours. In the meantime, you can track progress "
            f"under Settings > Support. Let me know if there is anything else I can help with.")
    return "support_reply", text, resp, 350, 160


def _sql(rng, i):
    table = rng.choice(TABLES)
    days = rng.choice([7, 14, 30, 60, 90, 180])
    floor = rng.choice([0, 100, 500, 1000, 5000])
    text = (f"Write a PostgreSQL query against the {table} table (columns: id, customer_id, amount, "
            f"status, created_at) that returns the total amount per status for the last {days} days, "
            f"counting only rows with amount above {floor}.")
    resp = (f"SELECT status, SUM(amount) AS total_amount\nFROM {table}\n"
            f"WHERE created_at >= NOW() - INTERVAL '{days} days' AND amount > {floor}\n"
            f"GROUP BY status\nORDER BY total_amount DESC;")
    return "sql_generation", text, resp, 260, 70


def _agent_trace(rng, t):
    """One support-agent run = three steps that share a trace_id."""
    issue = rng.choice(ISSUES["billing"])
    oid = f"ORD-{rng.randint(100000, 999999)}"
    amt = rng.choice([499, 999, 1499, 2999, 4999])
    plan_p = (f"You are the planning step of a support agent. Tools: lookup_order(order_id), "
              f"issue_refund(order_id, amount), escalate(reason). Customer says: {issue}. Order {oid}. "
              f"List the tool calls to make, in order, with a short reason for each.")
    plan_r = (f"1. lookup_order({oid}) to confirm the charges on the order. "
              f"2. issue_refund({oid}, {amt}) only if a duplicate charge is confirmed. "
              f"3. Reply to the customer with the refund amount and the 5-7 business day timeline.")
    args_p = (f"Return JSON arguments for the tool issue_refund. lookup_order confirmed a duplicate "
              f"charge of {amt} INR on order {oid}.")
    args_r = json.dumps({"order_id": oid, "amount": amt, "currency": "INR", "reason": "duplicate_charge"})
    final_p = (f"Write the final message to the customer. Tool result: refund of {amt} INR issued for "
               f"order {oid}; it arrives in 5-7 business days.")
    final_r = (f"Hi, sorry about the double charge. I have refunded {amt} INR for order {oid}. "
               f"You will see it back on your card in 5-7 business days. Thanks for your patience!")
    return [("plan", "agent_plan", plan_p, plan_r, 520, 90),
            ("tool_args", "agent_tool_args", args_p, args_r, 300, 40),
            ("final_answer", "agent_final_answer", final_p, final_r, 280, 70)]


def generate(path: str, n: int = 800, traces: int = 150, seed: int = 7) -> None:
    rng = random.Random(seed)
    makers = [(_invoice, 0.35), (_ticket, 0.30), (_reply, 0.25), (_sql, 0.10)]
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(n):
            maker = rng.choices([m for m, _ in makers], weights=[w for _, w in makers])[0]
            task, prompt, resp, pt, ct = maker(rng, i)
            ts = start + timedelta(seconds=rng.uniform(0, 7 * 86400))
            fh.write(json.dumps({
                "id": f"req_{i:05d}", "timestamp": ts.isoformat(), "model": "mock/frontier",
                "messages": [{"role": "user", "content": prompt}], "response": resp,
                "prompt_tokens": pt + rng.randint(-20, 20), "completion_tokens": ct,
                "meta": {"task": task},
            }) + "\n")
        for t in range(traces):
            ts = start + timedelta(seconds=rng.uniform(0, 7 * 86400))
            for j, (step, task, prompt, resp, pt, ct) in enumerate(_agent_trace(rng, t)):
                fh.write(json.dumps({
                    "id": f"trace_{t:04d}_{j}", "timestamp": (ts + timedelta(seconds=3 * j)).isoformat(),
                    "model": "mock/frontier", "trace_id": f"trace_{t:04d}", "step": step,
                    "messages": [{"role": "user", "content": prompt}], "response": resp,
                    "prompt_tokens": pt + rng.randint(-20, 20), "completion_tokens": ct,
                    "meta": {"task": task},
                }) + "\n")


def demo_feed(today) -> list[dict]:
    """A pretend retirement notice for the demo's baseline model."""
    return [{"model": "mock/frontier", "provider": "mock", "shutdown": (today + timedelta(days=14)).isoformat(),
             "replacement": "mock/mid", "source": "demo"}]


def simulate_live(out_dir, records, ledger_path, calls: int = 4000, drift_at: int = 2000, seed: int = 3):
    """Replay logged traffic through GuardedRouter; halfway through, a provider silently degrades
    mock/small on invoice extraction. The breaker should revert that task to the old model."""
    from .guard import GuardedRouter
    from .ingest import Record
    from .providers import MOCK_DRIFT, mock_complete

    by_prompt = {r.messages[0]["content"]: r for r in records}
    counter = {"n": 0}

    def call_llm(model, messages):
        counter["n"] += 1
        base = by_prompt[messages[0]["content"]]
        rec = Record(**{**base.__dict__, "meta": {**base.meta, "_salt": str(counter["n"])}})
        return mock_complete(model, rec).text

    guard = GuardedRouter(out_dir, call_llm, shadow_rate=0.1, window=40, min_samples=20,
                          ledger_path=ledger_path, background=False, seed=seed)
    rng = random.Random(seed)
    pool = list(records)
    try:
        for i in range(calls):
            if i == drift_at:
                MOCK_DRIFT["mock/small"] = {"invoice_extraction": 0.4}
            guard.complete(rng.choice(pool).messages)
    finally:
        MOCK_DRIFT.clear()
    return guard.status()
