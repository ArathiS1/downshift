"""Send realistic test requests through the Downshift proxy, the same way a real app would.

Run the proxy first, in another terminal:   downshift serve --log traffic.jsonl
Then:                                       python send_test_traffic.py --model gpt-4.1-mini --n 40

Each request goes app -> Downshift proxy -> the provider, and the proxy logs it to traffic.jsonl.
"""
import argparse
import random

from openai import OpenAI

TICKETS = [
    "I was charged twice for my subscription this month", "The export button crashes the app on Android",
    "Please add dark mode to the mobile app", "How do I change the email on my account",
    "My invoice shows the wrong plan price", "Login page keeps redirecting in a loop",
    "Can you support SSO with Okta", "I want to add three more seats to my team",
    "Why did my card get charged after I cancelled", "Dashboard charts are blank since the update",
]
NAMES = ["Priya", "Rahul", "Ananya", "Vikram", "Meera", "Arjun", "Emma", "Liam"]


def requests(n, rng):
    for _ in range(n):
        ticket = rng.choice(TICKETS)
        kind = rng.choice(["classify", "reply", "extract"])
        if kind == "classify":
            yield "ticket_triage", [
                {"role": "system", "content": "Classify the support ticket into one of: billing, bug, "
                                              "feature_request, account. Reply with the label only."},
                {"role": "user", "content": ticket}]
        elif kind == "reply":
            yield "support_reply", [
                {"role": "system", "content": "You are a friendly support agent. Reply in 2-3 sentences "
                                              "with clear next steps."},
                {"role": "user", "content": f"Customer {rng.choice(NAMES)} writes: {ticket}"}]
        else:
            yield "ticket_extract", [
                {"role": "system", "content": 'Return JSON only: {"customer": str, "category": one of "billing", '
                                              '"bug", "feature_request", "account", "urgent": bool}'},
                {"role": "user", "content": f"From {rng.choice(NAMES)}: {ticket}"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1-mini", help="The model your 'app' uses")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--url", default="http://127.0.0.1:8787/v1")
    ap.add_argument("--key", default="any", help="Only needed if you started the proxy with --key")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="Leave room for reasoning models: a small budget can be spent entirely on thinking")
    args = ap.parse_args()

    client = OpenAI(base_url=args.url, api_key=args.key)
    rng = random.Random(7)
    ok = 0
    for i, (task, messages) in enumerate(requests(args.n, rng), 1):
        try:
            resp = client.chat.completions.create(model=args.model, messages=messages, temperature=0,
                                                  max_tokens=args.max_tokens,
                                                  extra_headers={"X-Downshift-Task": task})
            ok += 1
            print(f"{i:>3}. [{task}] via {resp.model}: {(resp.choices[0].message.content or '')[:60]!r}")
        except Exception as exc:
            print(f"{i:>3}. error: {str(exc)[:200]}")
    print(f"\nDone: {ok}/{args.n} requests went through the proxy. Check traffic.jsonl in the proxy's folder.")


if __name__ == "__main__":
    main()
