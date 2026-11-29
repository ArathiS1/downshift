"""Drop-in, OpenAI-compatible proxy: adopt Downshift by changing one base URL, no code changes.

Two modes:
  record  - forward every request to the model the app asked for and log it (collect a week of real traffic)
  route   - send each request to the cheapest model proven SAFE for its task, shadow-check, auto-revert,
            enforce an hourly spend cap, and keep logging

    downshift serve --log traffic.jsonl                       # record mode
    downshift serve --log traffic.jsonl --routes downshift-out --max-cost-per-hour 20   # route mode

Then point your app at it:  OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<--key, or anything>")

Supports POST /v1/chat/completions (non-streaming), GET /v1/models, GET /health. Binds to 127.0.0.1 by default.
"""
from __future__ import annotations

import json
import secrets
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .capture import record
from .ingest import estimate_tokens

PASS_PARAMS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "response_format", "seed")


def litellm_call(model: str, messages: list[dict], **params) -> tuple[str, int | None, int | None]:
    import litellm

    resp = litellm.completion(model=model, messages=messages, **params)
    usage = getattr(resp, "usage", None)
    return (resp.choices[0].message.content or "", getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None))


def make_handler(*, log_path: Path, guard=None, api_key: str | None = None,
                 call: Callable = litellm_call):
    class Handler(BaseHTTPRequestHandler):
        server_version = "downshift"

        def log_message(self, fmt, *args):  # keep the console quiet; the log file is the record
            pass

        def _send(self, code: int, body: dict, headers: dict | None = None):
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            if not api_key:
                return True
            got = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            return secrets.compare_digest(got, api_key)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                return self._send(200, {"status": "ok", "mode": "route" if guard else "record"})
            if self.path.rstrip("/") == "/v1/models":
                models = sorted({r["model"] for r in guard.router.routes.values()} |
                                {r["baseline_model"] for r in guard.router.routes.values()}) if guard else []
                return self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in models]})
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "only /v1/chat/completions is supported"}})
            if not self._authorised():
                return self._send(401, {"error": {"message": "invalid API key for this Downshift proxy"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._send(400, {"error": {"message": "body must be JSON"}})
            if body.get("stream"):
                return self._send(400, {"error": {"message": "streaming is not supported by the Downshift proxy yet"}})
            model, messages = body.get("model"), body.get("messages")
            if not model or not isinstance(messages, list):
                return self._send(400, {"error": {"message": "model and messages are required"}})
            params = {k: body[k] for k in PASS_PARAMS if k in body}
            task = self.headers.get("X-Downshift-Task")
            try:
                used, task_name = model, task or ""
                if guard is not None and self._routable(model, messages):
                    from .guard import CostLimitExceeded

                    try:
                        text, used, task_name = guard.complete_with_info(messages)
                    except CostLimitExceeded as exc:
                        return self._send(429, {"error": {"message": str(exc), "type": "downshift_cost_limit"}})
                    pt = ct = None
                else:
                    text, pt, ct = call(model, messages, **params)
                record(log_path, model=used, messages=messages, response=text, prompt_tokens=pt,
                       completion_tokens=ct, task=task_name or None)
            except Exception as exc:  # upstream/provider error
                return self._send(502, {"error": {"message": f"upstream error: {str(exc)[:300]}"}})
            prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
            pt = pt or estimate_tokens(prompt_text)
            ct = ct or estimate_tokens(text)
            return self._send(200, {
                "id": f"chatcmpl-ds-{uuid.uuid4().hex[:16]}", "object": "chat.completion", "created": int(time.time()),
                "model": used,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            }, headers={"X-Downshift-Model": used, "X-Downshift-Task": task_name or ""})

        def _routable(self, model, messages) -> bool:
            """Only reroute requests for the model the routes were proven against."""
            cid = str(guard.router.cluster_for(messages))
            route = guard.router.routes.get(cid)
            return bool(route) and route["baseline_model"] == model

    return Handler


def serve(log_path: str | Path, routes: str | Path | None = None, host: str = "127.0.0.1", port: int = 8787,
          api_key: str | None = None, max_cost_per_hour: float | None = None, shadow_rate: float = 0.05,
          judge_model: str | None = None, ledger_path: str | Path | None = None, prices: dict | None = None):
    guard = None
    if routes:
        from .guard import GuardedRouter

        guard = GuardedRouter(routes, lambda m, msgs: litellm_call(m, msgs, temperature=0)[0],
                              shadow_rate=shadow_rate, judge_model=judge_model, prices=prices,
                              ledger_path=ledger_path or Path(routes) / "ledger.jsonl",
                              max_cost_per_hour=max_cost_per_hour)
    handler = make_handler(log_path=Path(log_path), guard=guard, api_key=api_key)
    httpd = ThreadingHTTPServer((host, port), handler)
    return httpd, guard
