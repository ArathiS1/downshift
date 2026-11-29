"""Decide whether a candidate's answer is at least as good as the current model's.

Outcome per sample: "win" (candidate better), "tie" (no worse), "loss" (worse).
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass

from .ingest import Record, strip_fences

JUDGE_PROMPT = """You are grading two answers to the same request.
Decide which answer better fulfils the request (correctness first, then completeness, then clarity).
Ignore length and style unless they affect usefulness.

REQUEST:
{prompt}

ANSWER A:
{a}

ANSWER B:
{b}

Reply with JSON only: {{"winner": "A" | "B" | "TIE", "reason": "<one sentence>"}}"""


@dataclass
class Outcome:
    result: str  # win | tie | loss
    detail: str = ""


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        items = [_norm(x) for x in v]
        if all(isinstance(x, (str, int, float, bool)) or x is None for x in items):
            return sorted(items, key=lambda x: (str(type(x)), str(x)))  # order doesn't matter for plain lists
        return items
    return v


def score_json(baseline: str, candidate: str) -> Outcome:
    try:
        b = json.loads(strip_fences(baseline))
    except ValueError:
        return Outcome("tie", "baseline not valid JSON; skipped strict check")
    try:
        c = json.loads(strip_fences(candidate))
    except ValueError:
        return Outcome("loss", "candidate output is not valid JSON")
    if isinstance(b, dict) and isinstance(c, dict):
        keys = set(b) | set(c)
        wrong = sorted(k for k in keys if _norm(b.get(k)) != _norm(c.get(k)))
        if not wrong:
            return Outcome("tie", "all fields match")
        return Outcome("loss", f"fields differ: {', '.join(wrong[:5])}")
    return Outcome("tie" if _norm(b) == _norm(c) else "loss", "value comparison")


def score_label(baseline: str, candidate: str) -> Outcome:
    same = _norm(baseline).strip(".") == _norm(candidate).strip(".")
    return Outcome("tie" if same else "loss", "" if same else f"label {candidate.strip()!r} != {baseline.strip()!r}")


class MockJudge:
    """Offline judge for demos/tests: textual similarity to the baseline answer."""

    name = "mock-similarity"

    def compare(self, prompt: str, a: str, b: str) -> str:
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.8:
            return "TIE"
        return "A" if len(a) >= len(b) else "B"


class LLMJudge:
    def __init__(self, model: str):
        self.model = model
        self.name = f"llm:{model}"

    def compare(self, prompt: str, a: str, b: str) -> str:
        """Judge once per unique (prompt, A, B) and remember it, so the same data always gets the same verdict."""
        from . import providers

        msg = JUDGE_PROMPT.format(prompt=prompt[:6000], a=a[:4000], b=b[:4000])
        key_messages = [{"role": "user", "content": msg}]
        cache = providers._CACHE
        if cache is not None:
            hit = cache.get(f"judge:{self.model}", key_messages)
            if hit is not None:
                return hit["winner"]
        import litellm

        resp = litellm.completion(model=self.model, messages=key_messages, temperature=0)
        text = resp.choices[0].message.content or ""
        match = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', text)
        winner = match.group(1) if match else "TIE"
        if cache is not None:
            cache.put(f"judge:{self.model}", key_messages, {"winner": winner})
        return winner


def score_text(prompt: str, baseline: str, candidate: str, judge) -> Outcome:
    """Pairwise judging run twice with the answer order swapped, to cancel position bias."""
    if not candidate.strip():
        return Outcome("loss", "empty answer")
    first = judge.compare(prompt, baseline, candidate)   # candidate is B
    second = judge.compare(prompt, candidate, baseline)  # candidate is A
    cand_first = {"A": "loss", "B": "win", "TIE": "tie"}[first]
    cand_second = {"A": "win", "B": "loss", "TIE": "tie"}[second]
    if cand_first == cand_second:
        detail = {"loss": "judge preferred the current model's answer in both orders",
                  "win": "judge preferred the candidate in both orders", "tie": "judged equivalent"}[cand_first]
        return Outcome(cand_first, detail)
    if "loss" in (cand_first, cand_second) and "win" in (cand_first, cand_second):
        return Outcome("tie", "judge flipped with order (position bias)")
    # one tie + one decision: lean to the decision, conservatively
    return Outcome("loss" if "loss" in (cand_first, cand_second) else "tie", "split verdict")


def score(record: Record, candidate_text: str, judge) -> Outcome:
    if record.kind == "json":
        return score_json(record.response, candidate_text)
    if record.kind == "label":
        return score_label(record.response, candidate_text)
    return score_text(record.prompt_text, record.response, candidate_text, judge)


def get_judge(model: str | None):
    if model is None or model.startswith("mock"):
        return MockJudge()
    return LLMJudge(model)
