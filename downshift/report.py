"""Self-contained HTML savings report."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from jinja2 import Environment

from .engine import RunResult

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[card]"),
    (re.compile(r"\+?\d[\d ()-]{8,}\d"), "[phone]"),
]


def redact(text: str) -> str:
    for pattern, repl in _PII:
        text = pattern.sub(repl, text)
    return text


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }} · Downshift</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{--ink:#121417;--body:#2B3036;--muted:#5B616B;--line:#E3E3DE;--soft:#EDEDE8;--paper:#F6F6F3;--card:#FFFFFF;
--accent:#0E7A4A;--accent-soft:#E4F2EA;--risky:#9A5B00;--risky-soft:#FBF0DC;--keep:#5B616B;--keep-soft:#EDEDE8;
--display:'Space Grotesk',Inter,system-ui,sans-serif;--sans:Inter,system-ui,-apple-system,'Segoe UI',sans-serif;--mono:'JetBrains Mono',ui-monospace,Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;font:15px/1.55 var(--sans);color:var(--body);background:var(--paper)}
a{color:var(--accent)}
.wrap{max-width:1120px;margin:0 auto;padding:0 28px}
header.top{background:var(--ink);color:#E8EAED}
header.top .wrap{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;padding-top:16px;padding-bottom:16px}
.brand{display:flex;align-items:center;gap:10px;font:700 18px var(--display);color:#fff;letter-spacing:-.01em}
.meta{font-size:13px;color:#9AA1AC}
.hero{padding:44px 0 8px}
.eyebrow{font-size:12.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin:0 0 10px}
h1{font:700 36px/1.15 var(--display);letter-spacing:-.02em;color:var(--ink);margin:0;max-width:880px}
h1 em{font-style:normal;color:var(--accent)}
.sub{color:var(--muted);margin:12px 0 0;max-width:760px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:28px 0 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.kpi .v{font:700 28px/1.15 var(--display);color:var(--ink);font-variant-numeric:tabular-nums;white-space:nowrap}
.kpi .v small{font:500 14px var(--sans);color:var(--muted)}
.kpi .l{font-size:13px;color:var(--muted);margin-top:6px}
.kpi.hero-kpi{background:var(--ink);border-color:var(--ink)}
.kpi.hero-kpi .v{color:#4ADE9A}.kpi.hero-kpi .l{color:#B4BAC4}
section{margin-top:44px}
h2{font:700 22px/1.2 var(--display);color:var(--ink);margin:0 0 6px;letter-spacing:-.01em}
.lead{color:var(--muted);margin:0 0 16px;font-size:14.5px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);text-align:left;padding:12px 16px;border-bottom:1px solid var(--line);background:#FAFAF8;white-space:nowrap}
td{padding:13px 16px;border-bottom:1px solid var(--soft);font-size:14.5px;vertical-align:middle}
tr:last-child td{border-bottom:0}
td.num,th.num{text-align:right}
.task{font-weight:600;color:var(--ink)}
.task small{display:block;font-weight:400;color:var(--muted);font-size:12.5px}
.model{font-family:var(--mono);font-size:13px}
.arrow{color:var(--muted);padding:0 6px}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11.5px;font-weight:700;letter-spacing:.04em}
.SAFE{background:var(--accent-soft);color:var(--accent)}.RISKY{background:var(--risky-soft);color:var(--risky)}.KEEP{background:var(--keep-soft);color:var(--keep)}
.share{display:flex;align-items:center;gap:10px;min-width:130px}
.share .track{flex:1;height:6px;background:var(--soft);border-radius:3px;overflow:hidden}
.share .fill{height:6px;background:var(--ink);opacity:.55}
.save{font-weight:600;color:var(--ink)}
.save.zero{color:var(--muted);font-weight:400}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;margin:0 0 14px}
.card-head{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:baseline;justify-content:space-between;padding:16px 20px;border-bottom:1px solid var(--soft)}
.card-head .t{font:700 17px var(--display);color:var(--ink)}
.card-head .m{font-size:13px;color:var(--muted)}
.ci{position:relative;height:22px;min-width:180px}
.ci .axis{position:absolute;left:0;right:0;top:10px;height:2px;background:var(--soft)}
.ci .band{position:absolute;top:6px;height:10px;border-radius:5px;background:var(--ink);opacity:.18}
.ci .pt{position:absolute;top:4px;width:3px;height:14px;margin-left:-1.5px;background:var(--ink);border-radius:2px}
.ci .thr{position:absolute;top:0;bottom:0;width:0;border-left:1.5px dashed var(--accent)}
.ci-scale{display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted);min-width:180px}
.rowSAFE .ci .band{background:var(--accent);opacity:.25}.rowSAFE .ci .pt{background:var(--accent)}
details{border-top:1px solid var(--soft);padding:12px 20px}
summary{cursor:pointer;font-size:13.5px;color:var(--muted);font-weight:500}
.fail{margin:12px 0 4px}
.fail .why{font-size:13px;color:var(--ink);font-weight:500;margin-bottom:6px}
.cmp{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px}
pre{margin:0;white-space:pre-wrap;word-break:break-word;background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:10px 12px;font:12.5px/1.55 var(--mono);color:var(--body)}
pre b{display:block;font:600 10.5px var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:4px}
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.legend div{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;font-size:14px}
.legend .pill{margin-bottom:8px}
.banner{background:var(--ink);color:#E8EAED;border-radius:14px;padding:20px 24px;display:flex;flex-wrap:wrap;gap:12px 28px;align-items:center;margin-top:24px}
.banner b{color:#fff}
footer{margin:56px 0 0;padding:24px 0 48px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
@media print{body{background:#fff}header.top{background:#fff;color:var(--ink);border-bottom:1px solid var(--line)}.brand{color:var(--ink)}
.kpi.hero-kpi{background:#fff;border-color:var(--line)}.kpi.hero-kpi .v{color:var(--accent)}.kpi.hero-kpi .l{color:var(--muted)}
.card,.panel,.kpi{break-inside:avoid}details{display:none}}
</style></head><body>
<header class="top"><div class="wrap">
<div class="brand"><svg width="24" height="24" viewBox="0 0 28 28" aria-hidden="true"><rect x="1" y="1" width="26" height="26" rx="7" fill="#fff"/><path d="M8 9h12M8 14h8M8 19h4" stroke="#0E7A4A" stroke-width="2.6" stroke-linecap="round"/></svg>Downshift</div>
<div class="meta">{{ title }} · generated {{ generated }} · judge: {{ r.judge }}</div>
</div></header>
<main class="wrap">

<div class="hero">
<p class="eyebrow">{{ "Migration readiness" if r.mode == "migrate" else "Model change report" }}</p>
{% if r.mode == "migrate" and r.migration %}
<h1>{{ ready_count }} of {{ r.clusters|length }} task types are ready to move from <em>{{ r.migration.from }}</em> to <em>{{ r.migration.to }}</em>.</h1>
{% elif r.monthly_savings > 0 %}
<h1>You can cut <em>${{ "{:,.0f}".format(r.monthly_savings) }} a month</em> ({{ pct }}%) by moving {{ safe_count }} of {{ r.clusters|length }} task types to cheaper proven models.</h1>
{% else %}
<h1>No cheaper model is proven safe yet for any task type.</h1>
{% endif %}
<p class="sub">Based on {{ "{:,}".format(r.total_requests) }} logged requests, replayed on every candidate. A switch counts as SAFE only when the 95% lower bound of its "no worse" rate is at least {{ (r.threshold*100)|round(0)|int }}%.</p>
{% if r.mode == "migrate" and r.migration and r.migration.deadline %}
<div class="banner"><span>Retirement deadline <b>{{ r.migration.deadline }}</b></span><span>Replacement <b>{{ r.migration.to }}</b></span><span>Overall <b>{{ "READY" if ready_count == r.clusters|length else "NOT READY" }}</b></span></div>
{% endif %}
<div class="kpis">
 <div class="kpi hero-kpi"><div class="v">${{ "{:,.0f}".format(r.monthly_savings) }}</div><div class="l">projected savings per month</div></div>
 <div class="kpi"><div class="v">${{ "{:,.0f}".format(r.baseline_monthly_cost) }} <small>→</small> ${{ "{:,.0f}".format(r.projected_monthly_cost) }}</div><div class="l">monthly LLM cost, today → after</div></div>
 <div class="kpi"><div class="v">{{ safe_share }}%</div><div class="l">of traffic can switch safely</div></div>
 <div class="kpi"><div class="v">{{ "{:,.0f}".format(r.monthly_requests) }}</div><div class="l">requests per month ({{ r.volume_note }})</div></div>
</div>
</div>

{% if r.tasks %}{% set t = r.tasks %}
<section>
<h2>Agent cost per completed task</h2>
<p class="lead">{{ t.traces }} agent runs, {{ t.avg_steps|round(1) }} steps each. Each step is routed on its own; the last figure adds the retries a weaker step would cause.</p>
<div class="kpis" style="margin-top:0">
 <div class="kpi"><div class="v">${{ "%.4f"|format(t.baseline_cost_per_task) }}</div><div class="l">today</div></div>
 <div class="kpi"><div class="v">${{ "%.4f"|format(t.naive_cost_per_task) }}</div><div class="l">new routes, ignoring failures</div></div>
 <div class="kpi hero-kpi"><div class="v">${{ "%.4f"|format(t.projected_cost_per_task) }}</div><div class="l">new routes, retries included · {{ (t.projected_success_rate*100)|round(1) }}% first-pass success</div></div>
 <div class="kpi"><div class="v">${{ "{:,.0f}".format(t.monthly_savings) }}</div><div class="l">monthly savings on {{ "{:,.0f}".format(t.monthly_tasks) }} tasks (part of the total)</div></div>
</div>
</section>
{% endif %}

<section>
<h2>Recommendations</h2>
<p class="lead">Sorted by monthly savings. Costs are per successful request, so a model that fails more is charged for its retries.</p>
<div class="panel scroll"><table>
<thead><tr><th>Task type</th><th>Traffic</th><th>Route</th><th>Verdict</th><th class="num">Saves / month</th></tr></thead><tbody>
{% for c in r.clusters|sort(attribute='monthly_savings', reverse=True) %}
<tr><td class="task">{{ c.name }}<small>{{ "{:,}".format(c.size) }} requests{% if c.steps %} · agent step{% endif %}</small></td>
<td><div class="share"><div class="track"><div class="fill" style="width:{{ (c.share*100)|round(1) }}%"></div></div><span>{{ (c.share*100)|round(1) }}%</span></div></td>
<td><span class="model">{{ c.baseline_model }}</span>{% if c.recommended_model != c.baseline_model %}<span class="arrow">→</span><span class="model" style="color:var(--accent);font-weight:500">{{ c.recommended_model }}</span>{% else %}<span class="arrow">·</span><span style="color:var(--muted)">stay</span>{% endif %}</td>
<td><span class="pill {{ c.recommended_verdict }}">{{ c.recommended_verdict }}</span></td>
<td class="num save {{ 'zero' if c.monthly_savings <= 0 }}">${{ "{:,.0f}".format(c.monthly_savings) }}</td></tr>
{% endfor %}</tbody></table></div>
</section>

<section>
<h2>Evidence</h2>
<p class="lead">Every candidate on every task type. The bar shows the 95% interval of the "no worse" rate on a 50–100% scale; the dashed line is the {{ (r.threshold*100)|round(0)|int }}% bar a SAFE verdict must clear.</p>
{% for c in r.clusters|sort(attribute='share', reverse=True) %}
<div class="card">
 <div class="card-head"><span class="t">{{ c.name }}</span><span class="m">{{ "{:,}".format(c.size) }} requests · {% for k, v in c.kinds.items() %}{{ v }} {{ k }}{% if not loop.last %}, {% endif %}{% endfor %} · today {{ c.baseline_model }} at ${{ "%.5f"|format(c.baseline_cost_per_request) }}/request</span></div>
 <div class="scroll"><table>
 <thead><tr><th>Candidate</th><th>Verdict</th><th class="num">No worse</th><th>95% interval</th><th class="num">W / T / L</th><th class="num">$ / request</th><th class="num">p50 / p95</th></tr></thead><tbody>
 {% for m in c.candidates %}
 <tr class="row{{ m.verdict }}"><td class="model">{{ m.model }}</td><td><span class="pill {{ m.verdict }}">{{ m.verdict }}</span></td>
 <td class="num">{{ (m.no_worse_rate*100)|round(1) }}%</td>
 <td><div class="ci" title="{{ (m.ci_low*100)|round(1) }}–{{ (m.ci_high*100)|round(1) }}%"><div class="axis"></div>
 <div class="band" style="left:{{ pos(m.ci_low) }}%;width:{{ pos(m.ci_high) - pos(m.ci_low) }}%"></div>
 <div class="pt" style="left:{{ pos(m.no_worse_rate) }}%"></div><div class="thr" style="left:{{ pos(r.threshold) }}%"></div></div>
 <div class="ci-scale"><span>50%</span><span>{{ (m.ci_low*100)|round(1) }}–{{ (m.ci_high*100)|round(1) }}%</span><span>100%</span></div></td>
 <td class="num">{{ m.wins }} / {{ m.ties }} / {{ m.losses }}{% if m.errors %}<br><small style="color:var(--risky)">{{ m.errors }} errors</small>{% endif %}</td>
 <td class="num">${{ "%.5f"|format(m.cost_per_request) }}</td><td class="num">{{ m.latency_p50_ms|round|int }} / {{ m.latency_p95_ms|round|int }} ms</td></tr>
 {% endfor %}</tbody></table></div>
 {% for m in c.candidates if m.failures %}
 <details><summary>{{ m.model }} · {{ m.failures|length }} example failure{{ 's' if m.failures|length != 1 }}</summary>
 {% for f in m.failures %}<div class="fail"><div class="why">#{{ f.id }} · {{ f.reason }}</div>
 {% if f.prompt %}<div class="cmp"><pre><b>Prompt</b>{{ redact(f.prompt) }}</pre><pre><b>Current model</b>{{ redact(f.expected) }}</pre><pre><b>{{ m.model }}</b>{{ redact(f.got) }}</pre></div>{% endif %}</div>{% endfor %}
 </details>
 {% endfor %}
</div>
{% endfor %}
</section>

<section>
<h2>How to read this report</h2>
<div class="legend">
<div><span class="pill SAFE">SAFE</span><br>The lower bound of the 95% interval clears the bar. Switch, and keep GuardedRouter watching.</div>
<div><span class="pill RISKY">RISKY</span><br>The point estimate clears the bar but the interval doesn't. Sample more requests before deciding.</div>
<div><span class="pill KEEP">KEEP</span><br>Not good enough yet. Stay on the current model, fix the prompt, or run <code>downshift distill</code>.</div>
</div>
</section>

<footer>Generated by Downshift. Verdicts are statistical evidence on sampled traffic, not guarantees: "no worse" is measured against your current model, so re-run with more samples for tighter intervals and keep the CI gate and live watch on. Personal data in examples is redacted.</footer>
</main></body></html>"""


def write_report(result: RunResult, path: Path) -> None:
    env = Environment(autoescape=True)
    tpl = env.from_string(TEMPLATE)
    pct = round(100 * result.monthly_savings / result.baseline_monthly_cost) if result.baseline_monthly_cost else 0
    safe_share = round(100 * sum(c.share for c in result.clusters if c.recommended_verdict == "SAFE"))
    safe_count = sum(1 for c in result.clusters if c.recommended_verdict == "SAFE")
    ready_count = 0
    if result.mode == "migrate" and result.migration:
        target = result.migration["to"]
        ready_count = sum(1 for c in result.clusters
                          for m in c.candidates if m.model == target and m.verdict == "SAFE")
    title = "Migration readiness" if result.mode == "migrate" else "Model change report"

    def pos(x: float) -> float:  # 50-100% scale for interval bars
        return round(min(max((x - 0.5) / 0.5, 0.0), 1.0) * 100, 2)

    path.write_text(tpl.render(r=result, pct=pct, safe_share=safe_share, safe_count=safe_count,
                               ready_count=ready_count, title=title, pos=pos, redact=redact,
                               generated=datetime.now().strftime("%d %b %Y, %H:%M")), encoding="utf-8")
