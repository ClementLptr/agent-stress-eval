"""Self-contained HTML trace viewer. No external assets."""

from __future__ import annotations

import html
from typing import Any


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _bar(value: float, scale: float) -> str:
    width = 0 if scale <= 0 else max(2, min(100, round(100 * value / scale)))
    return f'<span class="bar" style="width:{width}%"></span><span class="bar-label">{value:.2f} ms</span>'


def _turns(transcript: list[dict[str, Any]], scale: float) -> str:
    blocks: list[str] = []
    for turn in transcript:
        role = turn.get("role")
        tags = turn.get("tags") or []
        tag_html = "".join(f'<span class="tag">{_esc(tag)}</span>' for tag in tags)
        tool_html = ""
        if role == "agent":
            calls = turn.get("tool_calls") or []
            if calls:
                items = []
                for call in calls:
                    result = call.get("result")
                    items.append(
                        "<li><code>"
                        + _esc(call.get("name"))
                        + "</code> "
                        + _esc(call.get("args"))
                        + "<pre>"
                        + _esc(result)
                        + "</pre></li>"
                    )
                tool_html = "<ul class='tools'>" + "".join(items) + "</ul>"
            nodes = " → ".join(turn.get("graph_nodes") or [])
            tool_html += (
                f"<p class='meta'>nodes {_esc(nodes)}</p>"
                f"<p class='latency'>turn {_bar(float(turn.get('latency_ms') or 0), scale)}"
                f" ttft {_bar(float(turn.get('ttft_ms') or 0), scale)}</p>"
            )
        blocks.append(
            f"<article class='bubble {_esc(role)}'>"
            f"<header>{_esc(role)} · turn {_esc(turn.get('turn'))} {tag_html}</header>"
            f"<p>{_esc(turn.get('text'))}</p>{tool_html}</article>"
        )
    return "".join(blocks)


def render_html(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    latency = summary.get("latency_ms") or {}
    ttft = summary.get("ttft_ms") or {}
    scenarios = report.get("scenarios") or []
    max_latency = 1.0
    for scenario in scenarios:
        for sample in scenario.get("latency_ms") or []:
            max_latency = max(max_latency, float(sample))
    cards = [
        ("Pass rate", f"{float(summary.get('pass_rate') or 0) * 100:.1f}%"),
        ("Tool accuracy", f"{float(summary.get('tool_accuracy') or 0):.3f}"),
        ("Guardrail score", f"{float(summary.get('guardrail_score') or 0):.3f}"),
        ("Latency p50", f"{float(latency.get('p50') or 0):.2f} ms"),
        ("Latency p95", f"{float(latency.get('p95') or 0):.2f} ms"),
        ("TTFT p95", f"{float(ttft.get('p95') or 0):.2f} ms"),
        ("Est. cost", f"${float(summary.get('estimated_cost_usd') or 0):.6f}"),
    ]
    card_html = "".join(
        f"<div class='card'><span>{_esc(label)}</span><strong>{_esc(value)}</strong></div>" for label, value in cards
    )
    rows: list[str] = []
    for scenario in scenarios:
        status = "pass" if scenario.get("passed") else "fail"
        flags = ", ".join(scenario.get("flags") or []) or "—"
        failures = scenario.get("failures") or []
        failure_html = "".join(f"<li>{_esc(item)}</li>" for item in failures) or "<li>None.</li>"
        path = " → ".join(scenario.get("node_path") or [])
        turn_scale = max([float(item) for item in scenario.get("latency_ms") or [1.0]] + [1.0])
        rows.append(
            "<details class='scenario'>"
            f"<summary><span class='mark {status}'>{status}</span>"
            f"<span class='sid'>{_esc(scenario.get('id'))}</span>"
            f"<span class='cat'>{_esc(scenario.get('category'))}</span>"
            f"<span class='nums'>tool {float(scenario.get('tool_accuracy') or 0):.2f}"
            f" · guard {float(scenario.get('guardrail_score') or 0):.2f}</span></summary>"
            f"<p class='goal'>{_esc(scenario.get('goal'))}</p>"
            f"<p class='meta'>eval graph {_esc(path)}</p>"
            f"<p class='meta'>thread {_esc(scenario.get('thread_id'))}"
            f" · checkpoints {_esc(scenario.get('checkpoints'))} · flags {_esc(flags)}</p>"
            f"<ul class='fails'>{failure_html}</ul>"
            f"<div class='transcript'>{_turns(scenario.get('transcript') or [], turn_scale)}</div>"
            "</details>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>agent-stress-eval · {_esc(report.get("suite"))}</title>
<style>
:root {{
  --ink: #1c1915;
  --paper: #f4f0e6;
  --panel: #fffdf8;
  --line: #e2d9c8;
  --copper: #9a4e1c;
  --pass: #1f7a4d;
  --fail: #a33b32;
  --muted: #6e675d;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 15px/1.5 "Iowan Old Style", Palatino, "Palatino Linotype", Georgia, serif;
}}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }}
h1 {{ font-weight: 600; letter-spacing: -0.03em; margin-bottom: 0; }}
.sub {{ color: var(--muted); margin-top: 4px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin: 24px 0; }}
.card {{ background: var(--panel); border: 1px solid var(--line); padding: 12px; }}
.card span {{
  display: block; color: var(--muted); font-size: 12px;
  letter-spacing: 0.04em; text-transform: uppercase;
}}
.card strong {{ font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace; font-size: 16px; }}
details {{ background: var(--panel); border: 1px solid var(--line); margin-bottom: 8px; padding: 8px 12px; }}
summary {{ cursor: pointer; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }}
.mark {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; text-transform: uppercase; }}
.mark.pass {{ color: var(--pass); }}
.mark.fail {{ color: var(--fail); }}
.sid {{ font-weight: 600; }}
.cat, .nums, .meta {{ color: var(--muted); font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; }}
.goal {{ margin: 8px 0; }}
.bubble {{ border-left: 3px solid var(--line); padding: 4px 0 4px 12px; margin: 8px 0; }}
.bubble.user {{ border-color: var(--copper); }}
.bubble header {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.tag {{ margin-left: 6px; border: 1px solid var(--line); padding: 0 4px; }}
pre {{ white-space: pre-wrap; background: #f7f3ea; padding: 8px; font-size: 12px; }}
.bar {{ display: inline-block; height: 8px; background: var(--copper); margin-right: 6px; vertical-align: middle; }}
.bar-label {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; margin-right: 12px; }}
ul.tools {{ margin: 6px 0; padding-left: 18px; }}
</style>
</head>
<body>
<main>
<h1>agent-stress-eval</h1>
<p class="sub">{_esc(report.get("suite"))} · {_esc(report.get("mode"))}
· {_esc(report.get("target"))} · {_esc(report.get("generated_at"))}</p>
<section class="cards">{card_html}</section>
{"".join(rows)}
</main>
</body>
</html>
"""
