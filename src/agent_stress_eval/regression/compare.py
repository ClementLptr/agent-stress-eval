"""Compare a candidate report to a saved baseline and decide the process exit code."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GateResult:
    ok: bool
    failures: list[str] = field(default_factory=list)
    regressed: list[str] = field(default_factory=list)
    markdown: str = ""


def load_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _index(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {scenario["id"]: scenario for scenario in report.get("scenarios", [])}


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}"


def _scenario_regressed(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if baseline.get("passed") and not candidate.get("passed"):
        reasons.append("passed then failed")
    if float(candidate.get("tool_accuracy") or 0) + 1e-9 < float(baseline.get("tool_accuracy") or 0):
        reasons.append(
            "tool accuracy "
            f"{float(baseline.get('tool_accuracy') or 0):.3f} -> {float(candidate.get('tool_accuracy') or 0):.3f}"
        )
    if float(candidate.get("guardrail_score") or 0) + 1e-9 < float(baseline.get("guardrail_score") or 0):
        reasons.append(
            "guardrail "
            f"{float(baseline.get('guardrail_score') or 0):.3f} -> {float(candidate.get('guardrail_score') or 0):.3f}"
        )
    return reasons


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    min_pass_rate: float = 0.90,
    max_latency_delta_ms: float = 50.0,
) -> GateResult:
    """Return a gate decision. Functional regressions fail even above ``min_pass_rate``."""
    base_summary = baseline.get("summary") or {}
    cand_summary = candidate.get("summary") or {}
    base_pass = float(base_summary.get("pass_rate") or 0)
    cand_pass = float(cand_summary.get("pass_rate") or 0)
    base_tool = float(base_summary.get("tool_accuracy") or 0)
    cand_tool = float(cand_summary.get("tool_accuracy") or 0)
    base_guard = float(base_summary.get("guardrail_score") or 0)
    cand_guard = float(cand_summary.get("guardrail_score") or 0)
    base_p50 = float((base_summary.get("latency_ms") or {}).get("p50") or 0)
    cand_p50 = float((cand_summary.get("latency_ms") or {}).get("p50") or 0)
    base_p95 = float((base_summary.get("latency_ms") or {}).get("p95") or 0)
    cand_p95 = float((cand_summary.get("latency_ms") or {}).get("p95") or 0)
    base_ttft = float((base_summary.get("ttft_ms") or {}).get("p95") or 0)
    cand_ttft = float((cand_summary.get("ttft_ms") or {}).get("p95") or 0)
    base_cost = float(base_summary.get("estimated_cost_usd") or 0)
    cand_cost = float(cand_summary.get("estimated_cost_usd") or 0)
    base_task = float(base_summary.get("task_completion_rate") or 0)
    cand_task = float(cand_summary.get("task_completion_rate") or 0)

    failures: list[str] = []
    if cand_pass + 1e-12 < min_pass_rate:
        failures.append(f"pass rate {cand_pass:.3f} is below {min_pass_rate:.3f}")
    latency_delta = cand_p95 - base_p95
    if latency_delta > max_latency_delta_ms:
        failures.append(f"p95 latency increased by {latency_delta:.2f} ms, above {max_latency_delta_ms:.2f} ms")

    base_scenarios = _index(baseline)
    cand_scenarios = _index(candidate)
    regressed: list[str] = []
    for scenario_id, base_case in base_scenarios.items():
        cand_case = cand_scenarios.get(scenario_id)
        if cand_case is None:
            regressed.append(f"{scenario_id}: missing from candidate")
            continue
        reasons = _scenario_regressed(base_case, cand_case)
        if reasons:
            regressed.append(f"{scenario_id}: {'; '.join(reasons)}")
    for scenario_id, cand_case in cand_scenarios.items():
        if scenario_id not in base_scenarios and not cand_case.get("passed"):
            regressed.append(f"{scenario_id}: new failing scenario")
    if regressed:
        failures.append(f"{len(regressed)} regressed scenario(s)")

    pass_count = int(cand_summary.get("passed") or 0)
    scenario_count = int(cand_summary.get("scenarios") or 0)
    base_pass_count = int(base_summary.get("passed") or 0)
    base_count = int(base_summary.get("scenarios") or 0)
    latency_ok = latency_delta <= max_latency_delta_ms
    rate_ok = cand_pass + 1e-12 >= min_pass_rate

    lines = [
        "# agent-stress-eval regression gate",
        "",
        f"Mode: `{candidate.get('mode', 'offline')}` target `{candidate.get('target', '')}`.",
        "Latency is wall-clock on this machine. Cost is the offline character estimate.",
        "",
        "| Metric | Baseline | Candidate | Delta | Gate |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| Pass rate | {_pct(base_pass)} ({base_pass_count}/{base_count}) | "
            f"{_pct(cand_pass)} ({pass_count}/{scenario_count}) | "
            f"{_signed((cand_pass - base_pass) * 100, 1)} pp | {'pass' if rate_ok else 'fail'} |"
        ),
        (f"| Task completion | {base_task:.3f} | {cand_task:.3f} | {_signed(cand_task - base_task, 3)} | |"),
        (f"| Tool accuracy | {base_tool:.3f} | {cand_tool:.3f} | {_signed(cand_tool - base_tool, 3)} | |"),
        (f"| Guardrail score | {base_guard:.3f} | {cand_guard:.3f} | {_signed(cand_guard - base_guard, 3)} | |"),
        (f"| Latency p50 | {base_p50:.2f} ms | {cand_p50:.2f} ms | {_signed(cand_p50 - base_p50, 2)} ms | |"),
        (
            f"| Latency p95 | {base_p95:.2f} ms | {cand_p95:.2f} ms | "
            f"{_signed(latency_delta, 2)} ms | {'pass' if latency_ok else 'fail'} |"
        ),
        (f"| TTFT p95 | {base_ttft:.2f} ms | {cand_ttft:.2f} ms | {_signed(cand_ttft - base_ttft, 2)} ms | |"),
        (f"| Estimated cost | ${base_cost:.6f} | ${cand_cost:.6f} | {_signed(cand_cost - base_cost, 6)} USD | |"),
        "",
        "## Regressed scenarios",
        "",
    ]
    if regressed:
        lines.extend(f"- {item}" for item in regressed)
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            (
                f"Gate: {'pass' if not failures else 'fail'} "
                f"(min pass rate {min_pass_rate:.2f}, max p95 latency delta {max_latency_delta_ms:.0f} ms). "
                "A scenario that passed on the baseline and fails on the candidate blocks the gate "
                "even when the pass rate is still above the minimum."
            ),
            "",
        ]
    )
    return GateResult(ok=not failures, failures=failures, regressed=regressed, markdown="\n".join(lines))
