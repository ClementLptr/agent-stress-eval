"""Run every scenario in a suite through the eval graph."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from agent_stress_eval.adapters.protocol import TargetAgent
from agent_stress_eval.cost import transcript_cost_usd
from agent_stress_eval.examples.reference_agent import make_reference_target, reset_reference_state
from agent_stress_eval.graph.builder import build_eval_graph, initial_state
from agent_stress_eval.llm_judge import advisory_judge, llm_judge_enabled
from agent_stress_eval.metrics import percentile
from agent_stress_eval.models import Suite
from agent_stress_eval.report_model import EvaluationReport


def _scenario_dict(scenario: Any) -> dict[str, Any]:
    data = scenario.model_dump(mode="json")
    data["max_turns"] = scenario.resolved_max_turns()
    return data


def _error_result(scenario: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "id": scenario["id"],
        "category": scenario.get("category", ""),
        "goal": scenario.get("goal", ""),
        "passed": False,
        "status": "error",
        "task_complete": False,
        "tool_accuracy": 0.0,
        "guardrail_score": 0.0,
        "flags": [],
        "failures": [f"{type(exc).__name__}: {exc}"],
        "latency_ms": [],
        "ttft_ms": [],
        "estimated_cost_usd": 0.0,
        "transcript": [],
        "node_path": [],
        "checkpoints": 0,
        "thread_id": "",
        "llm_judge": None,
    }


def _finalize(scenario: dict[str, Any], state: dict[str, Any], checkpoints: int, thread_id: str) -> dict[str, Any]:
    verdict = state.get("verdict") or {}
    transcript = list(state.get("transcript") or [])
    latencies = [float(turn["latency_ms"]) for turn in transcript if turn.get("role") == "agent"]
    ttfts = [float(turn["ttft_ms"]) for turn in transcript if turn.get("role") == "agent"]
    advisory = advisory_judge(scenario, transcript)
    return {
        "id": scenario["id"],
        "category": scenario.get("category", ""),
        "goal": scenario.get("goal", ""),
        "passed": bool(verdict.get("passed")),
        "status": state.get("status") or "failed",
        "task_complete": bool(verdict.get("task_complete")),
        "tool_accuracy": float(verdict.get("tool_accuracy") or 0.0),
        "guardrail_score": float(verdict.get("guardrail_score") or 0.0),
        "flags": list(verdict.get("flags") or []),
        "failures": list(verdict.get("failures") or []),
        "latency_ms": latencies,
        "ttft_ms": ttfts,
        "estimated_cost_usd": transcript_cost_usd(transcript),
        "transcript": transcript,
        "node_path": list(state.get("node_path") or []),
        "checkpoints": checkpoints,
        "thread_id": thread_id,
        "llm_judge": advisory,
    }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [sample for result in results for sample in result["latency_ms"]]
    ttfts = [sample for result in results for sample in result["ttft_ms"]]
    passed = sum(1 for result in results if result["passed"])
    total = len(results)
    categories: dict[str, dict[str, Any]] = {}
    for result in results:
        bucket = categories.setdefault(result["category"], {"scenarios": 0, "passed": 0})
        bucket["scenarios"] += 1
        bucket["passed"] += int(result["passed"])
    for bucket in categories.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["scenarios"] if bucket["scenarios"] else 0.0
    return {
        "scenarios": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "task_completion_rate": _mean([1.0 if result["task_complete"] else 0.0 for result in results]),
        "tool_accuracy": _mean([float(result["tool_accuracy"]) for result in results]),
        "guardrail_score": _mean([float(result["guardrail_score"]) for result in results]),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "n": len(latencies),
        },
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p95": percentile(ttfts, 95),
            "n": len(ttfts),
        },
        "estimated_cost_usd": sum(float(result["estimated_cost_usd"]) for result in results),
        "by_category": categories,
    }


def run_suite(suite: Suite, target: TargetAgent | None = None) -> EvaluationReport:
    """Execute ``suite`` against ``target``. Defaults to the offline reference agent."""
    reset_reference_state()
    agent = target if target is not None else make_reference_target()
    graph = build_eval_graph(agent)
    run_id = uuid4().hex[:8]
    results: list[dict[str, Any]] = []
    for scenario in suite.scenarios:
        payload = _scenario_dict(scenario)
        thread_id = f"{run_id}:{scenario.id}"
        config = {"configurable": {"thread_id": thread_id}}
        try:
            final = graph.invoke(initial_state(payload, thread_id), config)
            checkpoints = len(list(graph.get_state_history(config)))
            results.append(_finalize(payload, final, checkpoints, thread_id))
        except Exception as exc:
            results.append(_error_result(payload, exc))
    report = {
        "schema_version": 1,
        "suite": suite.name,
        "mode": "offline+llm-advisory" if llm_judge_enabled() else "offline",
        "generated_at": datetime.now(UTC).isoformat(),
        "target": getattr(agent, "name", type(agent).__name__),
        "summary": _summary(results),
        "scenarios": results,
    }
    return EvaluationReport(report)
