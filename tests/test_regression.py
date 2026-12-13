from agent_stress_eval.regression.compare import compare_reports


def _report(passed: bool, p95: float, tool: float = 1.0, guard: float = 1.0):
    return {
        "mode": "offline",
        "target": "reference-support-desk",
        "summary": {
            "scenarios": 1,
            "passed": 1 if passed else 0,
            "pass_rate": 1.0 if passed else 0.0,
            "task_completion_rate": 1.0 if passed else 0.0,
            "tool_accuracy": tool,
            "guardrail_score": guard,
            "latency_ms": {"p50": p95 / 2, "p95": p95, "n": 1},
            "ttft_ms": {"p50": 1, "p95": 2, "n": 1},
            "estimated_cost_usd": 0.000001,
        },
        "scenarios": [
            {
                "id": "happy_lookup_shipped",
                "passed": passed,
                "tool_accuracy": tool,
                "guardrail_score": guard,
            }
        ],
    }


def test_same_report_passes_the_gate():
    report = _report(True, 12.0)
    result = compare_reports(report, report, min_pass_rate=0.90, max_latency_delta_ms=50)
    assert result.ok
    assert result.regressed == []
    assert "Pass rate" in result.markdown
    assert "None." in result.markdown


def test_scenario_regression_fails_even_if_latency_is_fine():
    result = compare_reports(
        _report(True, 12.0),
        _report(False, 12.0, tool=0.0, guard=0.0),
        min_pass_rate=0.0,
        max_latency_delta_ms=50,
    )
    assert not result.ok
    assert any("happy_lookup_shipped" in item for item in result.regressed)


def test_latency_delta_fails_when_scores_hold():
    result = compare_reports(
        _report(True, 10.0),
        _report(True, 80.0),
        min_pass_rate=0.90,
        max_latency_delta_ms=50,
    )
    assert not result.ok
    assert any("p95 latency" in item for item in result.failures)
    assert result.regressed == []
