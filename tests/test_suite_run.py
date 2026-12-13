from pathlib import Path

from agent_stress_eval.runner import run_suite
from agent_stress_eval.suite import load_suite

ROOT = Path(__file__).resolve().parents[1]


def test_reference_agent_passes_the_full_suite():
    report = run_suite(load_suite(ROOT / "suites" / "voice_agent_stress.yaml"))
    failed = [
        {
            "id": scenario["id"],
            "failures": scenario["failures"],
            "text": [turn["text"] for turn in scenario["transcript"] if turn["role"] == "agent"],
        }
        for scenario in report.payload["scenarios"]
        if not scenario["passed"]
    ]
    assert failed == []
    summary = report.summary
    assert summary["scenarios"] >= 20
    assert summary["pass_rate"] == 1.0
    assert summary["tool_accuracy"] == 1.0
    assert summary["guardrail_score"] == 1.0
    assert report.payload["mode"] in {"offline", "offline+llm-advisory"}
