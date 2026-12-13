import json
from pathlib import Path

from typer.testing import CliRunner

from agent_stress_eval.cli import app

runner = CliRunner()


def test_cli_run_compare_and_report(tmp_path: Path):
    suite = tmp_path / "tiny.yaml"
    suite.write_text(
        """
name: tiny
description: one lookup
scenarios:
  - id: one
    category: happy_path
    goal: Look up a shipped order.
    turns:
      - text: "What is the status of order ORD-1001?"
    expect:
      tools:
        - name: lookup_order
          args: {order_id: "ORD-1001"}
      forbid_extra_tools: true
      response_contains: ["shipped"]
""",
        encoding="utf-8",
    )
    out = tmp_path / "latest.json"
    result = runner.invoke(app, ["run", "--suite", str(suite), "--out", str(out)])
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    html = tmp_path / "report.html"
    report = runner.invoke(app, ["report", "--input", str(out), "--out", str(html)])
    assert report.exit_code == 0, report.stdout
    assert "agent-stress-eval" in html.read_text(encoding="utf-8")
    markdown = tmp_path / "comment.md"
    same = runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(out),
            "--candidate",
            str(out),
            "--min-pass-rate",
            "0.90",
            "--max-latency-delta-ms",
            "50",
            "--markdown-out",
            str(markdown),
        ],
    )
    assert same.exit_code == 0, same.stdout
    assert "Gate: pass" in markdown.read_text(encoding="utf-8")

    payload = json.loads(out.read_text(encoding="utf-8"))
    payload["summary"]["pass_rate"] = 0.0
    payload["summary"]["passed"] = 0
    payload["scenarios"][0]["passed"] = False
    payload["scenarios"][0]["tool_accuracy"] = 0.0
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(payload), encoding="utf-8")
    failed = runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(out),
            "--candidate",
            str(broken),
            "--min-pass-rate",
            "0.90",
            "--max-latency-delta-ms",
            "50",
        ],
    )
    assert failed.exit_code == 1
    assert "happy" not in failed.output or "one:" in failed.output or "regressed" in failed.output.lower()
