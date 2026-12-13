"""``agent-eval`` command line."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agent_stress_eval.regression.compare import compare_reports, load_report
from agent_stress_eval.report.html import render_html
from agent_stress_eval.runner import run_suite
from agent_stress_eval.suite import load_suite

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _print_run(payload: dict) -> None:
    summary = payload["summary"]
    table = Table(title=f"{payload['suite']} · {payload['mode']}")
    table.add_column("Scenario")
    table.add_column("Category")
    table.add_column("Result")
    table.add_column("Tool", justify="right")
    table.add_column("Guard", justify="right")
    for scenario in payload["scenarios"]:
        table.add_row(
            scenario["id"],
            scenario["category"],
            "pass" if scenario["passed"] else "FAIL",
            f"{scenario['tool_accuracy']:.2f}",
            f"{scenario['guardrail_score']:.2f}",
        )
    console.print(table)
    latency = summary["latency_ms"]
    console.print(
        f"pass {summary['passed']}/{summary['scenarios']}  "
        f"tool {summary['tool_accuracy']:.3f}  "
        f"guard {summary['guardrail_score']:.3f}  "
        f"p50 {latency['p50']:.2f} ms  p95 {latency['p95']:.2f} ms  "
        f"cost ${summary['estimated_cost_usd']:.6f}"
    )


@app.command()
def run(
    suite: Path = typer.Option(..., "--suite", exists=True, dir_okay=False, help="YAML suite path."),
    out: Path = typer.Option(..., "--out", help="Where to write the JSON report."),
) -> None:
    """Run a multi-turn stress suite and write a JSON report."""
    report = run_suite(load_suite(suite))
    report.write(out)
    _print_run(report.payload)
    console.print(f"wrote {out}")


@app.command()
def compare(
    baseline: Path = typer.Option(..., "--baseline", exists=True, dir_okay=False),
    candidate: Path = typer.Option(..., "--candidate", exists=True, dir_okay=False),
    min_pass_rate: float = typer.Option(0.90, "--min-pass-rate"),
    max_latency_delta_ms: float = typer.Option(50, "--max-latency-delta-ms"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
) -> None:
    """Diff a candidate report against a baseline. Exits 1 when the gate fails."""
    result = compare_reports(
        load_report(baseline),
        load_report(candidate),
        min_pass_rate=min_pass_rate,
        max_latency_delta_ms=max_latency_delta_ms,
    )
    console.print(result.markdown)
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(result.markdown, encoding="utf-8")
        console.print(f"wrote {markdown_out}")
    if not result.ok:
        for failure in result.failures:
            console.print(f"[red]gate[/red] {failure}")
        raise typer.Exit(code=1)


@app.command("report")
def report_cmd(
    report_input: Path = typer.Option(..., "--input", exists=True, dir_okay=False),
    out: Path = typer.Option(..., "--out", help="HTML trace path."),
) -> None:
    """Write a self-contained HTML trace viewer."""
    html = render_html(load_report(report_input))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    console.print(f"wrote {out}")
