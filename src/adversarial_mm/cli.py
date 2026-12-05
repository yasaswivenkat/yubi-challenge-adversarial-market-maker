"""Command-line entrypoints for end-to-end execution, benchmarking, and tournament runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

from adversarial_mm.bench.runner import run_benchmark_suite
from adversarial_mm.report.html_report import generate_html_report


def _render_console_summary(console: Console, summary) -> None:
    lb = Table(title="Yubi Market-Making Challenge — Out-of-Sample Leaderboard")
    lb.add_column("Agent", style="bold cyan")
    lb.add_column("Mean PnL (ticks)", justify="right")
    lb.add_column("Mean Sharpe", justify="right")
    lb.add_column("Mean Max DD", justify="right")
    lb.add_column("Inv RMS", justify="right")
    lb.add_column("5-Tick Markout", justify="right")
    lb.add_column("p99 Latency (us)", justify="right")
    lb.add_column("Violations", justify="right")

    for agent_id, row in sorted(summary.leaderboard.items(), key=lambda kv: kv[1]["mean_pnl_ticks"], reverse=True):
        lb.add_row(
            agent_id,
            f"{row['mean_pnl_ticks']:,.2f}",
            f"{row['mean_sharpe']:.3f}",
            f"{row['mean_max_dd_ticks']:,.2f}",
            f"{row['mean_inv_rms']:.2f}",
            f"{row['mean_markout_5']:+.3f}",
            f"{row['p99_latency_us']:.1f}",
            f"{int(row['total_violations'])}",
        )
    console.print(lb)

    sc_table = Table(title="Per-Scenario Breakdown (Seed 42)")
    sc_table.add_column("Scenario", style="bold")
    sc_table.add_column("Agent")
    sc_table.add_column("PnL (ticks)", justify="right")
    sc_table.add_column("Sharpe", justify="right")
    sc_table.add_column("Max DD", justify="right")
    sc_table.add_column("Maker Ratio", justify="right")
    sc_table.add_column("Markout-5", justify="right")

    for res in summary.results:
        if res.seed != 42:
            continue
        for agent_id, m in res.metrics.items():
            sc_table.add_row(
                res.scenario.name,
                agent_id,
                f"{m.total_pnl_ticks:,.2f}",
                f"{m.sharpe_ratio:.3f}",
                f"{m.max_drawdown_ticks:,.2f}",
                f"{m.maker_fill_ratio:.1%}",
                f"{m.avg_markout_5_ticks:+.3f}",
            )
    console.print(sc_table)


def main(argv: list[str] | None = None) -> int:
    """Run full out-of-sample adversarial benchmark, invariant audit, and HTML report."""
    parser = argparse.ArgumentParser(
        prog="mm-run",
        description="Run the Adversarial Market-Making Agent benchmark and generate reports.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 101, 2026],
        help="Random seeds for out-of-sample multi-regime evaluation.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/latest_report.html"),
        help="Path for the self-contained HTML telemetry report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("reports/latest_summary.json"),
        help="Path for machine-readable JSON benchmark metrics.",
    )
    args = parser.parse_args(argv)

    console = Console()
    console.print("[bold cyan]Running Adversarial Market-Making Evaluation Suite...[/bold cyan]")
    summary = run_benchmark_suite(seeds=tuple(args.seeds))

    _render_console_summary(console, summary)
    report_path = generate_html_report(summary, args.report)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_wall_time_sec": summary.total_wall_time_sec,
        "total_invariant_violations": summary.total_invariant_violations,
        "leaderboard": summary.leaderboard,
        "episodes": [
            {
                "scenario": r.scenario.name,
                "seed": r.seed,
                "total_trades": r.total_trades,
                "wall_time_sec": r.wall_time_sec,
                "metrics": {k: asdict(v) for k, v in r.metrics.items()},
            }
            for r in summary.results
        ],
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    console.print(f"[green]HTML report written to:[/green] {report_path}")
    console.print(f"[green]JSON summary written to:[/green] {args.json_out}")
    console.print(
        f"[bold]Total simulation wall time:[/bold] {summary.total_wall_time_sec:.2f}s | "
        f"[bold]Invariant violations:[/bold] {summary.total_invariant_violations}"
    )
    return 0 if summary.total_invariant_violations == 0 else 1


def bench_main() -> int:
    return main()


if __name__ == "__main__":
    raise SystemExit(main())
