"""Self-contained dark-mode HTML/SVG telemetry report generator (zero external CDN)."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from pathlib import Path

from adversarial_mm.bench.runner import BenchmarkSummary
from adversarial_mm.sim.simulator import SimulationResult


def _polyline_svg(
    series_map: dict[str, list[float]],
    colors: dict[str, str],
    title: str,
    width: int = 760,
    height: int = 230,
) -> str:
    """Render a clean, self-contained responsive SVG multi-line chart."""
    all_vals = [v for vals in series_map.values() for v in vals]
    if not all_vals:
        return ""
    ymin = min(all_vals)
    ymax = max(all_vals)
    if abs(ymax - ymin) < 1e-9:
        ymax = ymin + 1.0

    pad_l, pad_r, pad_t, pad_b = 56, 16, 28, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    paths: list[str] = []
    legend_items: list[str] = []
    lx = pad_l
    for label, vals in series_map.items():
        if not vals:
            continue
        color = colors.get(label, "#38bdf8")
        n = max(1, len(vals) - 1)
        pts = []
        # Downsample visually if very long (> 400 pts) for crisp lightweight SVG
        stride = max(1, len(vals) // 400)
        for i in range(0, len(vals), stride):
            x = pad_l + (i / n) * plot_w
            y = pad_t + (1.0 - (vals[i] - ymin) / (ymax - ymin)) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        if (len(vals) - 1) % stride != 0:
            x = pad_l + plot_w
            y = pad_t + (1.0 - (vals[-1] - ymin) / (ymax - ymin)) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")

        paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.1" points="{" ".join(pts)}" />')
        legend_items.append(
            f'<rect x="{lx}" y="8" width="10" height="10" rx="2" fill="{color}" />'
            f'<text x="{lx + 15}" y="17" fill="#cbd5e1" font-size="11">{html.escape(label)}</text>'
        )
        lx += 135

    zero_line = ""
    if ymin < 0 < ymax:
        zy = pad_t + (1.0 - (0.0 - ymin) / (ymax - ymin)) * plot_h
        zero_line = (
            f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{pad_l + plot_w}" y2="{zy:.1f}" '
            f'stroke="#475569" stroke-dasharray="4 4" stroke-width="1" />'
        )

    return f"""
    <div class="card">
      <div class="chart-title">{html.escape(title)}</div>
      <svg viewBox="0 0 {width} {height}" width="100%" height="{height}">
        <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0f172a"/>
        {"".join(legend_items)}
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>
        <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155"/>
        {zero_line}
        <text x="6" y="{pad_t + 10}" fill="#94a3b8" font-size="10">{ymax:.1f}</text>
        <text x="6" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10">{ymin:.1f}</text>
        {"".join(paths)}
      </svg>
    </div>
    """


def generate_html_report(summary: BenchmarkSummary, output_path: Path) -> Path:
    """Write a complete self-contained HTML telemetry report to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        "AdversarialMM": "#22d3ee",
        "VanillaAS": "#a78bfa",
        "NaiveSymmetric": "#f87171",
        "VPIN": "#fbbf24",
        "Toxicity": "#fb7185",
    }

    # Pick representative toxic_snipers & flash_crash results (first seed) for charts
    by_scenario: dict[str, SimulationResult] = {}
    for res in summary.results:
        by_scenario.setdefault(res.scenario.name, res)

    lb_rows = []
    for agent_id, row in sorted(
        summary.leaderboard.items(),
        key=lambda kv: kv[1]["mean_pnl_ticks"],
        reverse=True,
    ):
        badge = ' <span class="badge">OUR AGENT</span>' if agent_id == "AdversarialMM" else ""
        lb_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(agent_id)}</strong>{badge}</td>"
            f"<td>{row['mean_pnl_ticks']:,.2f}</td>"
            f"<td>{row['mean_sharpe']:.3f}</td>"
            f"<td>{row['mean_max_dd_ticks']:,.2f}</td>"
            f"<td>{row['mean_inv_rms']:.2f}</td>"
            f"<td>{row['mean_markout_5']:+.3f}</td>"
            f"<td>{row['p99_latency_us']:.1f} &mu;s</td>"
            f"<td>{int(row['total_violations'])}</td>"
            f"</tr>"
        )

    scenario_cards = []
    for name, res in by_scenario.items():
        eq_map = {aid: tr.equity_ticks for aid, tr in res.traces.items()}
        inv_map = {aid: [float(x) for x in tr.inventory] for aid, tr in res.traces.items()}
        tox_tr = res.traces.get("AdversarialMM")
        tox_svg = ""
        if tox_tr is not None:
            tox_svg = _polyline_svg(
                {"VPIN": tox_tr.vpin, "Toxicity": tox_tr.toxicity},
                colors,
                f"{name} — VPIN & Composite Toxicity Signal",
            )
        scenario_cards.append(
            f"<section class='scenario'>"
            f"<h2>Scenario: {html.escape(name)} "
            f"<span class='sub'>(seed={res.seed}, trades={res.total_trades})</span></h2>"
            f"<p class='desc'>{html.escape(res.scenario.description)}</p>"
            f"<div class='grid'>"
            f"{_polyline_svg(eq_map, colors, f'{name} — Cumulative Equity (ticks)')}"
            f"{_polyline_svg(inv_map, colors, f'{name} — Inventory Trajectory (lots)')}"
            f"{tox_svg}"
            f"</div></section>"
        )

    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    adv_lb = summary.leaderboard["AdversarialMM"]
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Yubi Challenge — Adversarial Market-Making Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #020617; color: #e2e8f0; margin: 0; padding: 28px; }}
  .container {{ max-width: 1320px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 22px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
           gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px;
          padding: 14px 16px; }}
  .kpi .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase;
                 letter-spacing: .04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 6px; color: #22d3ee; }}
  table {{ width: 100%; border-collapse: collapse; background: #0f172a;
           border: 1px solid #1e293b; border-radius: 10px; overflow: hidden;
           margin-bottom: 26px; }}
  th, td {{ padding: 11px 14px; text-align: right; border-bottom: 1px solid #1e293b;
            font-size: 13px; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #1e293b; color: #cbd5e1; font-weight: 600; }}
  .badge {{ background: #0891b2; color: #fff; font-size: 10px; padding: 2px 6px;
            border-radius: 4px; margin-left: 6px; }}
  .scenario {{ margin-top: 28px; }}
  .scenario h2 {{ margin: 0 0 4px; font-size: 18px; color: #f1f5f9; }}
  .sub {{ font-size: 13px; color: #94a3b8; font-weight: 400; }}
  .desc {{ color: #94a3b8; margin: 0 0 12px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; }}
  .chart-title {{ font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px; }}
</style>
</head>
<body>
<div class="container">
  <h1>Adversarial Market-Making Agent — Telemetry &amp; Tournament Report</h1>
  <div class="meta">Yubi Engineering Campus Challenge (Problem 3) &bull;
    Generated {now_str} &bull; Sim Wall Time: {summary.total_wall_time_sec:.2f}s</div>
  <div class="kpis">
    <div class="kpi"><div class="label">Episodes Evaluated</div>
      <div class="val">{len(summary.results)}</div></div>
    <div class="kpi"><div class="label">Invariant Violations</div>
      <div class="val">{summary.total_invariant_violations}</div></div>
    <div class="kpi"><div class="label">AdversarialMM Mean PnL</div>
      <div class="val">{adv_lb["mean_pnl_ticks"]:,.2f} tks</div></div>
    <div class="kpi"><div class="label">AdversarialMM Mean Sharpe</div>
      <div class="val">{adv_lb["mean_sharpe"]:.3f}</div></div>
    <div class="kpi"><div class="label">Worst p99 Tick Latency</div>
      <div class="val">{adv_lb["p99_latency_us"]:.1f} &mu;s</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Agent</th><th>Mean PnL (ticks)</th><th>Mean Sharpe</th><th>Mean Max DD</th>
        <th>Inv RMS</th><th>5-Tick Markout</th><th>Max p99 Latency</th><th>Violations</th>
      </tr>
    </thead>
    <tbody>
      {"".join(lb_rows)}
    </tbody>
  </table>
  {"".join(scenario_cards)}
</div>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
