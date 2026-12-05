"""Interactive Streamlit Command Center for Adversarial Market-Making Telemetry.

Launch with:
    uv run streamlit run src/adversarial_mm/ui/app.py
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from adversarial_mm.agents.gateway import TournamentGateway
from adversarial_mm.agents.strategies import (
    AdversarialMarketMaker,
    AdversarialMMConfig,
    NaiveSymmetricMM,
    VanillaAvellanedaStoikovMM,
)
from adversarial_mm.bench.runner import run_benchmark_suite
from adversarial_mm.bench.sweep import run_ablation_study, run_sensitivity_sweep
from adversarial_mm.engine.risk_firewall import RiskLimits
from adversarial_mm.sim.scenarios import ScenarioConfig, default_scenarios
from adversarial_mm.sim.simulator import MarketSimulator, SimulationResult

st.set_page_config(
    page_title="Adversarial Market-Making Command Center — Yubi Challenge",
    page_icon=":material/candlestick_chart:",
    layout="wide",
)


@st.cache_data(show_spinner="Running adversarial market simulation...")
def _run_cached_sim(
    scenario_dict: dict,
    seed: int,
    head_to_head: bool,
    base_qty: int,
    gamma: float,
    vpin_gain: float,
    flow_gain: float,
    fade_thresh: float,
) -> tuple[SimulationResult, pd.DataFrame, pd.DataFrame]:
    cfg = ScenarioConfig(**scenario_dict)
    strategies = [
        AdversarialMarketMaker(
            agent_id="AdversarialMM",
            config=AdversarialMMConfig(
                base_qty=base_qty,
                max_inventory=cfg.max_inventory,
                gamma=gamma,
                vpin_spread_gain=vpin_gain,
                flow_spread_gain=flow_gain,
                toxic_fade_threshold=fade_thresh,
                initial_mid_ticks=float(cfg.initial_price_ticks),
            ),
        ),
        VanillaAvellanedaStoikovMM(
            agent_id="VanillaAS",
            base_qty=base_qty,
            max_inventory=cfg.max_inventory,
            gamma=gamma,
            initial_mid_ticks=float(cfg.initial_price_ticks),
        ),
        NaiveSymmetricMM(
            agent_id="NaiveSymmetric",
            half_spread_ticks=2,
            base_qty=base_qty,
            max_inventory=cfg.max_inventory,
            initial_mid_ticks=float(cfg.initial_price_ticks),
        ),
    ]
    sim = MarketSimulator(scenario=cfg, seed=seed)
    res = sim.run(strategies=strategies, head_to_head=head_to_head)

    # Build wide DataFrames for fast Arrow-backed ECharts rendering
    eq_data: dict[str, list] = {"step": list(range(cfg.steps))}
    inv_data: dict[str, list] = {"step": list(range(cfg.steps))}
    for aid, tr in res.traces.items():
        eq_data[aid] = [round(x, 2) for x in tr.equity_ticks]
        inv_data[aid] = tr.inventory
    eq_df = pd.DataFrame(eq_data)
    inv_df = pd.DataFrame(inv_data)
    return res, eq_df, inv_df


@st.cache_data(show_spinner="Running multi-seed out-of-sample tournament...")
def _run_cached_tournament(seeds: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    summary = run_benchmark_suite(seeds=seeds)
    lb_rows = []
    for agent_id, row in sorted(summary.leaderboard.items(), key=lambda kv: kv[1]["mean_pnl_ticks"], reverse=True):
        lb_rows.append(
            {
                "Agent": agent_id,
                "Mean PnL (ticks)": row["mean_pnl_ticks"],
                "Mean Sharpe": row["mean_sharpe"],
                "Mean Max DD": row["mean_max_dd_ticks"],
                "Inventory RMS": row["mean_inv_rms"],
                "5-Tick Markout": row["mean_markout_5"],
                "Max p99 Latency (us)": row["p99_latency_us"],
                "Violations": int(row["total_violations"]),
            }
        )
    ep_rows = []
    for r in summary.results:
        for aid, m in r.metrics.items():
            ep_rows.append(
                {
                    "Scenario": r.scenario.name,
                    "Seed": r.seed,
                    "Agent": aid,
                    "PnL (ticks)": m.total_pnl_ticks,
                    "Sharpe": m.sharpe_ratio,
                    "Max DD": m.max_drawdown_ticks,
                    "Inv RMS": m.inventory_rms,
                    "Maker Ratio": m.maker_fill_ratio,
                    "Markout-5": m.avg_markout_5_ticks,
                }
            )
    return (
        pd.DataFrame(lb_rows),
        pd.DataFrame(ep_rows),
        summary.total_invariant_violations,
        summary.total_wall_time_sec,
    )


@st.cache_data(show_spinner="Running component ablation study...")
def _run_cached_ablation(scenario_dict: dict, seed: int) -> pd.DataFrame:
    cfg = ScenarioConfig(**scenario_dict)
    rows = run_ablation_study(scenario=cfg, seed=seed)
    return pd.DataFrame(
        [
            {
                "Variant": m.agent_id,
                "PnL (ticks)": m.total_pnl_ticks,
                "Sharpe": m.sharpe_ratio,
                "Max DD": m.max_drawdown_ticks,
                "Inv RMS": m.inventory_rms,
                "5-Tick Markout": m.avg_markout_5_ticks,
            }
            for m in rows
        ]
    )


@st.cache_data(show_spinner="Computing 2D adversarial sensitivity surface...")
def _run_cached_sweep(scenario_dict: dict, seed: int) -> pd.DataFrame:
    cfg = ScenarioConfig(**scenario_dict)
    pts = run_sensitivity_sweep(base_scenario=cfg, seed=seed, steps=700)
    return pd.DataFrame(
        [
            {
                "sniper_prob": f"{p.sniper_prob:.2f}",
                "gamma": f"{p.gamma:.2f}",
                "Sharpe": p.sharpe_ratio,
                "PnL": p.pnl_ticks,
            }
            for p in pts
        ]
    )


def _echarts_multiline(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    y_title: str,
    alt_text: str,
    mark_step: int | None = None,
    height: int = 340,
) -> None:
    series = [
        {
            "type": "line",
            "name": col,
            "showSymbol": False,
            "smooth": False,
            "encode": {"x": x_col, "y": col},
        }
        for col in y_cols
    ]
    if mark_step is not None and series:
        series[0]["markLine"] = {
            "symbol": "none",
            "data": [{"xAxis": mark_step, "name": "Regime event"}],
        }
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": df},
            "grid": {"left": 54, "right": 20, "top": 42, "bottom": 58},
            "xAxis": {"type": "value", "name": "Step", "min": "dataMin", "max": "dataMax"},
            "yAxis": {"type": "value", "name": y_title},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}],
            "series": series,
        },
        height=height,
        alt=alt_text,
    )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
scenarios = default_scenarios()
with st.sidebar:
    st.markdown("### :material/tune: Simulation controls")
    preset_name = st.selectbox(
        "Market regime preset",
        options=list(scenarios.keys()),
        index=1,
        key="preset_name",
    )
    base_cfg = scenarios[preset_name]

    seed = int(st.number_input("Random seed", min_value=1, max_value=999_999, value=42, step=1))
    mode = st.segmented_control(
        "Execution mode",
        options=["Head-to-head", "Standalone"],
        default="Head-to-head",
        required=True,
        key="exec_mode",
    )
    head_to_head = mode == "Head-to-head"

    st.divider()
    st.markdown("### :material/warning: Adversarial stress knobs")
    steps = st.slider("Simulation steps", 400, 2500, int(base_cfg.steps), step=100)
    sniper_prob = st.slider("Informed sniper arrival prob", 0.0, 0.85, float(base_cfg.sniper_prob), 0.05)
    jump_prob = st.slider("Fundamental jump prob", 0.0, 0.10, float(base_cfg.jump_prob), 0.005)
    base_vol = st.slider("Base volatility (ticks)", 0.5, 6.0, float(base_cfg.base_vol_ticks), 0.2)
    momentum_prob = st.slider("Momentum burst prob", 0.0, 0.30, float(base_cfg.momentum_burst_prob), 0.02)
    spoof_prob = st.slider("Spoofing / layering prob", 0.0, 0.40, float(base_cfg.spoof_prob), 0.02)

    st.divider()
    st.markdown("### :material/shield: Agent & risk limits")
    max_inv = st.slider("Hard max inventory (Q_max)", 10, 100, int(base_cfg.max_inventory), 5)
    max_dd = st.slider("Kill-switch drawdown (ticks)", 500, 6000, int(base_cfg.max_drawdown_ticks), 250)
    base_qty = st.slider("Base quote size (lots)", 1, 12, 5, 1)
    gamma = st.slider("Inventory risk aversion (gamma)", 0.01, 0.20, 0.08, 0.01)
    vpin_gain = st.slider("VPIN spread defense gain", 0.0, 4.0, 1.6, 0.2)
    flow_gain = st.slider("Signed-flow asymmetry gain", 0.0, 4.0, 1.4, 0.2)
    fade_thresh = st.slider("Toxic quote-fade VPIN threshold", 0.40, 0.90, 0.58, 0.02)


active_cfg = ScenarioConfig(
    name=base_cfg.name,
    description=base_cfg.description,
    steps=steps,
    initial_price_ticks=base_cfg.initial_price_ticks,
    base_vol_ticks=base_vol,
    jump_prob=jump_prob,
    jump_scale_ticks=base_cfg.jump_scale_ticks,
    noise_arrival_rate=base_cfg.noise_arrival_rate,
    sniper_prob=sniper_prob,
    sniper_edge_ticks=base_cfg.sniper_edge_ticks,
    momentum_burst_prob=momentum_prob,
    spoof_prob=spoof_prob,
    flash_crash_step=base_cfg.flash_crash_step if steps > 600 else None,
    flash_crash_drop_ticks=base_cfg.flash_crash_drop_ticks,
    vol_shift_step=base_cfg.vol_shift_step if steps > 650 else None,
    vol_shift_mult=base_cfg.vol_shift_mult,
    maker_fee_bps=base_cfg.maker_fee_bps,
    taker_fee_bps=base_cfg.taker_fee_bps,
    max_inventory=max_inv,
    max_drawdown_ticks=max_dd,
)

res, eq_df, inv_df = _run_cached_sim(
    asdict(active_cfg),
    seed,
    head_to_head,
    base_qty,
    gamma,
    vpin_gain,
    flow_gain,
    fade_thresh,
)

# ---------------------------------------------------------------------------
# Header & Top KPI Strip
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title(
            "Adversarial Market-Making Command Center",
            anchor=False,
        )
        st.caption(
            f"Yubi Engineering Campus Challenge (Problem 3) • Regime: {active_cfg.name} "
            f"({active_cfg.description}) • Seed {seed} • Sim wall time: {res.wall_time_sec:.2f}s"
        )
    st.badge("Risk firewall active", color="green", icon=":material/verified_user:")

adv_m = res.metrics["AdversarialMM"]
adv_tr = res.traces["AdversarialMM"]
naive_m = res.metrics.get("NaiveSymmetric")
vas_m = res.metrics.get("VanillaAS")

# Downsample sparkline cleanly to 40 points
stride = max(1, len(adv_tr.equity_ticks) // 40)
eq_spark = [round(x, 1) for x in adv_tr.equity_ticks[::stride]]
tox_spark = [round(x, 3) for x in adv_tr.toxicity[::stride]]

with st.grid(5, gap="medium"):
    pnl_delta = (
        f"{adv_m.total_pnl_ticks - naive_m.total_pnl_ticks:+.1f} vs Naive"
        if naive_m is not None
        else f"{adv_m.fill_count} fills"
    )
    st.metric(
        "AdversarialMM PnL :green[:material/verified:]",
        f"{adv_m.total_pnl_ticks:,.1f} tks",
        delta=pnl_delta,
        chart_data=eq_spark,
        chart_type="area",
        border=True,
        height="stretch",
        help="Exact fixed-point mark-to-market equity in integer ticks (zero float drift).",
    )
    sharpe_delta = (
        f"{adv_m.sharpe_ratio - vas_m.sharpe_ratio:+.2f} vs VanillaAS"
        if vas_m is not None
        else f"Sortino {adv_m.sortino_ratio:.2f}"
    )
    st.metric(
        "Sharpe ratio",
        f"{adv_m.sharpe_ratio:.3f}",
        delta=sharpe_delta,
        border=True,
        height="stretch",
        help="Per-episode annualized step Sharpe ratio.",
    )
    st.metric(
        "5-tick markout alpha",
        f"{adv_m.avg_markout_5_ticks:+.3f} tks",
        delta=f"Maker {adv_m.maker_fill_ratio:.1%}",
        chart_data=tox_spark,
        chart_type="line",
        border=True,
        height="stretch",
        help="Average post-fill mid-price markout 5 ticks after execution.",
    )
    st.metric(
        "p99 decision latency",
        f"{adv_m.latency_p99_us:.1f} us",
        delta=f"p50 {adv_m.latency_p50_us:.1f} us",
        delta_color="off",
        border=True,
        height="stretch",
        help="Microsecond latency per quote evaluation and RiskFirewall sanitization.",
    )
    total_v = sum(m.invariant_violations for m in res.metrics.values())
    st.metric(
        "Invariant violations",
        str(total_v),
        delta="All safety bounds held" if total_v == 0 else "BREACH DETECTED",
        delta_color="normal" if total_v == 0 else "inverse",
        border=True,
        height="stretch",
        help="Count of inventory bound or crossed-quote breaches across all steps.",
    )

# ---------------------------------------------------------------------------
# View Switcher (segmented control prevents computing hidden tab charts)
# ---------------------------------------------------------------------------
view = st.segmented_control(
    "Workspace view",
    options=[
        ":material/show_chart: Execution & PnL",
        ":material/shield: Toxicity defense",
        ":material/emoji_events: Tournament leaderboard",
        ":material/science: Stress & ablation lab",
        ":material/manage_search: Step & book replay",
        ":material/architecture: Architecture & export",
    ],
    default=":material/show_chart: Execution & PnL",
    required=True,
    key="active_view",
)

event_step = active_cfg.flash_crash_step or active_cfg.vol_shift_step

if view == ":material/show_chart: Execution & PnL":
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Cumulative mark-to-market equity (ticks)**")
            st.caption("Head-to-head PnL comparison with synchronized zoom.")
            _echarts_multiline(
                eq_df,
                "step",
                list(res.traces.keys()),
                "Equity (ticks)",
                alt_text="Cumulative mark-to-market equity trajectories across competing market makers",
                mark_step=event_step,
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Inventory trajectory & hard bounds**")
            st.caption(f"Risk firewall hard ceiling enforced at +/-{active_cfg.max_inventory} lots.")
            _echarts_multiline(
                inv_df,
                "step",
                list(res.traces.keys()),
                "Inventory (lots)",
                alt_text="Agent inventory levels over time bounded within max inventory limits",
                mark_step=event_step,
            )

    with st.container(border=True):
        st.markdown("**Episode performance breakdown**")
        summary_rows = [
            {
                "Agent": m.agent_id,
                "PnL (ticks)": m.total_pnl_ticks,
                "Sharpe": m.sharpe_ratio,
                "Sortino": m.sortino_ratio,
                "Max Drawdown": m.max_drawdown_ticks,
                "Inv RMS": m.inventory_rms,
                "Max |Inv|": m.max_abs_inventory,
                "Fills": m.fill_count,
                "Maker Ratio": round(m.maker_fill_ratio * 100, 1),
                "5-Tick Markout": m.avg_markout_5_ticks,
                "p99 Latency (us)": m.latency_p99_us,
                "Violations": m.invariant_violations,
            }
            for m in res.metrics.values()
        ]
        st.dataframe(
            pd.DataFrame(summary_rows),
            hide_index=True,
            width="stretch",
            alt="Summary performance metrics for all agents in the active simulation episode",
        )

elif view == ":material/shield: Toxicity defense":
    tox_df = pd.DataFrame(
        {
            "step": adv_tr.steps,
            "VPIN": [round(x, 4) for x in adv_tr.vpin],
            "Composite Toxicity": [round(x, 4) for x in adv_tr.toxicity],
            "Signed Flow": [round(x, 4) for x in adv_tr.signed_flow],
            "Quoted Spread": [float(s) if s is not None else np.nan for s in adv_tr.spread_quote],
            "EWMA Sigma": [round(x, 3) for x in adv_tr.sigma_ticks],
        }
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**VPIN & composite toxicity evolution**")
            st.caption("Real-time volume-bucketed probability of informed trading.")
            _echarts_multiline(
                tox_df,
                "step",
                ["VPIN", "Composite Toxicity"],
                "Score",
                alt_text="VPIN and composite order-flow toxicity score over simulation steps",
                mark_step=event_step,
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Adaptive quoted spread vs EWMA volatility**")
            st.caption("Spread widens asymmetrically during toxic bursts and returns to touch in calm flow.")
            _echarts_multiline(
                tox_df.dropna(subset=["Quoted Spread"]),
                "step",
                ["Quoted Spread", "EWMA Sigma"],
                "Ticks",
                alt_text="Adaptive quoted bid-ask spread and EWMA volatility ticks over time",
                mark_step=event_step,
            )

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown("**Quote regime & defense actions**")
            reason_counts = pd.Series(adv_tr.reasons).value_counts().reset_index()
            reason_counts.columns = ["Action", "Steps"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": reason_counts},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Steps"},
                    "series": [{"type": "bar", "encode": {"x": "Action", "y": "Steps"}}],
                },
                height=260,
                alt="Count of decision steps by quoting and defense action",
            )
    with c4:
        with st.container(border=True):
            st.markdown("**Pre-trade risk firewall audit**")
            fw = res.firewall_stats
            audit_df = pd.DataFrame(
                [
                    {"Check": "Total quotes checked", "Count": fw.quotes_checked},
                    {"Check": "Crossed quotes repaired", "Count": fw.crossed_quotes_repaired},
                    {"Check": "Inventory clamps applied", "Count": fw.inventory_clamps},
                    {"Check": "Kill-switch trips", "Count": fw.kill_switch_trips},
                ]
            )
            st.dataframe(
                audit_df,
                hide_index=True,
                width="stretch",
                alt="Pre-trade risk firewall audit intervention counters",
            )

elif view == ":material/emoji_events: Tournament leaderboard":
    with st.container(border=True):
        st.markdown("**Out-of-sample multi-seed cross-validation**")
        selected_seeds = st.pills(
            "Evaluation seeds",
            options=[42, 101, 2026, 777, 999],
            default=[42, 101, 2026],
            selection_mode="multi",
            key="tourney_seeds",
        )
        if not selected_seeds:
            st.warning("Select at least one seed to run the tournament.", title="No seeds selected")
        else:
            lb_df, ep_df, tot_viol, wall_s = _run_cached_tournament(tuple(sorted(selected_seeds)))
            st.caption(
                f"Evaluated {len(selected_seeds) * 4} head-to-head episodes across 4 regimes "
                f"in {wall_s:.2f}s • Total invariant violations: {tot_viol}"
            )
            st.dataframe(
                lb_df,
                hide_index=True,
                width="stretch",
                alt="Multi-seed out-of-sample tournament leaderboard comparing all agents",
            )

            c1, c2 = st.columns(2)
            with c1:
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": lb_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "Ticks"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Mean PnL (ticks)",
                                "encode": {"x": "Agent", "y": "Mean PnL (ticks)"},
                            },
                            {"type": "bar", "name": "Mean Max DD", "encode": {"x": "Agent", "y": "Mean Max DD"}},
                        ],
                    },
                    height=300,
                    alt="Comparison of mean PnL and mean max drawdown across competing agents",
                )
            with c2:
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": lb_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [
                            {"type": "bar", "name": "Mean Sharpe", "encode": {"x": "Agent", "y": "Mean Sharpe"}},
                            {
                                "type": "bar",
                                "name": "Inventory RMS",
                                "encode": {"x": "Agent", "y": "Inventory RMS"},
                            },
                        ],
                    },
                    height=300,
                    alt="Comparison of Sharpe ratio and inventory RMS across competing agents",
                )

            with st.expander("Full per-episode matrix", expanded=False):
                st.dataframe(
                    ep_df,
                    hide_index=True,
                    width="stretch",
                    alt="Complete per-scenario and per-seed benchmark table",
                )

elif view == ":material/science: Stress & ablation lab":
    abl_df = _run_cached_ablation(asdict(active_cfg), seed)
    sw_df = _run_cached_sweep(asdict(active_cfg), seed)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Component ablation study**")
            st.caption("Isolates the contribution of flow defense and markout feedback.")
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": abl_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                    "yAxis": {"type": "value", "name": "Sharpe / Markout"},
                    "series": [
                        {"type": "bar", "name": "Sharpe", "encode": {"x": "Variant", "y": "Sharpe"}},
                        {
                            "type": "bar",
                            "name": "5-Tick Markout",
                            "encode": {"x": "Variant", "y": "5-Tick Markout"},
                        },
                    ],
                },
                height=310,
                alt="Ablation comparison of Sharpe ratio and 5-tick markout across strategy variants",
            )
    with c2:
        with st.container(border=True):
            st.markdown("**2D adversarial sensitivity heatmap (Sharpe)**")
            st.caption("Sharpe resilience across sniper arrival rate (x) vs risk aversion gamma (y).")
            sp_vals = sorted(sw_df["sniper_prob"].unique().tolist())
            gm_vals = sorted(sw_df["gamma"].unique().tolist())
            heat_pts = [
                [sp_vals.index(r["sniper_prob"]), gm_vals.index(r["gamma"]), round(r["Sharpe"], 2)]
                for _, r in sw_df.iterrows()
            ]
            st.echarts_chart(
                {
                    "tooltip": {"position": "top"},
                    "grid": {"left": 60, "right": 30, "top": 25, "bottom": 60},
                    "xAxis": {"type": "category", "data": sp_vals, "name": "Sniper Prob"},
                    "yAxis": {"type": "category", "data": gm_vals, "name": "Gamma"},
                    "visualMap": {
                        "min": -2.0,
                        "max": 4.0,
                        "calculable": True,
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 0,
                    },
                    "series": [
                        {
                            "type": "heatmap",
                            "name": "Sharpe",
                            "data": heat_pts,
                            "label": {"show": True},
                        }
                    ],
                },
                height=310,
                alt="Heatmap of Sharpe ratio across sniper arrival probability and gamma risk aversion",
            )

    with st.container(border=True):
        st.markdown("**Ablation metrics table**")
        st.dataframe(
            abl_df,
            hide_index=True,
            width="stretch",
            alt="Full ablation benchmark metrics table across all five strategy variants",
        )

elif view == ":material/manage_search: Step & book replay":
    with st.container(border=True):
        t = st.slider(
            "Inspect simulation step t",
            0,
            len(res.mid_prices) - 1,
            min(550, len(res.mid_prices) - 1),
        )
        with st.grid(4, gap="small"):
            st.metric("Latent fair value", f"{res.fundamentals[t]:.2f}", border=True)
            st.metric("Book mid price", f"{res.mid_prices[t]:.2f}", border=True)
            st.metric("Book touch (bid / ask)", f"{res.best_bids[t]} / {res.best_asks[t]}", border=True)
            st.metric("AdversarialMM VPIN", f"{adv_tr.vpin[t]:.3f}", border=True)

        snap_t = res.book_snapshots[t]
        ladder_rows: list[dict] = []
        for lvl in reversed(snap_t.bid_levels):
            ladder_rows.append(
                {
                    "Price": str(lvl.price_ticks),
                    "Bid Qty": lvl.total_qty,
                    "Ask Qty": 0,
                    "Orders": lvl.order_count,
                }
            )
        for lvl in snap_t.ask_levels:
            ladder_rows.append(
                {
                    "Price": str(lvl.price_ticks),
                    "Bid Qty": 0,
                    "Ask Qty": lvl.total_qty,
                    "Orders": lvl.order_count,
                }
            )
        ladder_df = pd.DataFrame(ladder_rows)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**L2 order book depth ladder at step t**")
            if not ladder_df.empty:
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": ladder_df},
                        "xAxis": {"type": "category", "name": "Price (ticks)"},
                        "yAxis": {"type": "value", "name": "Size (lots)"},
                        "series": [
                            {"type": "bar", "name": "Bid Qty", "encode": {"x": "Price", "y": "Bid Qty"}},
                            {"type": "bar", "name": "Ask Qty", "encode": {"x": "Price", "y": "Ask Qty"}},
                        ],
                    },
                    height=260,
                    alt="L2 bid and ask depth ladder across price levels at the selected step",
                )
        with c2:
            st.markdown("**Top-of-book depth table**")
            st.dataframe(
                ladder_df,
                hide_index=True,
                height=260,
                width="stretch",
                alt="Bid and ask depth table at the selected step",
            )

        replay_rows = []
        for aid, tr in res.traces.items():
            replay_rows.append(
                {
                    "Agent": aid,
                    "Bid Quote": tr.bid_quote[t],
                    "Ask Quote": tr.ask_quote[t],
                    "Spread": tr.spread_quote[t],
                    "Inventory": tr.inventory[t],
                    "Equity (ticks)": round(tr.equity_ticks[t], 2),
                    "Action Reason": tr.reasons[t],
                    "Latency (us)": round(tr.latencies_us[t], 2),
                }
            )
        st.dataframe(
            pd.DataFrame(replay_rows),
            hide_index=True,
            width="stretch",
            alt="Quote, inventory, equity, and latency snapshot at the selected step",
        )

else:
    c1, c2 = st.columns([3, 2])
    with c1:
        with st.container(border=True):
            st.markdown("**System architecture & execution pipeline**")
            st.mermaid_chart(
                """flowchart LR
    LOB["L3 FIFO Order Book (int ticks)"] --> SIG["Microstructure & Toxicity (VPIN / EWMA / Markout)"]
    SIG --> MM["AdversarialMarketMaker (AS Skew + Asymmetric Defense)"]
    MM --> FW["Pre-Trade RiskFirewall (|q| <= Q_max, bid < ask, Kill-Switch)"]
    FW -->|"Post-Only Quotes"| LOB
    ADV["Adversarial Flow (Snipers / Sweepers / Spoofers / Noise)"] -->|"IOC & Market"| LOB""",
                alt="Architecture diagram from L3 order book through microstructure signals and risk firewall",
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Export episode telemetry**")
            export_obj = {
                "scenario": asdict(active_cfg),
                "seed": seed,
                "metrics": {k: asdict(v) for k, v in res.metrics.items()},
                "firewall_stats": asdict(res.firewall_stats),
            }
            st.download_button(
                "Download episode JSON",
                data=json.dumps(export_obj, indent=2),
                file_name=f"episode_{active_cfg.name}_seed{seed}.json",
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )
            st.download_button(
                "Download equity & inventory CSV",
                data=eq_df.join(inv_df.drop(columns=["step"]), suffixes=("", "_inv")).to_csv(index=False),
                file_name=f"trace_{active_cfg.name}_seed{seed}.csv",
                mime="text/csv",
                icon=":material/table_view:",
                width="stretch",
            )

    with st.container(border=True):
        st.markdown("**External tournament JSONL gateway simulator**")
        st.caption("Test the pluggable TournamentGateway against raw serialized book/trade/fill JSONL feeds.")
        default_jsonl = "\n".join(
            [
                '{"type":"book","timestamp_ns":1000,"bids":[[9999,10]],"asks":[[10001,10]]}',
                '{"type":"trade","timestamp_ns":2000,"price_ticks":9999,"qty":25,"side":"SELL"}',
                '{"type":"fill","timestamp_ns":3000,"price_ticks":9999,"qty":5,"taker_side":"SELL","is_maker":true}',
                '{"type":"book","timestamp_ns":4000,"bids":[[9995,8]],"asks":[[9998,12]]}',
            ]
        )
        raw_feed = st.text_area("JSONL feed events", value=default_jsonl, height=120, key="jsonl_feed")
        gw = TournamentGateway(
            AdversarialMarketMaker(agent_id="GatewayMM"),
            limits=RiskLimits(max_inventory=active_cfg.max_inventory),
        )
        try:
            gw_out = gw.process_jsonl(raw_feed.splitlines())
            st.dataframe(
                pd.DataFrame(gw_out),
                hide_index=True,
                width="stretch",
                alt="Sanitized quote decisions emitted by TournamentGateway for the JSONL stream",
            )
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            st.error(f"Invalid JSONL event: {exc}", title="Gateway parse error")
