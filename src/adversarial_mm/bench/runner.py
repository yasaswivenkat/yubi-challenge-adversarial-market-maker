"""Multi-scenario, multi-seed out-of-sample benchmark and leaderboard aggregator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adversarial_mm.sim.scenarios import ScenarioConfig, default_scenarios
from adversarial_mm.sim.simulator import AgentMetrics, MarketSimulator, SimulationResult


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Aggregated out-of-sample evaluation across scenarios and seeds."""

    results: list[SimulationResult]
    leaderboard: dict[str, dict[str, float]]
    total_wall_time_sec: float
    total_invariant_violations: int


def run_benchmark_suite(
    seeds: tuple[int, ...] = (42, 101, 2026),
    scenarios: dict[str, ScenarioConfig] | None = None,
) -> BenchmarkSummary:
    """Execute head-to-head simulations across all scenarios and seeds."""
    scenario_map = scenarios or default_scenarios()
    results: list[SimulationResult] = []
    agg: dict[str, list[AgentMetrics]] = {}
    total_violations = 0
    total_wall = 0.0

    for cfg in scenario_map.values():
        for seed in seeds:
            sim = MarketSimulator(scenario=cfg, seed=seed)
            res = sim.run(head_to_head=True)
            results.append(res)
            total_wall += res.wall_time_sec
            for agent_id, m in res.metrics.items():
                agg.setdefault(agent_id, []).append(m)
                total_violations += m.invariant_violations

    leaderboard: dict[str, dict[str, float]] = {}
    for agent_id, items in agg.items():
        leaderboard[agent_id] = {
            "mean_pnl_ticks": round(float(np.mean([x.total_pnl_ticks for x in items])), 2),
            "mean_sharpe": round(float(np.mean([x.sharpe_ratio for x in items])), 3),
            "mean_max_dd_ticks": round(float(np.mean([x.max_drawdown_ticks for x in items])), 2),
            "mean_inv_rms": round(float(np.mean([x.inventory_rms for x in items])), 2),
            "mean_markout_5": round(float(np.mean([x.avg_markout_5_ticks for x in items])), 3),
            "p99_latency_us": round(float(np.max([x.latency_p99_us for x in items])), 2),
            "total_violations": float(sum(x.invariant_violations for x in items)),
        }

    return BenchmarkSummary(
        results=results,
        leaderboard=leaderboard,
        total_wall_time_sec=round(total_wall, 3),
        total_invariant_violations=total_violations,
    )
