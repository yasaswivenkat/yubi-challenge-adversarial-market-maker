"""Sensitivity surface sweeps and component ablation benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, replace

from adversarial_mm.agents.strategies import (
    AdversarialMarketMaker,
    AdversarialMMConfig,
    NaiveSymmetricMM,
    VanillaAvellanedaStoikovMM,
)
from adversarial_mm.sim.scenarios import ScenarioConfig, default_scenarios
from adversarial_mm.sim.simulator import AgentMetrics, MarketSimulator


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """Single cell in a 2D adversarial stress & risk-aversion sensitivity grid."""

    sniper_prob: float
    gamma: float
    pnl_ticks: float
    sharpe_ratio: float
    max_drawdown_ticks: float
    markout_5_ticks: float


def run_sensitivity_sweep(
    base_scenario: ScenarioConfig | None = None,
    sniper_probs: tuple[float, ...] = (0.10, 0.25, 0.45, 0.65),
    gammas: tuple[float, ...] = (0.04, 0.08, 0.12, 0.16),
    seed: int = 42,
    steps: int = 800,
) -> list[SweepPoint]:
    """Evaluate AdversarialMarketMaker across a 2D grid of toxicity vs risk aversion."""
    cfg_base = replace(base_scenario or default_scenarios()["toxic_snipers"], steps=steps)
    points: list[SweepPoint] = []

    for sp in sniper_probs:
        cfg = replace(cfg_base, sniper_prob=sp)
        for gm in gammas:
            mm = AdversarialMarketMaker(
                agent_id="AdversarialMM",
                config=AdversarialMMConfig(
                    base_qty=5,
                    max_inventory=cfg.max_inventory,
                    gamma=gm,
                    initial_mid_ticks=float(cfg.initial_price_ticks),
                ),
            )
            res = MarketSimulator(cfg, seed=seed).run(strategies=[mm], head_to_head=False)
            m = res.metrics["AdversarialMM"]
            points.append(
                SweepPoint(
                    sniper_prob=sp,
                    gamma=gm,
                    pnl_ticks=m.total_pnl_ticks,
                    sharpe_ratio=m.sharpe_ratio,
                    max_drawdown_ticks=m.max_drawdown_ticks,
                    markout_5_ticks=m.avg_markout_5_ticks,
                )
            )
    return points


def run_ablation_study(
    scenario: ScenarioConfig | None = None,
    seed: int = 42,
) -> list[AgentMetrics]:
    """Evaluate each strategy variant independently on the exact same adversarial flow."""
    cfg = scenario or default_scenarios()["toxic_snipers"]
    init_mid = float(cfg.initial_price_ticks)
    variants = [
        AdversarialMarketMaker(
            agent_id="Full_AdversarialMM",
            config=AdversarialMMConfig(
                max_inventory=cfg.max_inventory,
                initial_mid_ticks=init_mid,
            ),
        ),
        AdversarialMarketMaker(
            agent_id="No_FlowDefense_MM",
            config=AdversarialMMConfig(
                max_inventory=cfg.max_inventory,
                vpin_spread_gain=0.0,
                flow_spread_gain=0.0,
                jump_spread_gain=0.0,
                toxic_fade_threshold=1.01,
                initial_mid_ticks=init_mid,
            ),
        ),
        AdversarialMarketMaker(
            agent_id="No_Markout_MM",
            config=AdversarialMMConfig(
                max_inventory=cfg.max_inventory,
                markout_spread_gain=0.0,
                initial_mid_ticks=init_mid,
            ),
        ),
        VanillaAvellanedaStoikovMM(
            agent_id="VanillaAS",
            max_inventory=cfg.max_inventory,
            initial_mid_ticks=init_mid,
        ),
        NaiveSymmetricMM(
            agent_id="NaiveSymmetric",
            max_inventory=cfg.max_inventory,
            initial_mid_ticks=init_mid,
        ),
    ]
    results: list[AgentMetrics] = []
    for strat in variants:
        res = MarketSimulator(cfg, seed=seed).run(strategies=[strat], head_to_head=False)
        results.append(res.metrics[strat.agent_id])
    return sorted(results, key=lambda x: x.sharpe_ratio, reverse=True)
