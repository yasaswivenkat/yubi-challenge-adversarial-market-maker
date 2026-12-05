"""Parameterized market regime and adversarial scenario definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for a multi-agent adversarial market-making simulation."""

    name: str
    description: str
    steps: int = 1_500
    initial_price_ticks: int = 10_000
    base_vol_ticks: float = 2.2
    jump_prob: float = 0.015
    jump_scale_ticks: float = 14.0
    noise_arrival_rate: float = 2.4
    sniper_prob: float = 0.28
    sniper_edge_ticks: float = 2.0
    momentum_burst_prob: float = 0.06
    spoof_prob: float = 0.12
    flash_crash_step: int | None = None
    flash_crash_drop_ticks: int = 0
    vol_shift_step: int | None = None
    vol_shift_mult: float = 1.0
    maker_fee_bps: int = -1
    taker_fee_bps: int = 2
    max_inventory: int = 50
    max_drawdown_ticks: int = 2_500


def default_scenarios() -> dict[str, ScenarioConfig]:
    """Return the standard suite of out-of-sample adversarial evaluation scenarios."""
    return {
        "balanced_flow": ScenarioConfig(
            name="balanced_flow",
            description="Standard two-sided uninformed flow with light informed presence.",
            steps=1_500,
            base_vol_ticks=2.0,
            jump_prob=0.008,
            jump_scale_ticks=8.0,
            sniper_prob=0.12,
            momentum_burst_prob=0.02,
            spoof_prob=0.05,
        ),
        "toxic_snipers": ScenarioConfig(
            name="toxic_snipers",
            description="High-toxicity regime dominated by informed snipers & momentum sweeps.",
            steps=1_500,
            base_vol_ticks=2.8,
            jump_prob=0.032,
            jump_scale_ticks=15.0,
            noise_arrival_rate=2.0,
            sniper_prob=0.48,
            sniper_edge_ticks=1.5,
            momentum_burst_prob=0.14,
            spoof_prob=0.18,
        ),
        "flash_crash": ScenarioConfig(
            name="flash_crash",
            description="Sudden -160 tick liquidity crash followed by turbulent recovery.",
            steps=1_500,
            base_vol_ticks=2.4,
            jump_prob=0.02,
            jump_scale_ticks=14.0,
            sniper_prob=0.38,
            momentum_burst_prob=0.10,
            spoof_prob=0.12,
            flash_crash_step=550,
            flash_crash_drop_ticks=160,
        ),
        "volatility_regime_shift": ScenarioConfig(
            name="volatility_regime_shift",
            description="3.5x volatility regime shift mid-episode with clustering sweeps.",
            steps=1_500,
            base_vol_ticks=1.8,
            jump_prob=0.02,
            jump_scale_ticks=12.0,
            sniper_prob=0.35,
            momentum_burst_prob=0.10,
            spoof_prob=0.15,
            vol_shift_step=600,
            vol_shift_mult=3.5,
        ),
    }
