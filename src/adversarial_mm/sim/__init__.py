"""Adversarial market simulation scenarios and tournament runner."""

from adversarial_mm.sim.scenarios import ScenarioConfig, default_scenarios
from adversarial_mm.sim.simulator import (
    AgentMetrics,
    AgentTrace,
    MarketSimulator,
    SimulationResult,
    build_default_competitors,
)

__all__ = [
    "AgentMetrics",
    "AgentTrace",
    "MarketSimulator",
    "ScenarioConfig",
    "SimulationResult",
    "build_default_competitors",
    "default_scenarios",
]
