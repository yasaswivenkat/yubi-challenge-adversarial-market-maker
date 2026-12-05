"""Tests for the external JSONL TournamentGateway and ablation/sensitivity sweeps."""

from adversarial_mm.agents.gateway import TournamentGateway
from adversarial_mm.agents.strategies import AdversarialMarketMaker
from adversarial_mm.bench.sweep import run_ablation_study, run_sensitivity_sweep
from adversarial_mm.engine.risk_firewall import RiskLimits


def test_tournament_gateway_processes_jsonl_and_enforces_risk_bounds() -> None:
    gw = TournamentGateway(
        strategy=AdversarialMarketMaker(agent_id="gw_mm"),
        limits=RiskLimits(max_inventory=5, max_order_qty=5),
    )
    # Intentionally pass unsorted bids/asks to verify automatic level sorting
    lines = [
        '{"type":"book","timestamp_ns":100,"bids":[[9995,20],[9999,10]],"asks":[[10005,20],[10001,10]]}',
        '{"type":"fill","timestamp_ns":200,"price_ticks":9999,"qty":5,"taker_side":"SELL","is_maker":true}',
        '{"type":"trade","timestamp_ns":300,"price_ticks":9999,"qty":30,"side":"SELL"}',
        '{"type":"book","timestamp_ns":400,"bids":[[9997,8]],"asks":[[9999,8]]}',
    ]
    outputs = gw.process_jsonl(lines)
    assert len(outputs) == 2
    assert outputs[0]["bid_price"] < outputs[0]["ask_price"]
    # At max_inventory=5 long, bid must be blocked by RiskFirewall
    assert outputs[1]["inventory"] == 5
    assert outputs[1]["bid_price"] is None
    assert outputs[1]["bid_qty"] == 0
    assert outputs[1]["unwind_qty"] == 0


def test_tournament_gateway_emits_unwind_on_kill_switch_drawdown() -> None:
    gw = TournamentGateway(
        strategy=AdversarialMarketMaker(agent_id="gw_kill"),
        limits=RiskLimits(max_inventory=20, max_drawdown_ticks=50),
    )
    lines = [
        '{"type":"book","timestamp_ns":100,"bids":[[10000,10]],"asks":[[10002,10]]}',
        '{"type":"fill","timestamp_ns":200,"price_ticks":10000,"qty":5,"taker_side":"SELL","is_maker":true}',
        '{"type":"book","timestamp_ns":300,"bids":[[9970,10]],"asks":[[9972,10]]}',
    ]
    outputs = gw.process_jsonl(lines)
    assert outputs[-1]["reason"] == "kill_switch_drawdown"
    assert outputs[-1]["bid_price"] is None and outputs[-1]["ask_price"] is None
    assert outputs[-1]["unwind_side"] == "SELL"
    assert outputs[-1]["unwind_qty"] == 5


def test_ablation_and_sensitivity_sweep_cross_verified() -> None:
    ablation = run_ablation_study(seed=42)
    by_id = {m.agent_id: m for m in ablation}
    assert len(ablation) == 5
    assert all(m.invariant_violations == 0 for m in ablation)
    assert by_id["Full_AdversarialMM"].sharpe_ratio > by_id["VanillaAS"].sharpe_ratio
    assert by_id["Full_AdversarialMM"].sharpe_ratio > by_id["NaiveSymmetric"].sharpe_ratio
    assert by_id["Full_AdversarialMM"].max_drawdown_ticks < by_id["No_Markout_MM"].max_drawdown_ticks

    sweep = run_sensitivity_sweep(
        sniper_probs=(0.20, 0.50),
        gammas=(0.06, 0.12),
        seed=42,
        steps=400,
    )
    assert len(sweep) == 4
    assert all(p.pnl_ticks > 0 for p in sweep)
