"""Out-of-sample adversarial simulation and tournament resilience tests."""

from adversarial_mm.bench.runner import run_benchmark_suite
from adversarial_mm.sim.scenarios import default_scenarios
from adversarial_mm.sim.simulator import MarketSimulator


def test_adversarial_mm_outperforms_naive_across_toxic_and_crash_regimes() -> None:
    """Out-of-sample multi-seed verification across toxic and crash regimes."""
    scenarios = {k: default_scenarios()[k] for k in ("toxic_snipers", "flash_crash", "volatility_regime_shift")}
    summary = run_benchmark_suite(seeds=(42, 101, 777), scenarios=scenarios)
    adv = summary.leaderboard["AdversarialMM"]
    naive = summary.leaderboard["NaiveSymmetric"]

    assert summary.total_invariant_violations == 0
    assert adv["mean_pnl_ticks"] > 0.0
    assert adv["mean_sharpe"] > naive["mean_sharpe"]
    assert adv["mean_max_dd_ticks"] < naive["mean_max_dd_ticks"]
    assert adv["mean_inv_rms"] < naive["mean_inv_rms"]
    assert adv["p99_latency_us"] < 2_000.0


def test_flash_crash_maintains_zero_invariant_violations_and_bounded_inventory() -> None:
    cfg = default_scenarios()["flash_crash"]
    res = MarketSimulator(cfg, seed=999).run(head_to_head=True)

    adv = res.metrics["AdversarialMM"]
    assert adv.invariant_violations == 0
    assert adv.max_abs_inventory <= cfg.max_inventory
    assert adv.latency_p99_us < 2_000.0
