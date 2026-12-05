"""Tests for microstructure signals and toxic-flow defense behavior."""

from adversarial_mm.agents.strategies import AdversarialMarketMaker, AdversarialMMConfig
from adversarial_mm.core.types import AccountState, BookLevel, BookSnapshot, Fill, Side
from adversarial_mm.signals.microstructure import MicrostructureTracker


def _make_snapshot(bid: int, ask: int, bid_sz: int = 10, ask_sz: int = 10) -> BookSnapshot:
    return BookSnapshot(
        timestamp_ns=1_000,
        best_bid=bid,
        best_ask=ask,
        bid_size=bid_sz,
        ask_size=ask_sz,
        bid_levels=(BookLevel(bid, bid_sz, 1),),
        ask_levels=(BookLevel(ask, ask_sz, 1),),
        last_trade_price=bid,
        last_trade_qty=1,
        last_trade_side=Side.BUY,
    )


def test_vpin_and_signed_flow_spike_on_one_sided_sweep() -> None:
    tracker = MicrostructureTracker(bucket_volume=20, vpin_window=4)
    for _ in range(5):
        tracker.on_trade(price_ticks=10_000, qty=20, taker_side=Side.SELL)
    sig = tracker.update(_make_snapshot(9_998, 10_002), fallback_price=10_000.0)
    assert 0.9 <= sig.vpin <= 1.0
    assert sig.signed_flow < -0.7
    assert -1.0 <= sig.obi <= 1.0


def test_adverse_sell_flow_widens_bid_more_than_ask_and_can_fade() -> None:
    mm = AdversarialMarketMaker(
        agent_id="mm",
        config=AdversarialMMConfig(base_qty=6, toxic_fade_threshold=0.55),
    )
    acct = AccountState(agent_id="mm", inventory=0)

    # Warm up balanced baseline
    snap = _make_snapshot(9_998, 10_002)
    mm.quote(snap, acct, 0)

    # Inject heavy informed sell sweep + adverse maker buy fill markout
    for _ in range(4):
        mm.on_trade(9_998, 25, Side.SELL)
    mm.on_fill(
        Fill(
            trade_id=1,
            taker_order_id=1,
            maker_order_id=2,
            taker_agent_id="sniper",
            maker_agent_id="mm",
            taker_side=Side.SELL,
            price_ticks=9_998,
            qty=5,
            taker_fee_bps=2,
            maker_fee_bps=-1,
            timestamp_ns=2_000,
        )
    )
    # Price drops after fill -> triggers toxic bid protection / fade
    for step in range(1, 8):
        snap_down = _make_snapshot(9_985 - step, 9_989 - step)
        intent = mm.quote(snap_down, acct, step)

    assert mm.last_signal is not None
    assert mm.last_signal.vpin > 0.6
    # Either bid is faded completely or skewed defensively below fair value
    assert intent.bid_price is None or (
        intent.ask_price is not None
        and (mm.last_signal.fair_price_ticks - intent.bid_price)
        > (intent.ask_price - mm.last_signal.fair_price_ticks)
    )
