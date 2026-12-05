"""Property-based and deterministic invariant verification tests."""

from hypothesis import given, settings
from hypothesis import strategies as st

from adversarial_mm.core.types import AccountState, OrderType, QuoteIntent, Side
from adversarial_mm.engine.order_book import LimitOrderBook
from adversarial_mm.engine.risk_firewall import RiskFirewall, RiskLimits
from adversarial_mm.sim.scenarios import default_scenarios
from adversarial_mm.sim.simulator import MarketSimulator


@given(
    actions=st.lists(
        st.tuples(
            st.sampled_from(["a1", "a2", "a3"]),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(min_value=90, max_value=110),
            st.integers(min_value=1, max_value=15),
            st.sampled_from([OrderType.LIMIT, OrderType.IOC, OrderType.MARKET]),
        ),
        min_size=10,
        max_size=120,
    )
)
@settings(max_examples=40, deadline=None)
def test_exchange_conservation_and_uncrossed_book_invariant(actions) -> None:
    """For ANY arbitrary sequence of orders, book stays uncrossed and cash/inventory conserve."""
    book = LimitOrderBook(maker_fee_bps=-1, taker_fee_bps=2)
    for idx, (agent, side, price, qty, otype) in enumerate(actions):
        book.submit_order(
            agent_id=agent,
            client_order_id=f"c_{idx}",
            side=side,
            price_ticks=price if otype is not OrderType.MARKET else 0,
            qty=qty,
            order_type=otype,
            timestamp_ns=idx,
        )
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask

    assert sum(a.inventory for a in book.accounts.values()) == 0
    assert sum(a.cash_micro + a.total_fees_micro for a in book.accounts.values()) == 0


@given(
    inventory=st.integers(min_value=-60, max_value=60),
    bid_p=st.integers(min_value=-5, max_value=10_010),
    ask_p=st.integers(min_value=-5, max_value=10_010),
    bid_q=st.integers(min_value=0, max_value=40),
    ask_q=st.integers(min_value=0, max_value=40),
)
@settings(max_examples=100, deadline=None)
def test_risk_firewall_enforces_inventory_and_spread_invariants(
    inventory: int, bid_p: int, ask_p: int, bid_q: int, ask_q: int
) -> None:
    """Firewall never allows crossed quotes or quotes that could breach max_inventory."""
    max_inv = 25
    fw = RiskFirewall(RiskLimits(max_inventory=max_inv, max_order_qty=10, min_spread_ticks=1))
    acct = AccountState(agent_id="mm", inventory=inventory)
    raw = QuoteIntent(bid_price=bid_p, bid_qty=bid_q, ask_price=ask_p, ask_qty=ask_q)
    safe = fw.sanitize_quote(agent_id="mm", intent=raw, account=acct, mark_price_ticks=10_000.0)

    if safe.bid_price is not None and safe.ask_price is not None:
        assert safe.bid_price < safe.ask_price
    if safe.bid_price is not None:
        assert safe.bid_price > 0
        assert inventory + safe.bid_qty <= max_inv
    if safe.ask_price is not None:
        assert safe.ask_price > 0
        assert inventory - safe.ask_qty >= -max_inv


def test_kill_switch_latches_on_drawdown_breach() -> None:
    fw = RiskFirewall(RiskLimits(max_inventory=50, max_drawdown_ticks=100))
    acct = AccountState(agent_id="mm", cash_micro=0, inventory=0)

    # Set initial peak at 0
    ok = fw.sanitize_quote(
        agent_id="mm",
        intent=QuoteIntent(9999, 5, 10001, 5),
        account=acct,
        mark_price_ticks=10_000.0,
    )
    assert ok.bid_price is not None

    # Simulate realized loss > 100 ticks
    acct.cash_micro = -150 * 10_000
    tripped = fw.sanitize_quote(
        agent_id="mm",
        intent=QuoteIntent(9999, 5, 10001, 5),
        account=acct,
        mark_price_ticks=10_000.0,
    )
    assert tripped.bid_price is None and tripped.ask_price is None
    assert fw.is_killed("mm") is True

    # Even if cash recovers without reset, kill switch stays latched
    acct.cash_micro = 500 * 10_000
    latched = fw.sanitize_quote(
        agent_id="mm",
        intent=QuoteIntent(9999, 5, 10001, 5),
        account=acct,
        mark_price_ticks=10_000.0,
    )
    assert latched.bid_price is None and latched.ask_price is None


def test_simulation_is_bit_exact_deterministic() -> None:
    cfg = default_scenarios()["toxic_snipers"]
    res1 = MarketSimulator(cfg, seed=123).run(head_to_head=True)
    res2 = MarketSimulator(cfg, seed=123).run(head_to_head=True)
    assert res1.mid_prices == res2.mid_prices
    assert res1.total_trades == res2.total_trades
    for agent_id in res1.metrics:
        m1 = res1.metrics[agent_id]
        m2 = res2.metrics[agent_id]
        assert m1.total_pnl_ticks == m2.total_pnl_ticks
        assert m1.sharpe_ratio == m2.sharpe_ratio
        assert m1.fill_count == m2.fill_count
        assert m1.final_inventory == m2.final_inventory
        assert m1.avg_markout_5_ticks == m2.avg_markout_5_ticks
