"""Unit and edge-case tests for the L3 LimitOrderBook and MatchingEngine."""

from adversarial_mm.core.types import BPS_SCALE, OrderType, Side, STPMode
from adversarial_mm.engine.order_book import LimitOrderBook


def test_fifo_price_time_priority_and_partial_fill() -> None:
    book = LimitOrderBook(maker_fee_bps=-1, taker_fee_bps=2)
    r1 = book.submit_order(agent_id="m1", client_order_id="1", side=Side.SELL, price_ticks=100, qty=5)
    r2 = book.submit_order(agent_id="m2", client_order_id="2", side=Side.SELL, price_ticks=100, qty=5)
    assert r1.accepted and r2.accepted

    taker = book.submit_order(agent_id="t1", client_order_id="3", side=Side.BUY, price_ticks=100, qty=7)
    assert len(taker.fills) == 2
    assert taker.fills[0].maker_agent_id == "m1"
    assert taker.fills[0].qty == 5
    assert taker.fills[1].maker_agent_id == "m2"
    assert taker.fills[1].qty == 2
    assert book.best_ask == 100
    assert book.snapshot().ask_size == 3


def test_idempotency_blocks_duplicate_client_order_id() -> None:
    book = LimitOrderBook()
    first = book.submit_order(agent_id="mm", client_order_id="dup_1", side=Side.BUY, price_ticks=99, qty=4)
    dup = book.submit_order(agent_id="mm", client_order_id="dup_1", side=Side.BUY, price_ticks=99, qty=4)
    assert first.accepted is True
    assert dup.accepted is False
    assert dup.reject_reason == "DUPLICATE_CLIENT_ORDER_ID"
    assert book.snapshot().bid_size == 4


def test_self_trade_prevention_cancel_resting_and_incoming() -> None:
    book = LimitOrderBook(stp_mode=STPMode.CANCEL_RESTING)
    r1 = book.submit_order(agent_id="mm", client_order_id="a1", side=Side.SELL, price_ticks=101, qty=5)
    r2 = book.submit_order(agent_id="mm", client_order_id="b1", side=Side.BUY, price_ticks=101, qty=3)
    assert len(r2.fills) == 0
    assert r2.stp_cancelled_ids == (r1.order_id,)
    assert book.best_ask is None
    assert book.best_bid == 101

    book2 = LimitOrderBook(stp_mode=STPMode.CANCEL_INCOMING)
    book2.submit_order(agent_id="mm", client_order_id="a1", side=Side.SELL, price_ticks=101, qty=5)
    r3 = book2.submit_order(agent_id="mm", client_order_id="b1", side=Side.BUY, price_ticks=101, qty=3)
    assert len(r3.fills) == 0
    assert r3.remaining_resting_qty == 0
    assert book2.best_ask == 101
    assert book2.best_bid is None


def test_cancel_and_ioc_market_and_exact_ledger_conservation() -> None:
    book = LimitOrderBook(maker_fee_bps=-1, taker_fee_bps=2)
    b1 = book.submit_order(agent_id="m1", client_order_id="1", side=Side.BUY, price_ticks=98, qty=5)
    b2 = book.submit_order(agent_id="m1", client_order_id="2", side=Side.BUY, price_ticks=99, qty=4)
    assert book.cancel_order(b2.order_id) is True
    assert book.cancel_order(b2.order_id) is False
    assert book.best_bid == 98

    ioc = book.submit_order(
        agent_id="t1",
        client_order_id="3",
        side=Side.SELL,
        price_ticks=98,
        qty=10,
        order_type=OrderType.IOC,
    )
    assert len(ioc.fills) == 1
    assert ioc.fills[0].qty == 5
    assert ioc.remaining_resting_qty == 0
    assert book.best_bid is None
    assert b1.accepted

    # Zero-sum conservation across accounts + fees
    total_inv = sum(a.inventory for a in book.accounts.values())
    total_cash_plus_fees = sum(a.cash_micro + a.total_fees_micro for a in book.accounts.values())
    assert total_inv == 0
    assert total_cash_plus_fees == 0
    assert book.get_account("m1").total_fees_micro == -1 * 98 * 5
    assert book.get_account("t1").total_fees_micro == 2 * 98 * 5
    assert BPS_SCALE == 10_000
