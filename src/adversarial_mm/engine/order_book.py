"""Deterministic L3 Price-Time Priority Limit Order Book and Matching Engine.

Features:
- Exact integer tick pricing and lot quantities.
- O(1) order cancellation via doubly-linked FIFO queues per price level.
- Self-Trade Prevention (STP) preventing an agent from matching its own quotes.
- Client-order-id idempotency guaranteeing zero double-fills.
- Atomic account ledger updates with exact integer cash/position conservation.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from adversarial_mm.core.types import (
    AccountState,
    BookLevel,
    BookSnapshot,
    Fill,
    Order,
    OrderResult,
    OrderType,
    Side,
    STPMode,
)


@dataclass(slots=True)
class PriceLevel:
    """FIFO doubly-linked queue of active orders at a single price tick."""

    price_ticks: int
    head: Order | None = None
    tail: Order | None = None
    total_qty: int = 0
    order_count: int = 0

    def append(self, order: Order) -> None:
        order.prev = self.tail
        order.next = None
        if self.tail is not None:
            self.tail.next = order
        else:
            self.head = order
        self.tail = order
        self.total_qty += order.remaining_qty
        self.order_count += 1

    def remove(self, order: Order) -> None:
        if order.prev is not None:
            order.prev.next = order.next
        else:
            self.head = order.next
        if order.next is not None:
            order.next.prev = order.prev
        else:
            self.tail = order.prev
        order.prev = None
        order.next = None
        order.active = False
        self.total_qty -= order.remaining_qty
        self.order_count -= 1


@dataclass(slots=True)
class LimitOrderBook:
    """Deterministic single-instrument L3 Limit Order Book with matching engine."""

    maker_fee_bps: int = -1  # -1 bps maker rebate by default
    taker_fee_bps: int = 2  # +2 bps taker fee by default
    stp_mode: STPMode = STPMode.CANCEL_RESTING

    _bids: dict[int, PriceLevel] = field(default_factory=dict)
    _asks: dict[int, PriceLevel] = field(default_factory=dict)
    _bid_prices: list[int] = field(default_factory=list)  # sorted ascending; best is [-1]
    _ask_prices: list[int] = field(default_factory=list)  # sorted ascending; best is [0]

    _orders: dict[int, Order] = field(default_factory=dict)
    _agent_orders: dict[str, set[int]] = field(default_factory=dict)
    _seen_client_ids: set[tuple[str, str]] = field(default_factory=set)
    _accounts: dict[str, AccountState] = field(default_factory=dict)

    _next_order_id: int = 1
    _next_trade_id: int = 1
    _last_trade_price: int | None = None
    _last_trade_qty: int = 0
    _last_trade_side: Side | None = None
    _timestamp_ns: int = 0

    def get_account(self, agent_id: str) -> AccountState:
        """Return existing participant account or initialize a zero-balance account."""
        acct = self._accounts.get(agent_id)
        if acct is None:
            acct = AccountState(agent_id=agent_id)
            self._accounts[agent_id] = acct
        return acct

    @property
    def accounts(self) -> dict[str, AccountState]:
        return self._accounts

    @property
    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def open_exposure(self, agent_id: str) -> tuple[int, int]:
        """Return (open_bid_qty, open_ask_qty) currently resting on book for agent."""
        open_bid = 0
        open_ask = 0
        for oid in self._agent_orders.get(agent_id, ()):
            order = self._orders.get(oid)
            if order is not None and order.active:
                if order.side is Side.BUY:
                    open_bid += order.remaining_qty
                else:
                    open_ask += order.remaining_qty
        return open_bid, open_ask

    def active_orders_for(self, agent_id: str) -> list[Order]:
        """Return active resting orders owned by `agent_id`."""
        result: list[Order] = []
        for oid in self._agent_orders.get(agent_id, ()):
            order = self._orders.get(oid)
            if order is not None and order.active:
                result.append(order)
        return result

    def submit_order(
        self,
        *,
        agent_id: str,
        client_order_id: str,
        side: Side,
        price_ticks: int,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        timestamp_ns: int | None = None,
    ) -> OrderResult:
        """Validate, match, and optionally rest an order with strict invariants."""
        ts = self._timestamp_ns if timestamp_ns is None else timestamp_ns
        if ts > self._timestamp_ns:
            self._timestamp_ns = ts

        # Validation checks
        if qty <= 0:
            return OrderResult(0, client_order_id, False, "NON_POSITIVE_QTY", (), 0)
        if order_type is not OrderType.MARKET and price_ticks <= 0:
            return OrderResult(0, client_order_id, False, "NON_POSITIVE_PRICE", (), 0)

        dedup_key = (agent_id, client_order_id)
        if dedup_key in self._seen_client_ids:
            return OrderResult(0, client_order_id, False, "DUPLICATE_CLIENT_ORDER_ID", (), 0)
        self._seen_client_ids.add(dedup_key)

        self.get_account(agent_id)
        order_id = self._next_order_id
        self._next_order_id += 1

        incoming = Order(
            order_id=order_id,
            client_order_id=client_order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=price_ticks,
            qty=qty,
            remaining_qty=qty,
            order_type=order_type,
            timestamp_ns=ts,
        )

        fills: list[Fill] = []
        stp_cancelled: list[int] = []
        self._match_order(incoming, fills, stp_cancelled, ts)

        resting_qty = 0
        if incoming.remaining_qty > 0 and order_type is OrderType.LIMIT and incoming.active:
            self._rest_order(incoming)
            resting_qty = incoming.remaining_qty

        return OrderResult(
            order_id=order_id,
            client_order_id=client_order_id,
            accepted=True,
            reject_reason=None,
            fills=tuple(fills),
            remaining_resting_qty=resting_qty,
            stp_cancelled_ids=tuple(stp_cancelled),
        )

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order in O(1) time. Returns True if removed."""
        order = self._orders.pop(order_id, None)
        if order is None or not order.active:
            return False

        levels = self._bids if order.side is Side.BUY else self._asks
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices
        level = levels.get(order.price_ticks)
        if level is not None:
            level.remove(order)
            if level.order_count == 0:
                del levels[order.price_ticks]
                idx = bisect.bisect_left(prices, order.price_ticks)
                if idx < len(prices) and prices[idx] == order.price_ticks:
                    prices.pop(idx)

        agent_set = self._agent_orders.get(order.agent_id)
        if agent_set is not None:
            agent_set.discard(order_id)
        return True

    def cancel_all(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to `agent_id`."""
        ids = list(self._agent_orders.get(agent_id, ()))
        cancelled = 0
        for oid in ids:
            if self.cancel_order(oid):
                cancelled += 1
        return cancelled

    def snapshot(self, depth: int = 5) -> BookSnapshot:
        """Return an immutable L2 order book snapshot up to `depth` levels per side."""
        bid_levels: list[BookLevel] = []
        for price in reversed(self._bid_prices[-depth:]):
            lvl = self._bids[price]
            bid_levels.append(BookLevel(price, lvl.total_qty, lvl.order_count))

        ask_levels: list[BookLevel] = []
        for price in self._ask_prices[:depth]:
            lvl = self._asks[price]
            ask_levels.append(BookLevel(price, lvl.total_qty, lvl.order_count))

        b_bid = self.best_bid
        b_ask = self.best_ask
        return BookSnapshot(
            timestamp_ns=self._timestamp_ns,
            best_bid=b_bid,
            best_ask=b_ask,
            bid_size=self._bids[b_bid].total_qty if b_bid is not None else 0,
            ask_size=self._asks[b_ask].total_qty if b_ask is not None else 0,
            bid_levels=tuple(bid_levels),
            ask_levels=tuple(ask_levels),
            last_trade_price=self._last_trade_price,
            last_trade_qty=self._last_trade_qty,
            last_trade_side=self._last_trade_side,
        )

    def _match_order(
        self,
        incoming: Order,
        fills: list[Fill],
        stp_cancelled: list[int],
        ts: int,
    ) -> None:
        opp_levels = self._asks if incoming.side is Side.BUY else self._bids
        opp_prices = self._ask_prices if incoming.side is Side.BUY else self._bid_prices

        while incoming.remaining_qty > 0 and opp_prices:
            best_price = opp_prices[0] if incoming.side is Side.BUY else opp_prices[-1]
            if incoming.order_type is not OrderType.MARKET:
                if incoming.side is Side.BUY and best_price > incoming.price_ticks:
                    break
                if incoming.side is Side.SELL and best_price < incoming.price_ticks:
                    break

            level = opp_levels[best_price]
            while incoming.remaining_qty > 0 and level.head is not None:
                resting = level.head
                if resting.agent_id == incoming.agent_id:
                    if self.stp_mode is STPMode.CANCEL_RESTING:
                        stp_cancelled.append(resting.order_id)
                        self.cancel_order(resting.order_id)
                        continue
                    incoming.active = False
                    incoming.remaining_qty = 0
                    return

                exec_qty = min(incoming.remaining_qty, resting.remaining_qty)
                trade_id = self._next_trade_id
                self._next_trade_id += 1

                fill = Fill(
                    trade_id=trade_id,
                    taker_order_id=incoming.order_id,
                    maker_order_id=resting.order_id,
                    taker_agent_id=incoming.agent_id,
                    maker_agent_id=resting.agent_id,
                    taker_side=incoming.side,
                    price_ticks=best_price,
                    qty=exec_qty,
                    taker_fee_bps=self.taker_fee_bps,
                    maker_fee_bps=self.maker_fee_bps,
                    timestamp_ns=ts,
                )
                fills.append(fill)

                incoming.remaining_qty -= exec_qty
                resting.remaining_qty -= exec_qty
                level.total_qty -= exec_qty

                # Atomic ledger updates
                self.get_account(incoming.agent_id).apply_fill(fill, is_maker=False)
                self.get_account(resting.agent_id).apply_fill(fill, is_maker=True)

                self._last_trade_price = best_price
                self._last_trade_qty = exec_qty
                self._last_trade_side = incoming.side

                if resting.remaining_qty == 0:
                    # Unlink depleted resting order
                    self._remove_depleted_head(level, resting, opp_levels, opp_prices)

            if level.order_count == 0 and best_price in opp_levels:
                del opp_levels[best_price]
                idx = bisect.bisect_left(opp_prices, best_price)
                if idx < len(opp_prices) and opp_prices[idx] == best_price:
                    opp_prices.pop(idx)

    def _remove_depleted_head(
        self,
        level: PriceLevel,
        resting: Order,
        levels: dict[int, PriceLevel],
        prices: list[int],
    ) -> None:
        # remaining_qty is already 0, so temporarily adjust level.remove math
        level.head = resting.next
        if level.head is not None:
            level.head.prev = None
        else:
            level.tail = None
        resting.prev = None
        resting.next = None
        resting.active = False
        level.order_count -= 1

        self._orders.pop(resting.order_id, None)
        agent_set = self._agent_orders.get(resting.agent_id)
        if agent_set is not None:
            agent_set.discard(resting.order_id)

        if level.order_count == 0:
            del levels[resting.price_ticks]
            idx = bisect.bisect_left(prices, resting.price_ticks)
            if idx < len(prices) and prices[idx] == resting.price_ticks:
                prices.pop(idx)

    def _rest_order(self, order: Order) -> None:
        levels = self._bids if order.side is Side.BUY else self._asks
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices

        level = levels.get(order.price_ticks)
        if level is None:
            level = PriceLevel(price_ticks=order.price_ticks)
            levels[order.price_ticks] = level
            bisect.insort(prices, order.price_ticks)

        level.append(order)
        self._orders[order.order_id] = order
        self._agent_orders.setdefault(order.agent_id, set()).add(order.order_id)
