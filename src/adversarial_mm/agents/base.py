"""Strategy protocol and pluggable VenueAdapter interface.

Separating strategy logic from exchange transport allows the exact same
AdversarialMarketMaker to execute in the local deterministic L3 simulator,
batch evaluation harness, or a live external tournament gateway.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from adversarial_mm.core.types import (
    AccountState,
    BookSnapshot,
    Fill,
    OrderResult,
    OrderType,
    QuoteIntent,
    Side,
)
from adversarial_mm.engine.order_book import LimitOrderBook
from adversarial_mm.engine.risk_firewall import RiskFirewall


class MarketMakerStrategy(ABC):
    """Abstract interface for any market-making agent."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def on_trade(self, price_ticks: int, qty: int, taker_side: Side) -> None:
        """Observe a public market trade."""

    @abstractmethod
    def on_fill(self, fill: Fill) -> None:
        """Observe an execution involving this agent."""

    @abstractmethod
    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step: int,
    ) -> QuoteIntent:
        """Compute desired bid/ask quotes given current market state and account."""


@dataclass(slots=True)
class LocalLOBAdapter:
    """Exchange execution adapter wiring a strategy through RiskFirewall to LimitOrderBook."""

    book: LimitOrderBook
    firewall: RiskFirewall
    _client_seq: int = 0

    def _next_client_id(self, agent_id: str) -> str:
        self._client_seq += 1
        return f"{agent_id}_q_{self._client_seq}"

    def sync_quotes(
        self,
        strategy: MarketMakerStrategy,
        snapshot: BookSnapshot,
        step: int,
        timestamp_ns: int,
    ) -> tuple[QuoteIntent, list[OrderResult]]:
        """Evaluate strategy, pass through RiskFirewall, and cancel/replace on LOB."""
        account = self.book.get_account(strategy.agent_id)
        mark = snapshot.mid_ticks or float(snapshot.last_trade_price or 10_000)

        raw_intent = strategy.quote(snapshot, account, step)
        safe_intent = self.firewall.sanitize_quote(
            agent_id=strategy.agent_id,
            intent=raw_intent,
            account=account,
            mark_price_ticks=mark,
        )

        # Cancel stale resting orders for clean quote synchronization
        self.book.cancel_all(strategy.agent_id)
        results: list[OrderResult] = []

        # If drawdown kill-switch latched while holding inventory, actively flatten risk
        if safe_intent.reason in ("kill_switch_drawdown", "kill_switch_latched") and account.inventory != 0:
            flatten_side = Side.SELL if account.inventory > 0 else Side.BUY
            res = self.book.submit_order(
                agent_id=strategy.agent_id,
                client_order_id=self._next_client_id(strategy.agent_id),
                side=flatten_side,
                price_ticks=0,
                qty=abs(account.inventory),
                order_type=OrderType.MARKET,
                timestamp_ns=timestamp_ns,
            )
            results.append(res)
            return safe_intent, results

        if safe_intent.bid_price is not None and safe_intent.bid_qty > 0:
            res = self.book.submit_order(
                agent_id=strategy.agent_id,
                client_order_id=self._next_client_id(strategy.agent_id),
                side=Side.BUY,
                price_ticks=safe_intent.bid_price,
                qty=safe_intent.bid_qty,
                order_type=OrderType.LIMIT,
                timestamp_ns=timestamp_ns,
            )
            results.append(res)

        if safe_intent.ask_price is not None and safe_intent.ask_qty > 0:
            res = self.book.submit_order(
                agent_id=strategy.agent_id,
                client_order_id=self._next_client_id(strategy.agent_id),
                side=Side.SELL,
                price_ticks=safe_intent.ask_price,
                qty=safe_intent.ask_qty,
                order_type=OrderType.LIMIT,
                timestamp_ns=timestamp_ns,
            )
            results.append(res)

        return safe_intent, results
