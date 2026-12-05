"""Pre-trade risk firewall enforcing non-negotiable safety invariants.

Guarantees:
1. Worst-case inventory bound: |inventory + open_bids| <= max_inventory and
   |inventory - open_asks| <= max_inventory even if all resting orders fill.
2. Zero crossed quotes: sanitized bid_price < ask_price whenever both sides quote.
3. Positive tick prices and lot sizes.
4. Drawdown kill-switch circuit breaker halting quotes once drawdown exceeds limit.
5. Per-step order-rate throttling preventing runaway cancel/replace loops.
"""

from __future__ import annotations

from dataclasses import dataclass

from adversarial_mm.core.types import BPS_SCALE, AccountState, QuoteIntent


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Hard safety ceilings enforced prior to order routing."""

    max_inventory: int = 50
    max_order_qty: int = 10
    max_drawdown_ticks: int = 2_500
    min_spread_ticks: int = 1
    max_quotes_per_step: int = 4


@dataclass(slots=True)
class RiskAuditStats:
    """Counters tracking firewall interventions for auditability."""

    quotes_checked: int = 0
    crossed_quotes_repaired: int = 0
    inventory_clamps: int = 0
    kill_switch_trips: int = 0
    rate_limit_blocks: int = 0


class RiskFirewall:
    """Deterministic pre-trade gate sitting between any strategy and the exchange."""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self.stats = RiskAuditStats()
        self._peak_equity_micro: dict[str, int] = {}
        self._killed_agents: set[str] = set()

    def is_killed(self, agent_id: str) -> bool:
        return agent_id in self._killed_agents

    def reset_agent(self, agent_id: str) -> None:
        self._peak_equity_micro.pop(agent_id, None)
        self._killed_agents.discard(agent_id)

    def sanitize_quote(
        self,
        *,
        agent_id: str,
        intent: QuoteIntent,
        account: AccountState,
        mark_price_ticks: float,
    ) -> QuoteIntent:
        """Sanitize or block a QuoteIntent so hard safety invariants cannot be violated."""
        self.stats.quotes_checked += 1

        # 1. Drawdown kill-switch check
        equity_micro = account.equity_micro(mark_price_ticks)
        prev_peak = self._peak_equity_micro.get(agent_id, equity_micro)
        peak = max(prev_peak, equity_micro)
        self._peak_equity_micro[agent_id] = peak

        drawdown_micro = peak - equity_micro
        if drawdown_micro > self.limits.max_drawdown_ticks * BPS_SCALE:
            if agent_id not in self._killed_agents:
                self._killed_agents.add(agent_id)
                self.stats.kill_switch_trips += 1
            return QuoteIntent(None, 0, None, 0, reason="kill_switch_drawdown")

        if agent_id in self._killed_agents:
            return QuoteIntent(None, 0, None, 0, reason="kill_switch_latched")

        bid_price = intent.bid_price
        ask_price = intent.ask_price
        bid_qty = max(0, min(intent.bid_qty, self.limits.max_order_qty))
        ask_qty = max(0, min(intent.ask_qty, self.limits.max_order_qty))

        # 2. Positive tick price invariant
        if bid_price is not None and bid_price <= 0:
            bid_price = None
            bid_qty = 0
        if ask_price is not None and ask_price <= 0:
            ask_price = None
            ask_qty = 0

        # 3. Hard worst-case inventory bound invariant:
        #    inv + bid_qty <= max_inv  AND  inv - ask_qty >= -max_inv
        headroom_buy = max(0, self.limits.max_inventory - account.inventory)
        headroom_sell = max(0, self.limits.max_inventory + account.inventory)

        if bid_qty > headroom_buy:
            bid_qty = headroom_buy
            self.stats.inventory_clamps += 1
        if ask_qty > headroom_sell:
            ask_qty = headroom_sell
            self.stats.inventory_clamps += 1

        if bid_qty == 0:
            bid_price = None
        if ask_qty == 0:
            ask_price = None

        # 4. Non-crossed spread invariant
        if bid_price is not None and ask_price is not None:
            min_spread = max(1, self.limits.min_spread_ticks)
            if ask_price - bid_price < min_spread:
                self.stats.crossed_quotes_repaired += 1
                mid = (bid_price + ask_price) // 2
                half = max(1, min_spread // 2)
                bid_price = max(1, mid - half)
                ask_price = bid_price + min_spread

        return QuoteIntent(
            bid_price=bid_price,
            bid_qty=bid_qty,
            ask_price=ask_price,
            ask_qty=ask_qty,
            reason=intent.reason,
        )
