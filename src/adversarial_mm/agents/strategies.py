"""Market-making agent implementations: AdversarialMarketMaker + ablation baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass

from adversarial_mm.agents.base import MarketMakerStrategy
from adversarial_mm.core.types import AccountState, BookSnapshot, Fill, QuoteIntent, Side
from adversarial_mm.signals.microstructure import MicrostructureTracker, SignalState


@dataclass(frozen=True, slots=True)
class AdversarialMMConfig:
    """Adaptive policy parameters for AdversarialMarketMaker."""

    base_qty: int = 5
    max_inventory: int = 50
    gamma: float = 0.08  # Risk aversion coefficient
    kappa: float = 2.4  # Order arrival intensity parameter
    min_half_spread_ticks: float = 1.0
    max_skew_ticks: float = 5.0  # Cap inventory skew to stay competitive at touch
    vpin_spread_gain: float = 1.2
    flow_spread_gain: float = 0.90
    markout_spread_gain: float = 0.35
    jump_spread_gain: float = 0.45
    toxic_fade_threshold: float = 0.58
    post_only: bool = True
    initial_mid_ticks: float = 10_000.0


class AdversarialMarketMaker(MarketMakerStrategy):
    """Toxicity-aware Avellaneda-Stoikov market maker resilient to adverse selection.

    Combines:
    - Microprice + EWMA volatility & jump detection
    - Inventory-skewed reservation price + order-flow/OBI drift adjustment
    - Asymmetric half-spread widening driven by VPIN, signed flow, and realized markouts
    - One-sided quote fading during toxic directional sweeps
    """

    def __init__(
        self,
        agent_id: str = "adversarial_mm",
        config: AdversarialMMConfig | None = None,
    ) -> None:
        super().__init__(agent_id)
        self.cfg = config or AdversarialMMConfig()
        self.tracker = MicrostructureTracker()
        self.last_signal: SignalState | None = None

    def on_trade(self, price_ticks: int, qty: int, taker_side: Side) -> None:
        self.tracker.on_trade(price_ticks, qty, taker_side)

    def on_fill(self, fill: Fill) -> None:
        self.tracker.on_agent_fill(fill, self.agent_id)

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step: int,
    ) -> QuoteIntent:
        sig = self.tracker.update(snapshot, fallback_price=self.cfg.initial_mid_ticks)
        self.last_signal = sig

        q = account.inventory
        q_ratio = abs(q) / max(1, self.cfg.max_inventory)

        # 1. Bounded reservation price: inventory skew + selective toxic-flow drift
        eff_sigma = min(3.5, sig.sigma_ticks)
        raw_inv_skew = q * self.cfg.gamma * eff_sigma
        if q_ratio > 0.45:
            raw_inv_skew *= 1.0 + 1.8 * (q_ratio - 0.45)
        inv_skew = max(-self.cfg.max_skew_ticks, min(self.cfg.max_skew_ticks, raw_inv_skew))

        strong_flow = 0.0
        if abs(sig.signed_flow) > 0.58 and sig.vpin > 0.48:
            strong_flow = math.copysign(abs(sig.signed_flow) - 0.58, sig.signed_flow) * 3.5

        anchor = snapshot.mid_ticks if snapshot.mid_ticks is not None else sig.fair_price_ticks
        reservation = anchor - inv_skew + strong_flow

        # 2. Competitive inside-touch base half-spread (matches best touch in calm flow)
        base_half = self.cfg.min_half_spread_ticks

        # 3. Selective jump defense: widens modestly on real dislocation shocks
        jump_excess = max(0.0, sig.jump_score - 3.1)
        common_half = base_half + min(1.5, self.cfg.jump_spread_gain * jump_excess)

        # 4. Asymmetric toxic-flow widening (subtle so we keep queue priority on benign flow)
        sell_pressure = max(0.0, -sig.signed_flow - 0.55) if sig.vpin > 0.48 else 0.0
        buy_pressure = max(0.0, sig.signed_flow - 0.55) if sig.vpin > 0.48 else 0.0

        bid_half = common_half + min(
            1.5,
            self.cfg.flow_spread_gain * sell_pressure * eff_sigma
            + self.cfg.markout_spread_gain * max(0.0, sig.bid_adverse_ewma - 2.4),
        )
        ask_half = common_half + min(
            1.5,
            self.cfg.flow_spread_gain * buy_pressure * eff_sigma
            + self.cfg.markout_spread_gain * max(0.0, sig.ask_adverse_ewma - 2.4),
        )

        # Tighten inventory-reducing side to unwind risk passively at touch
        if q > 0.20 * self.cfg.max_inventory:
            ask_half = max(1.0, ask_half * 0.55)
        elif q < -0.20 * self.cfg.max_inventory:
            bid_half = max(1.0, bid_half * 0.55)

        bid_price = max(1, math.floor(reservation - bid_half))
        ask_price = max(bid_price + 1, math.ceil(reservation + ask_half))

        # Post-only touch clamp: never accidentally cross resting opposite quotes as a taker
        if self.cfg.post_only:
            if snapshot.best_ask is not None and bid_price >= snapshot.best_ask:
                bid_price = max(1, snapshot.best_ask - 1)
            if snapshot.best_bid is not None and ask_price <= snapshot.best_bid:
                ask_price = snapshot.best_bid + 1
            if bid_price >= ask_price:
                ask_price = bid_price + 1

        # 5. Asymmetric toxic-side size throttling: cuts adverse fill size without losing touch
        bid_qty = self.cfg.base_qty if q < 0 else max(1, round(self.cfg.base_qty * max(0.25, 1.0 - q_ratio)))
        ask_qty = self.cfg.base_qty if q > 0 else max(1, round(self.cfg.base_qty * max(0.25, 1.0 - q_ratio)))
        if sig.vpin > 0.48 and sig.signed_flow < -0.52:
            bid_qty = max(1, bid_qty // 2)
        elif sig.vpin > 0.48 and sig.signed_flow > 0.52:
            ask_qty = max(1, ask_qty // 2)
        if sig.jump_score > 3.1:
            bid_qty = max(1, bid_qty // 2)
            ask_qty = max(1, ask_qty // 2)

        # 6. One-sided or jump-shock quote fading during extreme adverse selection
        reason = "normal"
        toxic_bid_fade = (sig.vpin > self.cfg.toxic_fade_threshold and sig.signed_flow < -0.58) or (
            sig.jump_score > 3.6 and sig.signed_flow <= 0.0
        )
        toxic_ask_fade = (sig.vpin > self.cfg.toxic_fade_threshold and sig.signed_flow > 0.58) or (
            sig.jump_score > 3.6 and sig.signed_flow >= 0.0
        )

        final_bid: int | None = bid_price
        final_ask: int | None = ask_price
        if toxic_bid_fade and q >= -0.2 * self.cfg.max_inventory:
            final_bid = None
            bid_qty = 0
            reason = "fade_toxic_bid"
        if toxic_ask_fade and q <= 0.2 * self.cfg.max_inventory:
            final_ask = None
            ask_qty = 0
            reason = "fade_toxic_ask" if reason == "normal" else "fade_both_toxic"

        if q >= self.cfg.max_inventory:
            final_bid = None
            bid_qty = 0
            reason = "inventory_cap_long"
        elif q <= -self.cfg.max_inventory:
            final_ask = None
            ask_qty = 0
            reason = "inventory_cap_short"

        return QuoteIntent(
            bid_price=final_bid,
            bid_qty=bid_qty,
            ask_price=final_ask,
            ask_qty=ask_qty,
            reason=reason,
        )


class VanillaAvellanedaStoikovMM(MarketMakerStrategy):
    """Standard Avellaneda-Stoikov baseline without toxicity/VPIN/markout defense."""

    def __init__(
        self,
        agent_id: str = "vanilla_as_mm",
        base_qty: int = 5,
        max_inventory: int = 50,
        gamma: float = 0.08,
        kappa: float = 1.6,
        initial_mid_ticks: float = 10_000.0,
    ) -> None:
        super().__init__(agent_id)
        self.base_qty = base_qty
        self.max_inventory = max_inventory
        self.gamma = gamma
        self.kappa = kappa
        self.initial_mid_ticks = initial_mid_ticks
        self.tracker = MicrostructureTracker()

    def on_trade(self, price_ticks: int, qty: int, taker_side: Side) -> None:
        self.tracker.on_trade(price_ticks, qty, taker_side)

    def on_fill(self, fill: Fill) -> None:
        self.tracker.on_agent_fill(fill, self.agent_id)

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step: int,
    ) -> QuoteIntent:
        sig = self.tracker.update(snapshot, fallback_price=self.initial_mid_ticks)
        mid = snapshot.mid_ticks or sig.fair_price_ticks
        q = account.inventory

        reservation = mid - max(-6.0, min(6.0, q * self.gamma * sig.sigma_ticks))
        half = max(
            1.0,
            0.35 * self.gamma * sig.sigma_ticks + math.log(1.0 + self.gamma / self.kappa) / max(self.gamma, 1e-6),
        )
        bid_price = max(1, math.floor(reservation - half))
        ask_price = max(bid_price + 1, math.ceil(reservation + half))
        if snapshot.best_ask is not None and bid_price >= snapshot.best_ask:
            bid_price = max(1, snapshot.best_ask - 1)
        if snapshot.best_bid is not None and ask_price <= snapshot.best_bid:
            ask_price = snapshot.best_bid + 1
        if bid_price >= ask_price:
            ask_price = bid_price + 1

        bid_qty = 0 if q >= self.max_inventory else self.base_qty
        ask_qty = 0 if q <= -self.max_inventory else self.base_qty
        return QuoteIntent(
            bid_price=bid_price if bid_qty > 0 else None,
            bid_qty=bid_qty,
            ask_price=ask_price if ask_qty > 0 else None,
            ask_qty=ask_qty,
            reason="vanilla_as",
        )


class NaiveSymmetricMM(MarketMakerStrategy):
    """Fixed-spread symmetric quoter representing an unprotected market maker."""

    def __init__(
        self,
        agent_id: str = "naive_symmetric_mm",
        half_spread_ticks: int = 2,
        base_qty: int = 5,
        max_inventory: int = 50,
        initial_mid_ticks: float = 10_000.0,
    ) -> None:
        super().__init__(agent_id)
        self.half_spread_ticks = half_spread_ticks
        self.base_qty = base_qty
        self.max_inventory = max_inventory
        self.initial_mid_ticks = initial_mid_ticks
        self._last_mid = initial_mid_ticks

    def on_trade(self, price_ticks: int, qty: int, taker_side: Side) -> None:
        pass

    def on_fill(self, fill: Fill) -> None:
        pass

    def quote(
        self,
        snapshot: BookSnapshot,
        account: AccountState,
        step: int,
    ) -> QuoteIntent:
        if snapshot.mid_ticks is not None:
            self._last_mid = snapshot.mid_ticks
        elif snapshot.last_trade_price is not None:
            self._last_mid = float(snapshot.last_trade_price)

        q = account.inventory
        bid = max(1, round(self._last_mid) - self.half_spread_ticks)
        ask = max(bid + 1, round(self._last_mid) + self.half_spread_ticks)
        bid_qty = 0 if q >= self.max_inventory else self.base_qty
        ask_qty = 0 if q <= -self.max_inventory else self.base_qty
        return QuoteIntent(
            bid_price=bid if bid_qty > 0 else None,
            bid_qty=bid_qty,
            ask_price=ask if ask_qty > 0 else None,
            ask_qty=ask_qty,
            reason="naive_symmetric",
        )
