"""Real-time market microstructure and toxic order-flow signal estimators.

Combines four orthogonal adverse-selection detectors:
1. Scale-invariant EWMA volatility & jump-shock z-score.
2. Multi-level weighted Order Book Imbalance (OBI).
3. Volume-Synchronized Probability of Informed Trading (VPIN) + signed flow EWMA.
4. Side-specific post-fill markout feedback (direct adverse-selection measurement).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from adversarial_mm.core.types import BookSnapshot, Fill, Side


@dataclass(frozen=True, slots=True)
class SignalState:
    """Immutable snapshot of microstructure signals at a decision tick."""

    fair_price_ticks: float
    sigma_rel: float
    sigma_ticks: float
    obi: float
    vpin: float
    signed_flow: float
    jump_score: float
    bid_adverse_ewma: float
    ask_adverse_ewma: float
    toxicity_composite: float


@dataclass(slots=True)
class _PendingMarkout:
    due_step: int
    maker_side: Side
    fill_price: int


@dataclass(slots=True)
class MicrostructureTracker:
    """O(1)-per-event streaming microstructure & toxicity estimator."""

    bucket_volume: int = 120
    vpin_window: int = 20
    markout_horizon: int = 5
    alpha_vol_fast: float = 0.16
    alpha_vol_slow: float = 0.03
    alpha_flow: float = 0.22
    alpha_markout: float = 0.20

    _step: int = 0
    _prev_mid: float | None = None
    _var_fast: float = 1e-6
    _var_slow: float = 1e-6
    _jump_score: float = 0.0

    _cur_buy_vol: int = 0
    _cur_sell_vol: int = 0
    _vpin_buckets: deque[float] = field(default_factory=deque)
    _signed_flow_ewma: float = 0.0
    _abs_flow_ewma: float = 1.0

    _pending_markouts: deque[_PendingMarkout] = field(default_factory=deque)
    _bid_adverse_ewma: float = 0.0
    _ask_adverse_ewma: float = 0.0
    _completed_markouts: list[tuple[int, Side, float]] = field(default_factory=list)

    def on_trade(self, price_ticks: int, qty: int, taker_side: Side) -> None:
        """Ingest a public market trade (from any participant) into flow & VPIN."""
        if qty <= 0:
            return
        signed = qty if taker_side is Side.BUY else -qty
        self._signed_flow_ewma = self.alpha_flow * signed + (1.0 - self.alpha_flow) * self._signed_flow_ewma
        self._abs_flow_ewma = self.alpha_flow * qty + (1.0 - self.alpha_flow) * self._abs_flow_ewma

        remaining = qty
        while remaining > 0:
            cur_total = self._cur_buy_vol + self._cur_sell_vol
            space = max(1, self.bucket_volume - cur_total)
            take = min(remaining, space)
            if taker_side is Side.BUY:
                self._cur_buy_vol += take
            else:
                self._cur_sell_vol += take
            remaining -= take

            if self._cur_buy_vol + self._cur_sell_vol >= self.bucket_volume:
                imbalance = abs(self._cur_buy_vol - self._cur_sell_vol) / float(self.bucket_volume)
                self._vpin_buckets.append(imbalance)
                if len(self._vpin_buckets) > self.vpin_window:
                    self._vpin_buckets.popleft()
                self._cur_buy_vol = 0
                self._cur_sell_vol = 0

    def on_agent_fill(self, fill: Fill, agent_id: str) -> None:
        """Schedule a horizon markout evaluation for fills involving `agent_id`."""
        if fill.maker_agent_id == agent_id:
            maker_side = fill.taker_side.opposite
        elif fill.taker_agent_id == agent_id:
            maker_side = fill.taker_side
        else:
            return
        self._pending_markouts.append(
            _PendingMarkout(
                due_step=self._step + self.markout_horizon,
                maker_side=maker_side,
                fill_price=fill.price_ticks,
            )
        )

    def update(self, snapshot: BookSnapshot, fallback_price: float) -> SignalState:
        """Advance one decision step on a new L2 BookSnapshot and emit SignalState."""
        self._step += 1

        # 1. Fair price from blended microprice + mid
        mid = snapshot.mid_ticks
        micro = snapshot.microprice_ticks
        if mid is not None and micro is not None:
            fair = 0.65 * micro + 0.35 * mid
        elif mid is not None:
            fair = mid
        elif snapshot.last_trade_price is not None:
            fair = float(snapshot.last_trade_price)
        else:
            fair = fallback_price

        # 2. Volatility & jump detection (ignore sub-tick microprice jitter)
        if self._prev_mid is not None and self._prev_mid > 0.0 and fair > 0.0:
            ret = math.log(fair / self._prev_mid)
            ret_sq = ret * ret
            prev_slow_std = math.sqrt(max(self._var_slow, 1e-8))
            z = abs(ret) / prev_slow_std
            tick_move = abs(fair - self._prev_mid)
            raw_jump = min(5.0, z) if (z > 3.0 and tick_move >= 2.5) else 0.0
            self._jump_score = max(self._jump_score * 0.55, raw_jump)
            self._var_fast = self.alpha_vol_fast * ret_sq + (1.0 - self.alpha_vol_fast) * self._var_fast
            self._var_slow = self.alpha_vol_slow * ret_sq + (1.0 - self.alpha_vol_slow) * self._var_slow
        self._prev_mid = fair

        sigma_rel = math.sqrt(max(self._var_fast, self._var_slow, 1e-8))
        sigma_ticks = max(0.25, sigma_rel * fair)

        # 3. Multi-level weighted Order Book Imbalance
        obi = self._compute_obi(snapshot)

        # 4. VPIN + partial current bucket
        vpin = self._compute_vpin()

        # 5. Normalized signed flow in [-1, 1]
        signed_flow = max(-1.0, min(1.0, self._signed_flow_ewma / max(self._abs_flow_ewma, 1e-6)))

        # 6. Decay side-specific adverse markout continuously over time, then apply matured markouts
        self._bid_adverse_ewma *= 0.94
        self._ask_adverse_ewma *= 0.94
        while self._pending_markouts and self._pending_markouts[0].due_step <= self._step:
            pm = self._pending_markouts.popleft()
            markout_ticks = float(pm.maker_side) * (fair - pm.fill_price)
            self._completed_markouts.append((self._step, pm.maker_side, markout_ticks))
            adverse = max(0.0, -markout_ticks)
            if pm.maker_side is Side.BUY:
                self._bid_adverse_ewma = (
                    self.alpha_markout * adverse + (1.0 - self.alpha_markout) * self._bid_adverse_ewma
                )
            else:
                self._ask_adverse_ewma = (
                    self.alpha_markout * adverse + (1.0 - self.alpha_markout) * self._ask_adverse_ewma
                )

        # Composite toxicity score normalized roughly in [0, 2+]
        jump_term = min(1.0, self._jump_score / 6.0)
        flow_mag = abs(signed_flow)
        adverse_norm = min(1.0, 0.5 * (self._bid_adverse_ewma + self._ask_adverse_ewma) / max(1.0, sigma_ticks))
        composite = 0.40 * vpin + 0.30 * flow_mag + 0.15 * jump_term + 0.15 * adverse_norm

        return SignalState(
            fair_price_ticks=fair,
            sigma_rel=sigma_rel,
            sigma_ticks=sigma_ticks,
            obi=obi,
            vpin=vpin,
            signed_flow=signed_flow,
            jump_score=self._jump_score,
            bid_adverse_ewma=self._bid_adverse_ewma,
            ask_adverse_ewma=self._ask_adverse_ewma,
            toxicity_composite=composite,
        )

    @property
    def completed_markouts(self) -> list[tuple[int, Side, float]]:
        return self._completed_markouts

    def _compute_obi(self, snapshot: BookSnapshot) -> float:
        bid_w = 0.0
        ask_w = 0.0
        for idx, lvl in enumerate(snapshot.bid_levels[:5]):
            bid_w += (0.6**idx) * lvl.total_qty
        for idx, lvl in enumerate(snapshot.ask_levels[:5]):
            ask_w += (0.6**idx) * lvl.total_qty
        denom = bid_w + ask_w
        if denom <= 0.0:
            return 0.0
        return (bid_w - ask_w) / denom

    def _compute_vpin(self) -> float:
        if not self._vpin_buckets:
            cur_tot = self._cur_buy_vol + self._cur_sell_vol
            if cur_tot == 0:
                return 0.0
            return abs(self._cur_buy_vol - self._cur_sell_vol) / float(self.bucket_volume)
        avg = sum(self._vpin_buckets) / len(self._vpin_buckets)
        cur_tot = self._cur_buy_vol + self._cur_sell_vol
        if cur_tot > 0:
            cur_imb = abs(self._cur_buy_vol - self._cur_sell_vol) / float(self.bucket_volume)
            weight = cur_tot / float(self.bucket_volume)
            return min(1.0, (1.0 - 0.25 * weight) * avg + 0.25 * weight * cur_imb)
        return avg
