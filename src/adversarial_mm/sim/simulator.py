"""Multi-agent adversarial market simulator and head-to-head tournament engine."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from adversarial_mm.agents.base import LocalLOBAdapter, MarketMakerStrategy
from adversarial_mm.agents.strategies import (
    AdversarialMarketMaker,
    AdversarialMMConfig,
    NaiveSymmetricMM,
    VanillaAvellanedaStoikovMM,
)
from adversarial_mm.core.types import BPS_SCALE, BookSnapshot, Fill, OrderType, Side
from adversarial_mm.engine.order_book import LimitOrderBook
from adversarial_mm.engine.risk_firewall import RiskAuditStats, RiskFirewall, RiskLimits
from adversarial_mm.sim.scenarios import ScenarioConfig


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Quantitative financial, risk, and latency metrics for one MM agent."""

    agent_id: str
    total_pnl_ticks: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_ticks: float
    calmar_ratio: float
    final_inventory: int
    inventory_rms: float
    max_abs_inventory: int
    fill_count: int
    maker_fill_ratio: float
    total_volume: int
    fees_ticks: float
    avg_markout_5_ticks: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    invariant_violations: int


@dataclass(slots=True)
class AgentTrace:
    """Step-level telemetry history recorded for plotting and inspection."""

    steps: list[int] = field(default_factory=list)
    equity_ticks: list[float] = field(default_factory=list)
    inventory: list[int] = field(default_factory=list)
    bid_quote: list[int | None] = field(default_factory=list)
    ask_quote: list[int | None] = field(default_factory=list)
    spread_quote: list[int | None] = field(default_factory=list)
    vpin: list[float] = field(default_factory=list)
    signed_flow: list[float] = field(default_factory=list)
    toxicity: list[float] = field(default_factory=list)
    sigma_ticks: list[float] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    latencies_us: list[float] = field(default_factory=list)


@dataclass(slots=True)
class SimulationResult:
    """Complete output of a single simulation or head-to-head tournament run."""

    scenario: ScenarioConfig
    seed: int
    fundamentals: list[float]
    mid_prices: list[float]
    best_bids: list[int | None]
    best_asks: list[int | None]
    book_snapshots: list[BookSnapshot]
    metrics: dict[str, AgentMetrics]
    traces: dict[str, AgentTrace]
    firewall_stats: RiskAuditStats
    total_trades: int
    wall_time_sec: float


def build_default_competitors(
    max_inventory: int = 50,
    initial_mid_ticks: float = 10_000.0,
) -> list[MarketMakerStrategy]:
    """Instantiate the three tournament agents: AdversarialMM vs VanillaAS vs Naive."""
    return [
        AdversarialMarketMaker(
            agent_id="AdversarialMM",
            config=AdversarialMMConfig(
                base_qty=5,
                max_inventory=max_inventory,
                initial_mid_ticks=initial_mid_ticks,
            ),
        ),
        VanillaAvellanedaStoikovMM(
            agent_id="VanillaAS",
            base_qty=5,
            max_inventory=max_inventory,
            initial_mid_ticks=initial_mid_ticks,
        ),
        NaiveSymmetricMM(
            agent_id="NaiveSymmetric",
            half_spread_ticks=2,
            base_qty=5,
            max_inventory=max_inventory,
            initial_mid_ticks=initial_mid_ticks,
        ),
    ]


class MarketSimulator:
    """Deterministic event-driven L3 market simulator with adversarial order flow."""

    def __init__(self, scenario: ScenarioConfig, seed: int = 42) -> None:
        self.scenario = scenario
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.book = LimitOrderBook(
            maker_fee_bps=scenario.maker_fee_bps,
            taker_fee_bps=scenario.taker_fee_bps,
        )
        self.firewall = RiskFirewall(
            RiskLimits(
                max_inventory=scenario.max_inventory,
                max_order_qty=10,
                max_drawdown_ticks=scenario.max_drawdown_ticks,
                min_spread_ticks=1,
            )
        )
        self.adapter = LocalLOBAdapter(book=self.book, firewall=self.firewall)
        self._bg_seq = 0

    def _next_bg_id(self, prefix: str) -> str:
        self._bg_seq += 1
        return f"{prefix}_{self._bg_seq}"

    def _generate_fundamental_path(self) -> np.ndarray:
        """Generate latent fair value path with jumps, flash crash, and vol shifts."""
        n = self.scenario.steps + 5
        path = np.empty(n, dtype=np.float64)
        path[0] = float(self.scenario.initial_price_ticks)
        vol = self.scenario.base_vol_ticks

        for t in range(1, n):
            if self.scenario.vol_shift_step is not None and t >= self.scenario.vol_shift_step:
                vol = self.scenario.base_vol_ticks * self.scenario.vol_shift_mult
            shock = self.rng.normal(0.0, vol)
            if self.rng.random() < self.scenario.jump_prob:
                direction = 1.0 if self.rng.random() < 0.5 else -1.0
                shock += direction * self.rng.exponential(self.scenario.jump_scale_ticks)
            if self.scenario.flash_crash_step is not None:
                fc = self.scenario.flash_crash_step
                if t == fc:
                    shock -= self.scenario.flash_crash_drop_ticks
                elif fc < t <= fc + 60:
                    # Partial turbulent recovery
                    shock += (0.45 * self.scenario.flash_crash_drop_ticks) / 60.0
            path[t] = max(50.0, path[t - 1] + shock)
        return path

    def run(
        self,
        strategies: list[MarketMakerStrategy] | None = None,
        head_to_head: bool = True,
    ) -> SimulationResult:
        """Run the scenario either head-to-head or standalone, returning full telemetry."""
        t0 = time.perf_counter()
        if strategies is None:
            strategies = build_default_competitors(
                max_inventory=self.scenario.max_inventory,
                initial_mid_ticks=float(self.scenario.initial_price_ticks),
            )
        if not head_to_head:
            strategies = strategies[:1]

        traces = {s.agent_id: AgentTrace() for s in strategies}
        invariant_violations = {s.agent_id: 0 for s in strategies}

        fundamentals = self._generate_fundamental_path()
        mid_series: list[float] = []
        best_bids: list[int | None] = []
        best_asks: list[int | None] = []
        book_snapshots: list[BookSnapshot] = []
        total_trades = 0
        momentum_regime = 0
        momentum_ttl = 0
        spoof_ids: list[int] = []

        # Seed initial background depth around fundamental[0]
        self._seed_background_book(round(fundamentals[0]), timestamp_ns=0)

        for step in range(self.scenario.steps):
            ts_ns = (step + 1) * 1_000_000
            v_now = fundamentals[step]

            # Cancel prior spoof orders before next step
            for oid in spoof_ids:
                self.book.cancel_order(oid)
            spoof_ids.clear()

            # 1. Refresh background passive liquidity around latent value
            self.book.cancel_all("bg_liquidity")
            self._seed_background_book(round(v_now), timestamp_ns=ts_ns)

            # 2. Optional spoofing/layering agent placing transient deep/near imbalance
            if self.rng.random() < self.scenario.spoof_prob:
                spoof_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
                offset = int(self.rng.integers(3, 7))
                s_price = max(1, round(v_now) - offset if spoof_side is Side.BUY else round(v_now) + offset)
                res = self.book.submit_order(
                    agent_id="spoofer",
                    client_order_id=self._next_bg_id("sp"),
                    side=spoof_side,
                    price_ticks=s_price,
                    qty=int(self.rng.integers(25, 60)),
                    order_type=OrderType.LIMIT,
                    timestamp_ns=ts_ns,
                )
                if res.accepted and res.remaining_resting_qty > 0:
                    spoof_ids.append(res.order_id)

            # 3. Competing market makers evaluate & synchronize quotes (fair round-robin rotation)
            snap = self.book.snapshot(depth=5)
            offset = step % len(strategies)
            ordered_mms = strategies[offset:] + strategies[:offset]
            for mm in ordered_mms:
                q_start = time.perf_counter_ns()
                intent, _ = self.adapter.sync_quotes(mm, snap, step, ts_ns)
                q_elapsed_us = (time.perf_counter_ns() - q_start) / 1_000.0

                acct = self.book.get_account(mm.agent_id)
                if abs(acct.inventory) > self.scenario.max_inventory:
                    invariant_violations[mm.agent_id] += 1
                if (
                    intent.bid_price is not None
                    and intent.ask_price is not None
                    and intent.bid_price >= intent.ask_price
                ):
                    invariant_violations[mm.agent_id] += 1

                tr = traces[mm.agent_id]
                tr.steps.append(step)
                tr.bid_quote.append(intent.bid_price)
                tr.ask_quote.append(intent.ask_price)
                tr.spread_quote.append(
                    (intent.ask_price - intent.bid_price)
                    if (intent.bid_price is not None and intent.ask_price is not None)
                    else None
                )
                tr.reasons.append(intent.reason)
                tr.latencies_us.append(q_elapsed_us)

                if hasattr(mm, "last_signal") and mm.last_signal is not None:
                    sig = mm.last_signal
                    tr.vpin.append(sig.vpin)
                    tr.signed_flow.append(sig.signed_flow)
                    tr.toxicity.append(sig.toxicity_composite)
                    tr.sigma_ticks.append(sig.sigma_ticks)
                else:
                    tr.vpin.append(0.0)
                    tr.signed_flow.append(0.0)
                    tr.toxicity.append(0.0)
                    tr.sigma_ticks.append(0.0)

            # 4. Update momentum sweep regime
            if momentum_ttl <= 0:
                if self.rng.random() < self.scenario.momentum_burst_prob:
                    momentum_regime = 1 if self.rng.random() < 0.5 else -1
                    momentum_ttl = int(self.rng.integers(6, 18))
                else:
                    momentum_regime = 0
            else:
                momentum_ttl -= 1

            # 5. Adversarial & noise taker arrivals
            all_fills: list[Fill] = []

            # 5a. Uninformed Poisson noise takers
            n_noise = int(self.rng.poisson(self.scenario.noise_arrival_rate))
            for _ in range(n_noise):
                side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
                qty = int(self.rng.integers(1, 5))
                res = self.book.submit_order(
                    agent_id="noise_taker",
                    client_order_id=self._next_bg_id("nt"),
                    side=side,
                    price_ticks=0,
                    qty=qty,
                    order_type=OrderType.MARKET,
                    timestamp_ns=ts_ns,
                )
                all_fills.extend(res.fills)

            # 5b. Momentum sweeper bursts
            if momentum_regime != 0:
                sw_side = Side.BUY if momentum_regime > 0 else Side.SELL
                sw_qty = int(self.rng.integers(4, 12))
                res = self.book.submit_order(
                    agent_id="momentum_sweeper",
                    client_order_id=self._next_bg_id("sw"),
                    side=sw_side,
                    price_ticks=0,
                    qty=sw_qty,
                    order_type=OrderType.MARKET,
                    timestamp_ns=ts_ns,
                )
                all_fills.extend(res.fills)

            # 5c. Informed Toxic Snipers exploiting future fundamental move
            if self.rng.random() < self.scenario.sniper_prob:
                b_ask = self.book.best_ask
                b_bid = self.book.best_bid
                edge = self.scenario.sniper_edge_ticks
                v_look = fundamentals[step + 2]
                if b_ask is not None and (v_look - b_ask) > edge:
                    res = self.book.submit_order(
                        agent_id="toxic_sniper",
                        client_order_id=self._next_bg_id("sn"),
                        side=Side.BUY,
                        price_ticks=math.floor(v_look),
                        qty=int(self.rng.integers(6, 15)),
                        order_type=OrderType.IOC,
                        timestamp_ns=ts_ns,
                    )
                    all_fills.extend(res.fills)
                if b_bid is not None and (b_bid - v_look) > edge:
                    res = self.book.submit_order(
                        agent_id="toxic_sniper",
                        client_order_id=self._next_bg_id("sn"),
                        side=Side.SELL,
                        price_ticks=math.ceil(v_look),
                        qty=int(self.rng.integers(6, 15)),
                        order_type=OrderType.IOC,
                        timestamp_ns=ts_ns,
                    )
                    all_fills.extend(res.fills)

            # 6. Broadcast public trades & private fills to all MM strategies
            for fill in all_fills:
                total_trades += 1
                for mm in strategies:
                    mm.on_trade(fill.price_ticks, fill.qty, fill.taker_side)
                    if fill.maker_agent_id == mm.agent_id or fill.taker_agent_id == mm.agent_id:
                        mm.on_fill(fill)

            # 7. Mark-to-market snapshot at end of step
            end_snap = self.book.snapshot(depth=5)
            mark = end_snap.mid_ticks if end_snap.mid_ticks is not None else v_now
            mid_series.append(mark)
            best_bids.append(end_snap.best_bid)
            best_asks.append(end_snap.best_ask)
            book_snapshots.append(end_snap)

            for mm in strategies:
                acct = self.book.get_account(mm.agent_id)
                traces[mm.agent_id].equity_ticks.append(acct.equity_ticks(mark))
                traces[mm.agent_id].inventory.append(acct.inventory)

        # Compute final quantitative metrics
        metrics: dict[str, AgentMetrics] = {}
        for mm in strategies:
            acct = self.book.get_account(mm.agent_id)
            tr = traces[mm.agent_id]
            metrics[mm.agent_id] = self._compute_metrics(
                strategy=mm,
                acct=acct,
                trace=tr,
                mid_series=mid_series,
                inv_violations=invariant_violations[mm.agent_id],
            )

        return SimulationResult(
            scenario=self.scenario,
            seed=self.seed,
            fundamentals=fundamentals[: self.scenario.steps].tolist(),
            mid_prices=mid_series,
            best_bids=best_bids,
            best_asks=best_asks,
            book_snapshots=book_snapshots,
            metrics=metrics,
            traces=traces,
            firewall_stats=self.firewall.stats,
            total_trades=total_trades,
            wall_time_sec=time.perf_counter() - t0,
        )

    def _seed_background_book(self, center_tick: int, timestamp_ns: int) -> None:
        """Populate passive background liquidity bands away from inner spread."""
        for offset in (3, 5, 8, 12):
            qty_b = int(self.rng.integers(8, 22))
            qty_a = int(self.rng.integers(8, 22))
            self.book.submit_order(
                agent_id="bg_liquidity",
                client_order_id=self._next_bg_id("bgb"),
                side=Side.BUY,
                price_ticks=max(1, center_tick - offset),
                qty=qty_b,
                order_type=OrderType.LIMIT,
                timestamp_ns=timestamp_ns,
            )
            self.book.submit_order(
                agent_id="bg_liquidity",
                client_order_id=self._next_bg_id("bga"),
                side=Side.SELL,
                price_ticks=center_tick + offset,
                qty=qty_a,
                order_type=OrderType.LIMIT,
                timestamp_ns=timestamp_ns,
            )

    @staticmethod
    def _compute_metrics(
        strategy: MarketMakerStrategy,
        acct,
        trace: AgentTrace,
        mid_series: list[float],
        inv_violations: int,
    ) -> AgentMetrics:
        eq = np.asarray(trace.equity_ticks, dtype=np.float64)
        inv = np.asarray(trace.inventory, dtype=np.float64)
        lat = np.asarray(trace.latencies_us, dtype=np.float64)

        total_pnl = float(eq[-1]) if len(eq) else 0.0
        diffs = np.diff(eq, prepend=0.0)
        std = float(np.std(diffs))
        mean = float(np.mean(diffs))
        sharpe = (mean / std) * math.sqrt(len(diffs)) if std > 1e-9 else 0.0

        downside = diffs[diffs < 0.0]
        down_std = float(np.std(downside)) if len(downside) > 0 else 0.0
        sortino = (mean / down_std) * math.sqrt(len(diffs)) if down_std > 1e-9 else sharpe

        running_peak = np.maximum.accumulate(np.maximum(0.0, eq))
        drawdowns = running_peak - eq
        max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0
        calmar = total_pnl / max_dd if max_dd > 1e-9 else (total_pnl if total_pnl > 0 else 0.0)

        inv_rms = float(np.sqrt(np.mean(inv**2))) if len(inv) else 0.0
        max_abs_inv = int(np.max(np.abs(inv))) if len(inv) else 0

        maker_ratio = acct.maker_fills / acct.fill_count if acct.fill_count > 0 else 0.0

        avg_markout = 0.0
        tracker = getattr(strategy, "tracker", None)
        if tracker is not None and tracker.completed_markouts:
            vals = [m[2] for m in tracker.completed_markouts]
            avg_markout = float(np.mean(vals))

        p50, p95, p99 = (
            (float(np.percentile(lat, 50)), float(np.percentile(lat, 95)), float(np.percentile(lat, 99)))
            if len(lat) > 0
            else (0.0, 0.0, 0.0)
        )

        # Suppress unused parameter lint cleanly if mid_series needed later
        _ = mid_series

        return AgentMetrics(
            agent_id=strategy.agent_id,
            total_pnl_ticks=round(total_pnl, 2),
            sharpe_ratio=round(sharpe, 3),
            sortino_ratio=round(sortino, 3),
            max_drawdown_ticks=round(max_dd, 2),
            calmar_ratio=round(calmar, 3),
            final_inventory=acct.inventory,
            inventory_rms=round(inv_rms, 2),
            max_abs_inventory=max_abs_inv,
            fill_count=acct.fill_count,
            maker_fill_ratio=round(maker_ratio, 4),
            total_volume=acct.volume_traded,
            fees_ticks=round(acct.total_fees_micro / BPS_SCALE, 2),
            avg_markout_5_ticks=round(avg_markout, 3),
            latency_p50_us=round(p50, 2),
            latency_p95_us=round(p95, 2),
            latency_p99_us=round(p99, 2),
            invariant_violations=inv_violations,
        )
