"""External tournament protocol gateway for live or JSONL-replayed market feeds.

Demonstrates how `AdversarialMarketMaker` and `RiskFirewall` operate identically
outside the local simulator against serialized exchange JSON events.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from adversarial_mm.agents.base import MarketMakerStrategy
from adversarial_mm.core.types import AccountState, BookLevel, BookSnapshot, Fill, QuoteIntent, Side
from adversarial_mm.engine.risk_firewall import RiskFirewall, RiskLimits


@dataclass(frozen=True, slots=True)
class GatewayTickResponse:
    """Serialized quote decision emitted by the tournament gateway."""

    step: int
    timestamp_ns: int
    agent_id: str
    bid_price: int | None
    bid_qty: int
    ask_price: int | None
    ask_qty: int
    reason: str
    inventory: int
    equity_ticks: float
    unwind_side: str | None = None
    unwind_qty: int = 0


class TournamentGateway:
    """Protocol adapter bridging external JSON/JSONL market events to a strategy + RiskFirewall."""

    def __init__(
        self,
        strategy: MarketMakerStrategy,
        limits: RiskLimits | None = None,
        maker_fee_bps: int = -1,
        taker_fee_bps: int = 2,
    ) -> None:
        self.strategy = strategy
        self.firewall = RiskFirewall(limits or RiskLimits())
        self.account = AccountState(agent_id=strategy.agent_id)
        self.maker_fee_bps = maker_fee_bps
        self.taker_fee_bps = taker_fee_bps
        self._step = 0
        self._trade_seq = 0

    def process_event_dict(self, event: dict) -> GatewayTickResponse | None:
        """Process one external exchange JSON event (`trade`, `fill`, or `book`)."""
        etype = event.get("type")
        ts_ns = int(event.get("timestamp_ns", self._step * 1_000_000))

        if etype == "trade":
            side = Side.BUY if str(event["side"]).upper() == "BUY" else Side.SELL
            self.strategy.on_trade(int(event["price_ticks"]), int(event["qty"]), side)
            return None

        if etype == "fill":
            self._trade_seq += 1
            taker_side = Side.BUY if str(event["taker_side"]).upper() == "BUY" else Side.SELL
            is_maker = bool(event.get("is_maker", True))
            fill = Fill(
                trade_id=self._trade_seq,
                taker_order_id=int(event.get("taker_order_id", self._trade_seq)),
                maker_order_id=int(event.get("maker_order_id", self._trade_seq)),
                taker_agent_id="external_taker" if is_maker else self.strategy.agent_id,
                maker_agent_id=self.strategy.agent_id if is_maker else "external_maker",
                taker_side=taker_side,
                price_ticks=int(event["price_ticks"]),
                qty=int(event["qty"]),
                taker_fee_bps=self.taker_fee_bps,
                maker_fee_bps=self.maker_fee_bps,
                timestamp_ns=ts_ns,
            )
            self.account.apply_fill(fill, is_maker=is_maker)
            self.strategy.on_fill(fill)
            return None

        if etype == "book":
            bids = tuple(
                sorted(
                    (
                        BookLevel(int(lvl[0]), int(lvl[1]), int(lvl[2]) if len(lvl) > 2 else 1)
                        for lvl in event.get("bids", ())
                        if int(lvl[0]) > 0 and int(lvl[1]) > 0
                    ),
                    key=lambda b: b.price_ticks,
                    reverse=True,
                )
            )
            asks = tuple(
                sorted(
                    (
                        BookLevel(int(lvl[0]), int(lvl[1]), int(lvl[2]) if len(lvl) > 2 else 1)
                        for lvl in event.get("asks", ())
                        if int(lvl[0]) > 0 and int(lvl[1]) > 0
                    ),
                    key=lambda a: a.price_ticks,
                )
            )
            snap = BookSnapshot(
                timestamp_ns=ts_ns,
                best_bid=bids[0].price_ticks if bids else None,
                best_ask=asks[0].price_ticks if asks else None,
                bid_size=bids[0].total_qty if bids else 0,
                ask_size=asks[0].total_qty if asks else 0,
                bid_levels=bids,
                ask_levels=asks,
                last_trade_price=event.get("last_trade_price"),
                last_trade_qty=int(event.get("last_trade_qty", 0)),
                last_trade_side=None,
            )
            mark = snap.mid_ticks or float(snap.last_trade_price or 10_000)
            raw_intent: QuoteIntent = self.strategy.quote(snap, self.account, self._step)
            safe_intent = self.firewall.sanitize_quote(
                agent_id=self.strategy.agent_id,
                intent=raw_intent,
                account=self.account,
                mark_price_ticks=mark,
            )
            unwind_side: str | None = None
            unwind_qty = 0
            if (
                safe_intent.reason in ("kill_switch_drawdown", "kill_switch_latched")
                and self.account.inventory != 0
            ):
                unwind_side = "SELL" if self.account.inventory > 0 else "BUY"
                unwind_qty = abs(self.account.inventory)
            resp = GatewayTickResponse(
                step=self._step,
                timestamp_ns=ts_ns,
                agent_id=self.strategy.agent_id,
                bid_price=safe_intent.bid_price,
                bid_qty=safe_intent.bid_qty,
                ask_price=safe_intent.ask_price,
                ask_qty=safe_intent.ask_qty,
                reason=safe_intent.reason,
                inventory=self.account.inventory,
                equity_ticks=round(self.account.equity_ticks(mark), 2),
                unwind_side=unwind_side,
                unwind_qty=unwind_qty,
            )
            self._step += 1
            return resp

        raise ValueError(f"Unsupported gateway event type: {etype!r}")

    def process_jsonl(self, lines: Iterable[str]) -> list[dict]:
        """Process a stream of JSONL messages and return quote responses as dicts."""
        outputs: list[dict] = []
        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            resp = self.process_event_dict(json.loads(stripped))
            if resp is not None:
                outputs.append(asdict(resp))
        return outputs
