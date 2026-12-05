"""Core fixed-point domain types and events for the adversarial market-making engine.

All prices and quantities use exact integer ticks and lots. Cash accounting uses
scaled integer micro-ticks (`BPS_SCALE = 10_000`) so maker rebates and taker fees
in integer basis points incur zero IEEE-754 floating-point rounding drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum

BPS_SCALE: int = 10_000


class Side(IntEnum):
    """Order or trade direction."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(StrEnum):
    """Supported order execution instructions."""

    LIMIT = "LIMIT"
    IOC = "IOC"
    MARKET = "MARKET"


class STPMode(StrEnum):
    """Self-trade prevention policy."""

    CANCEL_RESTING = "CANCEL_RESTING"
    CANCEL_INCOMING = "CANCEL_INCOMING"


@dataclass(slots=True)
class Order:
    """Resting or incoming order node inside the L3 limit order book."""

    order_id: int
    client_order_id: str
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    remaining_qty: int
    order_type: OrderType
    timestamp_ns: int
    prev: Order | None = field(default=None, repr=False, compare=False)
    next: Order | None = field(default=None, repr=False, compare=False)
    active: bool = True


@dataclass(frozen=True, slots=True)
class Fill:
    """Immutable trade execution event produced by the matching engine."""

    trade_id: int
    taker_order_id: int
    maker_order_id: int
    taker_agent_id: str
    maker_agent_id: str
    taker_side: Side
    price_ticks: int
    qty: int
    taker_fee_bps: int
    maker_fee_bps: int
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Result returned synchronously for every order submission."""

    order_id: int
    client_order_id: str
    accepted: bool
    reject_reason: str | None
    fills: tuple[Fill, ...]
    remaining_resting_qty: int
    stp_cancelled_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated L2 price level summary."""

    price_ticks: int
    total_qty: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Point-in-time L2 market data snapshot emitted after book mutations."""

    timestamp_ns: int
    best_bid: int | None
    best_ask: int | None
    bid_size: int
    ask_size: int
    bid_levels: tuple[BookLevel, ...]
    ask_levels: tuple[BookLevel, ...]
    last_trade_price: int | None
    last_trade_qty: int
    last_trade_side: Side | None

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread_ticks(self) -> int | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def microprice_ticks(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        denom = self.bid_size + self.ask_size
        if denom <= 0:
            return 0.5 * (self.best_bid + self.best_ask)
        return (self.best_bid * self.ask_size + self.best_ask * self.bid_size) / denom


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    """Desired two-sided or one-sided market-making quote emitted by a strategy."""

    bid_price: int | None
    bid_qty: int
    ask_price: int | None
    ask_qty: int
    reason: str = "normal"


@dataclass(slots=True)
class AccountState:
    """Exact fixed-point ledger state for an exchange participant."""

    agent_id: str
    cash_micro: int = 0
    inventory: int = 0
    total_fees_micro: int = 0
    volume_traded: int = 0
    fill_count: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    maker_volume: int = 0
    taker_volume: int = 0
    gross_spread_capture_micro: int = 0

    def apply_fill(self, fill: Fill, is_maker: bool) -> None:
        """Update cash, inventory, and fees with exact integer conservation."""
        side = fill.taker_side.opposite if is_maker else fill.taker_side
        fee_bps = fill.maker_fee_bps if is_maker else fill.taker_fee_bps
        notional_micro = fill.price_ticks * fill.qty * BPS_SCALE
        fee_micro = fill.price_ticks * fill.qty * fee_bps

        if side is Side.BUY:
            self.cash_micro -= notional_micro + fee_micro
            self.inventory += fill.qty
        else:
            self.cash_micro += notional_micro - fee_micro
            self.inventory -= fill.qty

        self.total_fees_micro += fee_micro
        self.volume_traded += fill.qty
        self.fill_count += 1
        if is_maker:
            self.maker_fills += 1
            self.maker_volume += fill.qty
        else:
            self.taker_fills += 1
            self.taker_volume += fill.qty

    def equity_micro(self, mark_price_ticks: float) -> int:
        """Compute mark-to-market equity in integer micro-ticks."""
        mark_scaled = round(mark_price_ticks * BPS_SCALE)
        return self.cash_micro + self.inventory * mark_scaled

    def equity_ticks(self, mark_price_ticks: float) -> float:
        """Compute mark-to-market equity in price ticks."""
        return self.equity_micro(mark_price_ticks) / BPS_SCALE
