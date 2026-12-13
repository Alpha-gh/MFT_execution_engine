"""Deterministic Order Management System (FSM), Rate Limiter, and Position Tracker."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class InvalidOrderTransitionError(RuntimeError):
    """Raised when attempting an illegal OrderState FSM transition."""


class OrderState(str, Enum):
    """Deterministic finite-state machine states for an order."""

    PENDING_NEW = "PENDING_NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


TERMINAL_STATES: frozenset[OrderState] = frozenset(
    {OrderState.FILLED, OrderState.CANCELED, OrderState.REJECTED}
)

ALLOWED_TRANSITIONS: dict[OrderState, frozenset[OrderState]] = {
    OrderState.PENDING_NEW: frozenset(
        {
            OrderState.OPEN,
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.CANCELED,
            OrderState.REJECTED,
        }
    ),
    OrderState.OPEN: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.CANCELED,
            OrderState.REJECTED,
        }
    ),
    OrderState.PARTIALLY_FILLED: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.CANCELED,
        }
    ),
    OrderState.PENDING_CANCEL: frozenset(
        {
            OrderState.CANCELED,
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
        }
    ),
    OrderState.FILLED: frozenset(),
    OrderState.CANCELED: frozenset(),
    OrderState.REJECTED: frozenset(),
}


@dataclass
class Order:
    """Idempotent order record managed by the OMS finite-state machine."""

    client_order_id: str
    symbol: str
    side: str  # "BUY" or "SELL"
    price: float
    qty: float
    filled_qty: float = 0.0
    state: OrderState = OrderState.PENDING_NEW
    exchange_order_id: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    processed_trade_ids: set[str] = field(default_factory=set)

    @property
    def remaining_qty(self) -> float:
        return max(0.0, self.qty - self.filled_qty)

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def is_active(self) -> bool:
        return self.state in {
            OrderState.PENDING_NEW,
            OrderState.OPEN,
            OrderState.PARTIALLY_FILLED,
            OrderState.PENDING_CANCEL,
        }


@dataclass
class Position:
    """Live per-symbol position and PnL tracker."""

    symbol: str
    qty: float = 0.0
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    def apply_fill(self, side: str, fill_qty: float, fill_price: float, fee_usd: float = 0.0) -> None:
        """Update position qty, average entry price, and realized PnL on fill."""
        if fill_qty <= 0.0:
            return
        signed_fill = fill_qty if side.upper() == "BUY" else -fill_qty
        self.realized_pnl -= fee_usd

        if abs(self.qty) < 1e-12:
            self.qty = signed_fill
            self.avg_entry_price = fill_price
            return

        if (self.qty > 0 and signed_fill > 0) or (self.qty < 0 and signed_fill < 0):
            new_qty = self.qty + signed_fill
            self.avg_entry_price = (
                abs(self.qty) * self.avg_entry_price + abs(signed_fill) * fill_price
            ) / abs(new_qty)
            self.qty = new_qty
            return

        # Reducing, closing, or flipping position
        closed_qty = min(abs(self.qty), abs(signed_fill))
        pos_sign = 1.0 if self.qty > 0 else -1.0
        self.realized_pnl += closed_qty * (fill_price - self.avg_entry_price) * pos_sign
        new_qty = self.qty + signed_fill

        if abs(new_qty) < 1e-12:
            self.qty = 0.0
            self.avg_entry_price = 0.0
        elif (new_qty > 0 and self.qty < 0) or (new_qty < 0 and self.qty > 0):
            self.qty = new_qty
            self.avg_entry_price = fill_price
        else:
            self.qty = new_qty

    def update_mark(self, mark_price: float) -> None:
        """Recompute unrealized PnL at ``mark_price``."""
        if abs(self.qty) < 1e-12:
            self.unrealized_pnl = 0.0
        else:
            self.unrealized_pnl = self.qty * (mark_price - self.avg_entry_price)


class TokenBucketRateLimiter:
    """Async token-bucket rate limiter to prevent exchange API throttling."""

    def __init__(self, rate_per_sec: float = 10.0, burst: int = 20) -> None:
        if rate_per_sec <= 0.0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")
        if burst <= 0:
            raise ValueError(f"burst must be positive, got {burst}")
        self.rate_per_sec = float(rate_per_sec)
        self.burst = float(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> float:
        """Acquire ``tokens``, sleeping asynchronously if bucket is depleted.

        Returns the wait time in seconds incurred by this call.
        """
        if tokens <= 0.0:
            return 0.0

        async with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now

            self._tokens -= tokens
            if self._tokens >= 0.0:
                wait_sec = 0.0
            else:
                wait_sec = (-self._tokens) / self.rate_per_sec

        if wait_sec > 0.0:
            await asyncio.sleep(wait_sec)
        return wait_sec


class OrderManager:
    """Deterministic OMS enforcing legal OrderState transitions and position tracking."""

    def __init__(self, rate_limiter: TokenBucketRateLimiter | None = None) -> None:
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter()
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}

    def get_position(self, symbol: str) -> Position:
        sym = symbol.upper()
        if sym not in self.positions:
            self.positions[sym] = Position(symbol=sym)
        return self.positions[sym]

    def create_order(
        self,
        symbol: str,
        side: str,
        price: float,
        qty: float,
        client_order_id: str | None = None,
    ) -> Order:
        """Create an idempotent PENDING_NEW order."""
        cid = client_order_id or f"mft-{symbol.lower()}-{uuid.uuid4().hex[:12]}"
        if cid in self.orders:
            return self.orders[cid]

        order = Order(
            client_order_id=cid,
            symbol=symbol.upper(),
            side=side.upper(),
            price=float(price),
            qty=float(qty),
            state=OrderState.PENDING_NEW,
        )
        self.orders[cid] = order
        return order

    def transition_order(
        self,
        client_order_id: str,
        new_state: OrderState,
        exchange_order_id: str | None = None,
    ) -> Order:
        """Transition an order strictly along legal FSM edges."""
        if client_order_id not in self.orders:
            raise KeyError(f"Unknown client_order_id: {client_order_id}")

        order = self.orders[client_order_id]
        allowed = ALLOWED_TRANSITIONS[order.state]
        if new_state not in allowed:
            raise InvalidOrderTransitionError(
                f"Illegal transition {order.state.value} -> {new_state.value} "
                f"for order {client_order_id}"
            )

        order.state = new_state
        if exchange_order_id is not None:
            order.exchange_order_id = exchange_order_id
        order.updated_at = time.time()
        return order

    def apply_fill(
        self,
        client_order_id: str,
        fill_qty: float,
        fill_price: float,
        trade_id: str | None = None,
        fee_usd: float = 0.0,
    ) -> tuple[Order, bool]:
        """Apply an execution fill idempotently.

        Duplicate ``trade_id`` reports or duplicate fills on already-FILLED orders
        are ignored safely and return ``(order, False)``.
        """
        if client_order_id not in self.orders:
            raise KeyError(f"Unknown client_order_id: {client_order_id}")

        order = self.orders[client_order_id]

        # Idempotent duplicate fill detection
        if trade_id is not None and trade_id in order.processed_trade_ids:
            logger.debug("Ignoring duplicate trade_id=%s for %s", trade_id, client_order_id)
            return order, False

        if order.state == OrderState.FILLED:
            logger.debug("Ignoring duplicate fill on already FILLED order %s", client_order_id)
            return order, False

        if order.state in {OrderState.CANCELED, OrderState.REJECTED}:
            raise InvalidOrderTransitionError(
                f"Cannot apply fill to terminal order in state {order.state.value}"
            )

        if fill_qty <= 0.0:
            return order, False

        effective_fill = min(float(fill_qty), order.remaining_qty)
        if effective_fill <= 1e-12:
            return order, False

        order.filled_qty += effective_fill
        if trade_id is not None:
            order.processed_trade_ids.add(trade_id)

        target_state = (
            OrderState.FILLED if order.remaining_qty <= 1e-10 else OrderState.PARTIALLY_FILLED
        )
        self.transition_order(client_order_id, target_state)

        pos = self.get_position(order.symbol)
        pos.apply_fill(order.side, effective_fill, float(fill_price), fee_usd=float(fee_usd))
        return order, True

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        """Return all active (non-terminal) orders, optionally filtered by symbol."""
        sym = symbol.upper() if symbol is not None else None
        return [
            o
            for o in self.orders.values()
            if o.is_active and (sym is None or o.symbol == sym)
        ]

    def total_equity_pnl(self) -> float:
        """Sum realized and unrealized PnL across all tracked positions."""
        return float(sum(p.realized_pnl + p.unrealized_pnl for p in self.positions.values()))

    def reconcile(
        self,
        exchange_positions: dict[str, float],
        tol: float = 1e-8,
    ) -> dict[str, dict[str, float]]:
        """Detect and log any inventory drift between local OMS and exchange."""
        drifts: dict[str, dict[str, float]] = {}
        all_symbols = set(self.positions.keys()) | {s.upper() for s in exchange_positions.keys()}

        for sym in sorted(all_symbols):
            local_qty = self.positions[sym].qty if sym in self.positions else 0.0
            exch_qty = float(exchange_positions.get(sym, 0.0))
            diff = local_qty - exch_qty
            if abs(diff) > tol:
                logger.warning(
                    "Position drift detected for %s: local=%.6f, exchange=%.6f, diff=%.6f",
                    sym,
                    local_qty,
                    exch_qty,
                    diff,
                )
                drifts[sym] = {
                    "local_qty": local_qty,
                    "exchange_qty": exch_qty,
                    "drift": diff,
                }
        return drifts
