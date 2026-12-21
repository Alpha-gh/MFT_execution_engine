"""Real-time public WebSocket market data aggregator (Binance -> Bybit -> Coinbase)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import websockets

logger = logging.getLogger(__name__)


@dataclass
class LiveTickAccumulator:
    """Thread/task-safe accumulator aggregating exchange ticks into 1s snapshots."""

    best_bid: float | None = None
    best_ask: float | None = None
    best_bid_qty: float = 0.0
    best_ask_qty: float = 0.0
    last_price: float | None = None
    high: float | None = None
    low: float | None = None
    volume: float = 0.0
    buy_vol: float = 0.0
    sell_vol: float = 0.0
    trade_count: int = 0
    exchange: str = ""
    last_update_ts: float = field(default_factory=time.monotonic)
    raw_prints: list[tuple[float, float]] = field(default_factory=list)

    def on_book_ticker(
        self,
        bid: float,
        bid_qty: float,
        ask: float,
        ask_qty: float,
        exchange: str,
    ) -> None:
        if bid <= 0.0 or ask <= 0.0:
            return
        self.best_bid = bid
        self.best_bid_qty = max(0.0, bid_qty)
        self.best_ask = ask
        self.best_ask_qty = max(0.0, ask_qty)
        mid = 0.5 * (bid + ask)
        self.last_price = mid
        self.high = mid if self.high is None else max(self.high, mid)
        self.low = mid if self.low is None else min(self.low, mid)
        self.raw_prints.append((bid, 0.0))
        self.raw_prints.append((ask, 0.0))
        self.exchange = exchange
        self.last_update_ts = time.monotonic()

    def on_trade(
        self,
        price: float,
        qty: float,
        is_buyer_maker: bool,
        exchange: str,
    ) -> None:
        if price <= 0.0 or qty <= 0.0:
            return
        self.last_price = price
        self.high = price if self.high is None else max(self.high, price)
        self.low = price if self.low is None else min(self.low, price)
        self.volume += qty
        if is_buyer_maker:
            self.sell_vol += qty
        else:
            self.buy_vol += qty
        self.trade_count += 1
        self.raw_prints.append((price, qty))
        self.exchange = exchange
        self.last_update_ts = time.monotonic()

    def pop_snapshot(self) -> dict[str, Any] | None:
        """Return current 1s snapshot and reset intrabar OHLCV counters."""
        mid: float | None = None
        if self.best_bid is not None and self.best_ask is not None:
            mid = 0.5 * (self.best_bid + self.best_ask)
        elif self.last_price is not None:
            mid = self.last_price

        if mid is None:
            return None

        snap = {
            "mid_price": float(mid),
            "high": float(self.high if self.high is not None else mid),
            "low": float(self.low if self.low is not None else mid),
            "volume": float(self.volume),
            "buy_vol": float(self.buy_vol),
            "sell_vol": float(self.sell_vol),
            "trade_count": int(self.trade_count),
            "best_bid_qty": float(self.best_bid_qty),
            "best_ask_qty": float(self.best_ask_qty),
            "exchange": self.exchange,
            "prints": list(self.raw_prints),
        }
        # Reset intrabar range & volume for the next 1s window
        self.high = mid
        self.low = mid
        self.volume = 0.0
        self.buy_vol = 0.0
        self.sell_vol = 0.0
        self.trade_count = 0
        self.raw_prints.clear()
        return snap


def _coinbase_product(symbol: str) -> str:
    sym = symbol.upper()
    if sym.endswith("USDT"):
        return f"{sym[:-4]}-USD"
    return sym


async def _consume_binance(symbol: str, acc: LiveTickAccumulator) -> None:
    s = symbol.lower()
    url = f"wss://fstream.binance.com/stream?streams={s}@aggTrade/{s}@bookTicker"
    async with websockets.connect(url, open_timeout=8, ping_interval=20, ping_timeout=20) as ws:
        logger.info("Connected to Binance Futures live WS for %s", symbol)
        async for raw in ws:
            msg = json.loads(raw)
            data = msg.get("data", msg)
            ev = data.get("e")
            if ev == "bookTicker":
                acc.on_book_ticker(
                    bid=float(data["b"]),
                    bid_qty=float(data["B"]),
                    ask=float(data["a"]),
                    ask_qty=float(data["A"]),
                    exchange="Binance Futures",
                )
            elif ev == "aggTrade":
                acc.on_trade(
                    price=float(data["p"]),
                    qty=float(data["q"]),
                    is_buyer_maker=bool(data["m"]),
                    exchange="Binance Futures",
                )


async def _consume_bybit(symbol: str, acc: LiveTickAccumulator) -> None:
    sym = symbol.upper()
    url = "wss://stream.bybit.com/v5/public/linear"
    async with websockets.connect(url, open_timeout=8, ping_interval=20, ping_timeout=20) as ws:
        await ws.send(
            json.dumps(
                {"op": "subscribe", "args": [f"publicTrade.{sym}", f"orderbook.1.{sym}"]}
            )
        )
        logger.info("Connected to Bybit Linear live WS for %s", sym)
        async for raw in ws:
            msg = json.loads(raw)
            topic = msg.get("topic", "")
            data = msg.get("data")
            if not data:
                continue
            if topic.startswith("orderbook.1."):
                bids = data.get("b") or []
                asks = data.get("a") or []
                if bids and asks:
                    acc.on_book_ticker(
                        bid=float(bids[0][0]),
                        bid_qty=float(bids[0][1]),
                        ask=float(asks[0][0]),
                        ask_qty=float(asks[0][1]),
                        exchange="Bybit Linear",
                    )
            elif topic.startswith("publicTrade."):
                for tr in data:
                    acc.on_trade(
                        price=float(tr["p"]),
                        qty=float(tr["v"]),
                        is_buyer_maker=(tr.get("S") == "Sell"),
                        exchange="Bybit Linear",
                    )


async def _consume_coinbase(symbol: str, acc: LiveTickAccumulator) -> None:
    prod = _coinbase_product(symbol)
    url = "wss://advanced-trade-ws.coinbase.com"
    async with websockets.connect(url, open_timeout=8, ping_interval=20, ping_timeout=20) as ws:
        await ws.send(
            json.dumps({"type": "subscribe", "product_ids": [prod], "channel": "ticker"})
        )
        await ws.send(
            json.dumps({"type": "subscribe", "product_ids": [prod], "channel": "market_trades"})
        )
        logger.info("Connected to Coinbase live WS (%s) for %s", prod, symbol)
        async for raw in ws:
            msg = json.loads(raw)
            channel = msg.get("channel")
            for ev in msg.get("events", []):
                if channel == "ticker":
                    for tk in ev.get("tickers", []):
                        bid = float(tk.get("best_bid") or tk.get("price") or 0.0)
                        ask = float(tk.get("best_ask") or tk.get("price") or 0.0)
                        if bid > 0.0 and ask > 0.0:
                            acc.on_book_ticker(
                                bid=bid,
                                bid_qty=float(tk.get("best_bid_quantity") or 0.0),
                                ask=ask,
                                ask_qty=float(tk.get("best_ask_quantity") or 0.0),
                                exchange="Coinbase",
                            )
                elif channel == "market_trades":
                    for tr in ev.get("trades", []):
                        acc.on_trade(
                            price=float(tr["price"]),
                            qty=float(tr["size"]),
                            is_buyer_maker=(tr.get("side") == "SELL"),
                            exchange="Coinbase",
                        )


EXCHANGE_CONSUMERS = (
    ("Binance Futures", _consume_binance),
    ("Bybit Linear", _consume_bybit),
    ("Coinbase", _consume_coinbase),
)


async def stream_live_snapshots(
    symbol: str,
    emit_interval_sec: float = 1.0,
) -> AsyncIterator[dict[str, Any]]:
    """Indefinite auto-reconnecting live feed yielding 1s market snapshots or warnings."""
    acc = LiveTickAccumulator()

    async def _feed_worker() -> None:
        while True:
            all_failed = True
            for name, consumer in EXCHANGE_CONSUMERS:
                try:
                    all_failed = False
                    await consumer(symbol, acc)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    all_failed = True
                    logger.warning("%s WS disconnected/unreachable for %s: %s", name, symbol, exc)
                    continue
            if all_failed:
                await asyncio.sleep(2.0)

    worker_task = asyncio.create_task(_feed_worker())
    no_tick_cycles = 0
    try:
        while True:
            await asyncio.sleep(emit_interval_sec)
            if worker_task.done() and not worker_task.cancelled():
                exc = worker_task.exception()
                if exc is not None:
                    logger.warning("Live feed worker exited (%s); restarting...", exc)
                worker_task = asyncio.create_task(_feed_worker())

            snap = acc.pop_snapshot()
            if snap is not None and (time.monotonic() - acc.last_update_ts) < 10.0:
                no_tick_cycles = 0
                yield {"type": "tick", **snap}
            else:
                no_tick_cycles += 1
                if no_tick_cycles >= 3:
                    yield {
                        "type": "warning",
                        "warning": (
                            f"External exchange WebSockets (Binance, Bybit, Coinbase) are "
                            f"unreachable for {symbol}. Retrying connection..."
                        ),
                    }
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except (asyncio.CancelledError, Exception):
            pass
