"""Unified Exchange Execution Adapters (LivePaperAdapter & BinanceTestnetAdapter)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
import urllib.parse
import uuid
from abc import ABC, abstractmethod
from typing import Any

import httpx

from src.oms.order_manager import TokenBucketRateLimiter

logger = logging.getLogger(__name__)

DEFAULT_DEMO_BASE_URL = "https://demo-fapi.binance.com"
TESTNET_BASE_URL = "https://testnet.binancefuture.com"


class BaseExchangeAdapter(ABC):
    """Abstract async exchange execution adapter."""

    @abstractmethod
    async def place_limit_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        price: float,
        qty: float,
    ) -> dict[str, Any]:
        """Submit a passive limit order and return exchange acknowledgment."""

    @abstractmethod
    async def cancel_order(self, client_order_id: str, symbol: str) -> dict[str, Any]:
        """Cancel a resting order by client_order_id."""

    @abstractmethod
    async def cancel_all(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Cancel all open orders (optionally scoped to ``symbol``)."""

    @abstractmethod
    async def get_positions(self) -> dict[str, float]:
        """Return exchange-reported signed base-asset positions per symbol."""

    async def on_market_tick(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> list[dict[str, Any]]:
        """Optional hook for paper-trading fill simulation on incoming market ticks."""
        return []

    async def close(self) -> None:
        """Release underlying network resources if any."""


class LivePaperAdapter(BaseExchangeAdapter):
    """In-process live paper execution adapter simulating fills against real ticks."""

    def __init__(
        self,
        rate_limiter: TokenBucketRateLimiter | None = None,
        maker_fee_bps: float = -0.5,
        taker_fee_bps: float = 4.0,
    ) -> None:
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter()
        self.maker_fee_bps = float(maker_fee_bps)
        self.taker_fee_bps = float(taker_fee_bps)
        self.open_orders: dict[str, dict[str, Any]] = {}
        self.positions: dict[str, float] = {}
        self._seq = 0

    async def place_limit_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        price: float,
        qty: float,
    ) -> dict[str, Any]:
        await self.rate_limiter.acquire(1.0)
        self._seq += 1
        exch_id = f"paper-{self._seq}"
        sym = symbol.upper()
        order_rec = {
            "client_order_id": client_order_id,
            "exchange_order_id": exch_id,
            "symbol": sym,
            "side": side.upper(),
            "price": float(price),
            "qty": float(qty),
            "status": "NEW",
        }
        self.open_orders[client_order_id] = order_rec
        return order_rec

    async def cancel_order(self, client_order_id: str, symbol: str) -> dict[str, Any]:
        await self.rate_limiter.acquire(1.0)
        removed = self.open_orders.pop(client_order_id, None)
        return {
            "client_order_id": client_order_id,
            "symbol": symbol.upper(),
            "status": "CANCELED" if removed is not None else "NOT_FOUND",
        }

    async def cancel_all(self, symbol: str | None = None) -> list[dict[str, Any]]:
        sym = symbol.upper() if symbol is not None else None
        targets = [
            (cid, o["symbol"])
            for cid, o in list(self.open_orders.items())
            if sym is None or o["symbol"] == sym
        ]
        results = []
        for cid, o_sym in targets:
            results.append(await self.cancel_order(cid, o_sym))
        return results

    async def get_positions(self) -> dict[str, float]:
        return dict(self.positions)

    def _match_open_orders(
        self,
        symbol: str,
        low_price: float,
        high_price: float,
    ) -> list[dict[str, Any]]:
        """Match resting paper orders against a price range ``[low_price, high_price]``."""
        sym = symbol.upper()
        fills: list[dict[str, Any]] = []
        fee_mult = self.maker_fee_bps * 1e-4

        for cid in list(self.open_orders.keys()):
            o = self.open_orders[cid]
            if o["symbol"] != sym:
                continue

            is_buy = o["side"] == "BUY"
            triggered = (low_price <= o["price"]) if is_buy else (high_price >= o["price"])
            if not triggered:
                continue

            self.open_orders.pop(cid, None)
            fill_qty = o["qty"]
            fill_price = o["price"]
            notional = fill_qty * fill_price
            fee_usd = notional * fee_mult

            signed_qty = fill_qty if is_buy else -fill_qty
            self.positions[sym] = self.positions.get(sym, 0.0) + signed_qty

            fills.append(
                {
                    "client_order_id": cid,
                    "exchange_order_id": o["exchange_order_id"],
                    "trade_id": f"trd-{uuid.uuid4().hex[:12]}",
                    "symbol": sym,
                    "side": o["side"],
                    "price": fill_price,
                    "qty": fill_qty,
                    "fee_usd": fee_usd,
                }
            )
        return fills

    async def on_price_tick(
        self,
        symbol: str,
        trade_price: float,
        trade_qty: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Check resting paper orders against a single live trade or touch print."""
        if trade_price <= 0.0:
            return []
        return self._match_open_orders(symbol, low_price=trade_price, high_price=trade_price)

    async def on_market_tick(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> list[dict[str, Any]]:
        """Simulate maker fills for resting paper orders on ``symbol``."""
        if volume <= 0.0:
            return []
        return self._match_open_orders(symbol, low_price=low, high_price=high)


class BinanceTestnetAdapter(BaseExchangeAdapter):
    """Binance USD-M Futures Testnet adapter using HMAC-SHA256 signed REST calls."""

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        recv_window: int = 5000,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("BINANCE_TESTNET_API_KEY", "")
        self.api_secret = (
            api_secret if api_secret is not None else os.environ.get("BINANCE_TESTNET_SECRET", "")
        )
        if not self.api_key or not self.api_secret:
            raise RuntimeError(
                "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_SECRET environment variables must be set."
            )

        resolved_url = (
            base_url
            if base_url is not None
            else os.environ.get("BINANCE_FUTURES_BASE_URL", DEFAULT_DEMO_BASE_URL)
        )
        self.base_url = resolved_url.rstrip("/")
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter()
        self.recv_window = int(recv_window)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"X-MBX-APIKEY": self.api_key},
            timeout=httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0),
        )

    def sign_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Attach timestamp, recvWindow, and HMAC-SHA256 signature."""
        signed = dict(params)
        signed.setdefault("recvWindow", self.recv_window)
        signed["timestamp"] = int(time.time() * 1000)
        query_str = urllib.parse.urlencode(signed)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        signed["signature"] = signature
        return signed

    async def place_limit_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        price: float,
        qty: float,
    ) -> dict[str, Any]:
        await self.rate_limiter.acquire(1.0)
        params = self.sign_params(
            {
                "symbol": symbol.upper(),
                "side": side.upper(),
                "type": "LIMIT",
                "timeInForce": "GTX",  # Post-Only maker
                "quantity": f"{qty:.4f}",
                "price": f"{price:.4f}",
                "newClientOrderId": client_order_id,
            }
        )
        resp = await self._client.post("/fapi/v1/order", params=params)
        resp.raise_for_status()
        data = resp.json()
        return {
            "client_order_id": data.get("clientOrderId", client_order_id),
            "exchange_order_id": str(data.get("orderId", "")),
            "symbol": data.get("symbol", symbol.upper()),
            "side": data.get("side", side.upper()),
            "price": float(data.get("price", price)),
            "qty": float(data.get("origQty", qty)),
            "status": data.get("status", "NEW"),
        }

    async def cancel_order(self, client_order_id: str, symbol: str) -> dict[str, Any]:
        await self.rate_limiter.acquire(1.0)
        params = self.sign_params(
            {
                "symbol": symbol.upper(),
                "origClientOrderId": client_order_id,
            }
        )
        resp = await self._client.delete("/fapi/v1/order", params=params)
        resp.raise_for_status()
        data = resp.json()
        return {
            "client_order_id": data.get("clientOrderId", client_order_id),
            "symbol": data.get("symbol", symbol.upper()),
            "status": data.get("status", "CANCELED"),
        }

    async def cancel_all(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if symbol is None:
            return []
        await self.rate_limiter.acquire(1.0)
        params = self.sign_params({"symbol": symbol.upper()})
        resp = await self._client.delete("/fapi/v1/allOpenOrders", params=params)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else [data]

    async def get_positions(self) -> dict[str, float]:
        await self.rate_limiter.acquire(1.0)
        params = self.sign_params({})
        resp = await self._client.get("/fapi/v2/positionRisk", params=params)
        resp.raise_for_status()
        positions: dict[str, float] = {}
        for item in resp.json():
            amt = float(item.get("positionAmt", 0.0))
            if abs(amt) > 0.0:
                positions[item["symbol"].upper()] = amt
        return positions

    async def close(self) -> None:
        await self._client.aclose()
