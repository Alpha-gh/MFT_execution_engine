"""Live 5-second Bar Recorder with full historical feature-schema parity."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

logger = logging.getLogger(__name__)

BAR_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "vwap": pl.Float64,
    "volume": pl.Float64,
    "buy_vol": pl.Float64,
    "sell_vol": pl.Float64,
    "trade_count": pl.Float64,
    "bid_depth_1pct": pl.Float64,
    "ask_depth_1pct": pl.Float64,
    "bid_depth_2pct": pl.Float64,
    "ask_depth_2pct": pl.Float64,
    "sum_open_interest_value": pl.Float64,
    "count_toptrader_long_short_ratio": pl.Float64,
}


def _floor_5s_ms(ts: datetime) -> int:
    utc_ts = ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    ms = int(utc_ts.timestamp() * 1000.0)
    return (ms // 5000) * 5000


class LiveBarRecorder:
    """Aggregates live 1s snapshots + periodic REST depth/OI/LS into 5s Parquet bars."""

    def __init__(
        self,
        symbol: str,
        output_dir: Path = Path("data/live"),
        poll_interval_sec: float = 15.0,
        flush_interval_sec: float = 60.0,
        rest_base_url: str = "https://fapi.binance.com",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.symbol = symbol.upper()
        self.output_dir = output_dir
        self.parquet_path = output_dir / f"{self.symbol}_live.parquet"
        self.poll_interval_sec = float(poll_interval_sec)
        self.flush_interval_sec = float(flush_interval_sec)
        self.rest_base_url = rest_base_url.rstrip("/")

        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.rest_base_url,
            timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
        )

        # Last-known REST microstructure metrics (graceful fallback on rate limit)
        self.bid_depth_1pct: float = 0.0
        self.ask_depth_1pct: float = 0.0
        self.bid_depth_2pct: float = 0.0
        self.ask_depth_2pct: float = 0.0
        self.sum_open_interest_value: float = 0.0
        self.count_toptrader_long_short_ratio: float = 1.0

        self._last_poll_ts: float = 0.0
        self._last_flush_ts: float = time.monotonic()

        self._cur_bucket_ms: int | None = None
        self._cur_open: float = 0.0
        self._cur_high: float = 0.0
        self._cur_low: float = 0.0
        self._cur_close: float = 0.0
        self._cur_notional: float = 0.0
        self._cur_volume: float = 0.0
        self._cur_buy_vol: float = 0.0
        self._cur_sell_vol: float = 0.0
        self._cur_trade_count: float = 0.0
        self._completed_rows: list[dict[str, Any]] = []

    def _finalize_bucket(self, bucket_ms: int, close_fill: bool = False) -> dict[str, Any]:
        ts_dt = datetime.fromtimestamp(bucket_ms / 1000.0, tz=timezone.utc)
        if close_fill:
            c = self._cur_close
            return {
                "timestamp": ts_dt,
                "open": c,
                "high": c,
                "low": c,
                "close": c,
                "vwap": c,
                "volume": 0.0,
                "buy_vol": 0.0,
                "sell_vol": 0.0,
                "trade_count": 0.0,
                "bid_depth_1pct": self.bid_depth_1pct,
                "ask_depth_1pct": self.ask_depth_1pct,
                "bid_depth_2pct": self.bid_depth_2pct,
                "ask_depth_2pct": self.ask_depth_2pct,
                "sum_open_interest_value": self.sum_open_interest_value,
                "count_toptrader_long_short_ratio": self.count_toptrader_long_short_ratio,
            }

        vwap = (
            self._cur_notional / self._cur_volume
            if self._cur_volume > 0.0
            else self._cur_close
        )
        return {
            "timestamp": ts_dt,
            "open": self._cur_open,
            "high": self._cur_high,
            "low": self._cur_low,
            "close": self._cur_close,
            "vwap": vwap,
            "volume": self._cur_volume,
            "buy_vol": self._cur_buy_vol,
            "sell_vol": self._cur_sell_vol,
            "trade_count": self._cur_trade_count,
            "bid_depth_1pct": self.bid_depth_1pct,
            "ask_depth_1pct": self.ask_depth_1pct,
            "bid_depth_2pct": self.bid_depth_2pct,
            "ask_depth_2pct": self.ask_depth_2pct,
            "sum_open_interest_value": self.sum_open_interest_value,
            "count_toptrader_long_short_ratio": self.count_toptrader_long_short_ratio,
        }

    def record_snapshot(
        self,
        snap: dict[str, Any],
        ts: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Ingest a 1s live tick snapshot into the 5-second bar aggregator.

        Returns a list of newly finalized 5-second bar dicts (empty while inside
        the current 5-second bucket).
        """
        mid = float(snap["mid_price"])
        hi = float(snap.get("high", mid))
        lo = float(snap.get("low", mid))
        vol = float(snap.get("volume", 0.0))
        buy_v = float(snap.get("buy_vol", 0.0))
        sell_v = float(snap.get("sell_vol", 0.0))
        t_cnt = float(snap.get("trade_count", 0.0))

        # Update fallback depth from L1 book if REST hasn't populated yet
        if self.bid_depth_1pct == 0.0 and snap.get("best_bid_qty", 0.0) > 0.0:
            self.bid_depth_1pct = float(snap["best_bid_qty"])
            self.bid_depth_2pct = float(snap["best_bid_qty"])
        if self.ask_depth_1pct == 0.0 and snap.get("best_ask_qty", 0.0) > 0.0:
            self.ask_depth_1pct = float(snap["best_ask_qty"])
            self.ask_depth_2pct = float(snap["best_ask_qty"])

        bucket_ms = _floor_5s_ms(ts or datetime.now(timezone.utc))

        if self._cur_bucket_ms is None:
            self._cur_bucket_ms = bucket_ms
            self._cur_open = mid
            self._cur_high = max(hi, mid)
            self._cur_low = min(lo, mid)
            self._cur_close = mid
            self._cur_notional = mid * vol
            self._cur_volume = vol
            self._cur_buy_vol = buy_v
            self._cur_sell_vol = sell_v
            self._cur_trade_count = t_cnt
            return []

        newly_completed: list[dict[str, Any]] = []
        if bucket_ms > self._cur_bucket_ms:
            fin = self._finalize_bucket(self._cur_bucket_ms)
            self._completed_rows.append(fin)
            newly_completed.append(fin)
            # Forward-fill any skipped 5s intervals (up to 60 bars = 5m safety cap)
            gap_ms = self._cur_bucket_ms + 5000
            max_gap = min(bucket_ms, self._cur_bucket_ms + 60 * 5000)
            while gap_ms < max_gap:
                gap_bar = self._finalize_bucket(gap_ms, close_fill=True)
                self._completed_rows.append(gap_bar)
                newly_completed.append(gap_bar)
                gap_ms += 5000

            self._cur_bucket_ms = bucket_ms
            self._cur_open = mid
            self._cur_high = max(hi, mid)
            self._cur_low = min(lo, mid)
            self._cur_close = mid
            self._cur_notional = mid * vol
            self._cur_volume = vol
            self._cur_buy_vol = buy_v
            self._cur_sell_vol = sell_v
            self._cur_trade_count = t_cnt
        else:
            self._cur_high = max(self._cur_high, hi, mid)
            self._cur_low = min(self._cur_low, lo, mid)
            self._cur_close = mid
            self._cur_notional += mid * vol
            self._cur_volume += vol
            self._cur_buy_vol += buy_v
            self._cur_sell_vol += sell_v
            self._cur_trade_count += t_cnt
        return newly_completed

    async def poll_rest_metrics(self, mid_price: float, force: bool = False) -> None:
        """Poll public Binance Futures depth, open interest, and top-trader LS ratio."""
        now = time.monotonic()
        if not force and (now - self._last_poll_ts) < self.poll_interval_sec:
            return
        self._last_poll_ts = now

        # 1. Orderbook depth (±1% / ±2%)
        try:
            r_depth = await self._client.get(
                "/fapi/v1/depth", params={"symbol": self.symbol, "limit": 50}
            )
            if r_depth.status_code == 200:
                payload = r_depth.json()
                bids = payload.get("bids", [])
                asks = payload.get("asks", [])
                ref_mid = mid_price
                if bids and asks:
                    ref_mid = 0.5 * (float(bids[0][0]) + float(asks[0][0]))
                if ref_mid > 0.0:
                    self.bid_depth_1pct = sum(
                        float(q) for p, q in bids if float(p) >= ref_mid * 0.99
                    )
                    self.bid_depth_2pct = sum(
                        float(q) for p, q in bids if float(p) >= ref_mid * 0.98
                    )
                    self.ask_depth_1pct = sum(
                        float(q) for p, q in asks if float(p) <= ref_mid * 1.01
                    )
                    self.ask_depth_2pct = sum(
                        float(q) for p, q in asks if float(p) <= ref_mid * 1.02
                    )
        except Exception as exc:
            logger.debug("Depth poll fallback (%s): %s", self.symbol, exc)

        # 2. Open Interest
        try:
            r_oi = await self._client.get(
                "/fapi/v1/openInterest", params={"symbol": self.symbol}
            )
            if r_oi.status_code == 200:
                oi_qty = float(r_oi.json().get("openInterest", 0.0))
                if oi_qty > 0.0 and mid_price > 0.0:
                    self.sum_open_interest_value = oi_qty * mid_price
        except Exception as exc:
            logger.debug("OpenInterest poll fallback (%s): %s", self.symbol, exc)

        # 3. Top-Trader Long/Short Account Ratio
        try:
            r_ls = await self._client.get(
                "/futures/data/topLongShortAccountRatio",
                params={"symbol": self.symbol, "period": "5m", "limit": 1},
            )
            if r_ls.status_code == 200:
                arr = r_ls.json()
                if isinstance(arr, list) and arr:
                    self.count_toptrader_long_short_ratio = float(
                        arr[-1].get("longShortRatio", self.count_toptrader_long_short_ratio)
                    )
        except Exception as exc:
            logger.debug("TopTrader LS poll fallback (%s): %s", self.symbol, exc)

    def flush(self, include_current: bool = False) -> int:
        """Flush buffered completed 5s bars to ``data/live/{SYMBOL}_live.parquet``."""
        rows = list(self._completed_rows)
        self._completed_rows.clear()
        if include_current and self._cur_bucket_ms is not None:
            rows.append(self._finalize_bucket(self._cur_bucket_ms))
            self._cur_bucket_ms = None

        self._last_flush_ts = time.monotonic()
        if not rows:
            return 0

        new_df = pl.DataFrame(rows, schema=BAR_SCHEMA)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if self.parquet_path.exists():
            existing = pl.read_parquet(self.parquet_path).cast(BAR_SCHEMA)
            merged = (
                pl.concat([existing, new_df], how="vertical")
                .unique(subset=["timestamp"], keep="last")
                .sort("timestamp")
            )
        else:
            merged = new_df.unique(subset=["timestamp"], keep="last").sort("timestamp")

        tmp_path = self.parquet_path.with_suffix(".parquet.tmp")
        merged.write_parquet(tmp_path, compression="zstd")
        tmp_path.replace(self.parquet_path)
        logger.info("Flushed %d live bars (total=%d) to %s", len(rows), len(merged), self.parquet_path)
        return len(rows)

    def maybe_flush(self) -> int:
        """Flush if ``flush_interval_sec`` has elapsed since last flush."""
        if (time.monotonic() - self._last_flush_ts) >= self.flush_interval_sec:
            return self.flush(include_current=False)
        return 0

    async def close(self) -> int:
        """Flush any remaining bar and release the HTTP client."""
        flushed = self.flush(include_current=True)
        if self._owns_client:
            await self._client.aclose()
        return flushed
