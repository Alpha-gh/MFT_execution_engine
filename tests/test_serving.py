"""API and WebSocket telemetry tests for FastAPI serving layer."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

import src.serving.app as serving_app
from src.oms.exchange_adapter import BinanceTestnetAdapter
from src.serving.app import app
from src.serving.live_feed import LiveTickAccumulator


def test_binance_base_url_env_override(monkeypatch) -> None:
    """Verify BINANCE_FUTURES_BASE_URL defaults to demo-fapi and supports override."""
    monkeypatch.delenv("BINANCE_FUTURES_BASE_URL", raising=False)
    a_default = BinanceTestnetAdapter(api_key="k", api_secret="s")
    assert a_default.base_url == "https://demo-fapi.binance.com"
    asyncio.run(a_default.close())

    monkeypatch.setenv("BINANCE_FUTURES_BASE_URL", "https://testnet.binancefuture.com/")
    a_custom = BinanceTestnetAdapter(api_key="k", api_secret="s")
    assert a_custom.base_url == "https://testnet.binancefuture.com"
    asyncio.run(a_custom.close())


def test_fastapi_endpoints_and_websocket_stream() -> None:
    """Verify GET /, GET /api/metrics, POST /api/kill-switch, and WS /ws/live."""
    with TestClient(app) as client:
        # 1. GET / and GET /favicon.ico
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert r_home.headers.get("cache-control") == "no-store"
        assert "MFT Alpha" in r_home.text
        assert "Retrain on Live Data" in r_home.text
        assert "data:image/svg+xml" in r_home.text
        assert "LIVE 1 Hz" in r_home.text
        assert "activeOrdersBody" in r_home.text
        assert "recentFillsBody" in r_home.text
        assert "accountSelect" in r_home.text
        assert "customAccountInput" in r_home.text

        r_fav = client.get("/favicon.ico")
        assert r_fav.status_code == 204

        # 2. GET /api/metrics
        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        m_json = r_metrics.json()
        assert {"baselines", "transformer", "ensemble", "execution"} <= set(m_json.keys())

        # 3. POST /api/kill-switch (trip & reset)
        r_trip = client.post("/api/kill-switch", json={"action": "trip", "symbol": "SOLUSDT"})
        assert r_trip.status_code == 200
        assert r_trip.json()["states"]["SOLUSDT"]["kill_switch_tripped"] is True

        r_reset = client.post("/api/kill-switch", json={"action": "reset", "symbol": "SOLUSDT"})
        assert r_reset.status_code == 200
        assert r_reset.json()["states"]["SOLUSDT"]["kill_switch_tripped"] is False

        # 3b. POST /api/account-size (50k)
        r_acct = client.post("/api/account-size", json={"symbol": "SOLUSDT", "account_size_usd": 50000.0})
        assert r_acct.status_code == 200
        sol_cfg = r_acct.json()["updated"]["SOLUSDT"]
        assert sol_cfg["clip_usd"] == 5000.0
        assert sol_cfg["max_inventory_usd"] == 50000.0
        assert sol_cfg["max_drawdown_usd"] == 1000.0

        # 4. WS /ws/live with account_size=50000
        with client.websocket_connect("/ws/live?symbol=SOLUSDT&mode=replay&speed=50&account_size=50000") as ws:
            frame = ws.receive_json()
            required_keys = {
                "timestamp",
                "account_size_usd",
                "clip_usd",
                "max_inventory_usd",
                "max_drawdown_usd",
                "net_pnl_pct",
                "mid_price",
                "bid_quote",
                "ask_quote",
                "mu_bps",
                "sigma_bps",
                "snr",
                "inventory_usd",
                "inventory_pct",
                "open_orders_count",
                "active_orders",
                "recent_fills",
                "psi_score",
                "drift_status",
                "kill_switch_tripped",
                "attribution",
            }
            assert required_keys <= set(frame.keys())
            assert frame["account_size_usd"] == 50000.0
            assert frame["clip_usd"] == 5000.0
            assert frame["max_inventory_usd"] == 50000.0
            assert frame["max_drawdown_usd"] == 1000.0
            if frame["active_orders"]:
                assert abs(frame["active_orders"][0]["notional_usd"] - 5000.0) < 250.0
            assert {
                "net_pnl",
                "spread_capture",
                "directional_alpha",
                "adverse_selection",
                "fees",
            } <= set(frame["attribution"].keys())
            assert frame["kill_switch_tripped"] is False


def test_websocket_live_mode_real_ticks_and_unreachable_warning(monkeypatch) -> None:
    """Verify mode=live emits real-time frames & warnings without falling back to replay."""

    async def _fake_stream(symbol: str, emit_interval_sec: float = 1.0):
        yield {
            "type": "tick",
            "mid_price": 95123.5,
            "high": 95130.0,
            "low": 95115.0,
            "volume": 2.5,
            "buy_vol": 1.5,
            "sell_vol": 1.0,
            "trade_count": 4,
            "best_bid_qty": 3.0,
            "best_ask_qty": 2.0,
            "exchange": "Binance Futures",
        }
        yield {
            "type": "warning",
            "warning": f"External exchange WebSockets unreachable for {symbol}. Retrying...",
        }

    monkeypatch.setattr(serving_app, "stream_live_snapshots", _fake_stream)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live?symbol=BTCUSDT&mode=live") as ws:
            tick_frame = ws.receive_json()
            assert tick_frame["mode"] == "live"
            assert tick_frame["symbol"] == "BTCUSDT"
            assert tick_frame["mid_price"] == 95123.5
            assert tick_frame["exchange"] == "Binance Futures"
            # Verify calibrated 5s sigma is not slammed into the +6.0 log_var clamp (20.09 bps)
            assert tick_frame["sigma_bps"] < 20.0
            # Verify live half-spread is capped <= 15.0 bps around mid/reservation
            if tick_frame["ask_quote"] is not None:
                spread_bps = (tick_frame["ask_quote"] - tick_frame["mid_price"]) / tick_frame["mid_price"] * 1e4
                assert spread_bps <= 16.0
            assert "attribution" in tick_frame

            warn_frame = ws.receive_json()
            assert warn_frame["type"] == "warning"
            assert "unreachable" in warn_frame["warning"].lower()


def test_live_mode_passive_fills_and_resting_persistence(monkeypatch) -> None:
    """Verify raw @aggTrade/@bookTicker prints fill resting orders before 5s re-quoting."""
    acc = LiveTickAccumulator()
    acc.on_book_ticker(99.9, 5.0, 100.1, 5.0, "Binance Futures")
    acc.on_trade(99.8, 1.5, True, "Binance Futures")
    snap = acc.pop_snapshot()
    assert snap is not None
    assert (99.8, 1.5) in snap["prints"]
    assert (99.9, 0.0) in snap["prints"]

    async def _fake_stream(symbol: str, emit_interval_sec: float = 1.0):
        # Frame 0: initial quote placement around 100.0
        yield {
            "type": "tick",
            "mid_price": 100.0,
            "high": 100.0,
            "low": 100.0,
            "volume": 0.0,
            "buy_vol": 0.0,
            "sell_vol": 0.0,
            "trade_count": 0,
            "best_bid_qty": 10.0,
            "best_ask_qty": 10.0,
            "exchange": "Binance Futures",
            "prints": [],
        }
        # Frame 1 (1s later, same 5s bar): aggressive sell trade prints at 98.0 -> fills resting BUY
        yield {
            "type": "tick",
            "mid_price": 100.0,
            "high": 100.0,
            "low": 98.0,
            "volume": 2.0,
            "buy_vol": 0.0,
            "sell_vol": 2.0,
            "trade_count": 1,
            "best_bid_qty": 10.0,
            "best_ask_qty": 10.0,
            "exchange": "Binance Futures",
            "prints": [(98.0, 2.0)],
        }

    monkeypatch.setattr(serving_app, "stream_live_snapshots", _fake_stream)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live?symbol=SOLUSDT&mode=live&account_size=10000") as ws:
            f0 = ws.receive_json()
            assert f0["open_orders_count"] == 2
            resting_bid = f0["bid_quote"]
            resting_ask = f0["ask_quote"]
            assert resting_bid is not None and resting_ask is not None

            f1 = ws.receive_json()
            # Resting BUY filled on 98.0 print; resting SELL persisted untouched (same 5s bar)
            assert len(f1["recent_fills"]) == 1
            assert f1["recent_fills"][0]["side"] == "BUY"
            assert f1["recent_fills"][0]["price"] == resting_bid
            assert f1["inventory_usd"] > 0.0
            assert f1["open_orders_count"] == 1
            assert f1["ask_quote"] == resting_ask


