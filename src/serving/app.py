"""FastAPI WebSocket Telemetry, Risk Control, and PnL Attribution Server."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.models.baselines import HORIZON_NAMES, fit_predict_baselines
from src.models.dataset import DEFAULT_SYMBOLS, build_purged_splits, detect_feature_columns
from src.models.ensemble import ENSEMBLE_COMPONENTS
from src.models.train import load_transformer_from_checkpoint, predict_dataset
from src.oms.exchange_adapter import LivePaperAdapter
from src.oms.order_manager import (
    InvalidOrderTransitionError,
    OrderManager,
    OrderState,
    TokenBucketRateLimiter,
)
from src.oms.risk_guard import DriftStatus, FeatureDriftMonitor, RiskGuard

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
RESULTS_DIR = Path("results")
DATA_FEATURES_DIR = Path("data/features")
CHECKPOINT_PATH = Path("checkpoints/mft_distributional_best.pt")


class KillSwitchRequest(BaseModel):
    action: Literal["trip", "reset"]
    symbol: str = "SOLUSDT"


@dataclass
class SymbolRuntime:
    symbol: str
    controller: AvellanedaStoikovController
    order_manager: OrderManager
    risk_guard: RiskGuard
    drift_monitor: FeatureDriftMonitor
    adapter: LivePaperAdapter
    timestamps: list[str]
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    mu_120s: np.ndarray
    sigma_30s: np.ndarray
    sigma_120s: np.ndarray
    features: np.ndarray


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_symbol_runtimes() -> dict[str, SymbolRuntime]:
    """Load models, calibrated controllers, and Test split replay buffers."""
    runtimes: dict[str, SymbolRuntime] = {}
    exec_attr = _load_json_if_exists(RESULTS_DIR / "execution_attribution.json")
    ens_data = _load_json_if_exists(RESULTS_DIR / "ensemble_alpha_metrics.json")

    weights = [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]
    if "weights" in ens_data:
        weights = [
            np.array([ens_data["weights"][h][k] for k in ENSEMBLE_COMPONENTS], dtype=np.float64)
            for h in HORIZON_NAMES
        ]

    available_symbols = [
        sym for sym in DEFAULT_SYMBOLS if (DATA_FEATURES_DIR / f"{sym}_mft.parquet").exists()
    ]
    if not available_symbols or not CHECKPOINT_PATH.exists():
        logger.warning("Feature parquets or checkpoint missing; starting with empty runtimes.")
        return runtimes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)

    splits = build_purged_splits(symbols=available_symbols, features_dir=DATA_FEATURES_DIR)
    baseline_preds = fit_predict_baselines(splits)
    model, _ = load_transformer_from_checkpoint(CHECKPOINT_PATH, device=device)

    for sym in available_symbols:
        cal = exec_attr.get("calibrated_params", {}).get(sym, {})
        controller = AvellanedaStoikovController(
            gamma=float(cal.get("gamma", 0.15)),
            kappa=1.5,
            horizon_sec=120.0,
            min_half_spread_bps=float(cal.get("base_min_half_spread_bps", 4.0)),
            max_inventory_usd=10000.0,
            clip_usd=1000.0,
            snr_gate=0.20,
            pull_snr_threshold=float(cal.get("pull_snr_threshold", 0.25)),
            vol_spread_mult=float(cal.get("vol_spread_mult", 0.50)),
        )

        te_ds = splits.test_by_symbol[sym]
        _, tf_mu, tf_sig = predict_dataset(model, te_ds, device=device)
        ridge_te = baseline_preds["ridge"]["test_by_symbol"][sym]
        lgbm_te = baseline_preds["lightgbm"]["test_by_symbol"][sym]

        mu_120s = (
            weights[1][0] * ridge_te[:, 1]
            + weights[1][1] * lgbm_te[:, 1]
            + weights[1][2] * tf_mu[:, 1]
        ).astype(np.float64)

        parquet_path = DATA_FEATURES_DIR / f"{sym}_mft.parquet"
        df = pl.read_parquet(parquet_path).sort("timestamp").slice(720)
        test_start = int(0.85 * len(df)) + 72
        test_df = df.slice(test_start + 72 - 1)
        feat_cols = detect_feature_columns(df)

        rate_limiter = TokenBucketRateLimiter(rate_per_sec=100.0, burst=200)
        runtimes[sym] = SymbolRuntime(
            symbol=sym,
            controller=controller,
            order_manager=OrderManager(rate_limiter=rate_limiter),
            risk_guard=RiskGuard(
                max_notional_usd=controller.max_inventory_usd,
                max_order_notional_usd=2000.0,
                max_drawdown_pct=2.0,
                price_collar_bps=200.0,
                heartbeat_timeout_sec=15.0,
                initial_capital_usd=controller.max_inventory_usd,
            ),
            drift_monitor=FeatureDriftMonitor.from_parquet(parquet_path),
            adapter=LivePaperAdapter(rate_limiter=rate_limiter, maker_fee_bps=-0.5),
            timestamps=[str(ts) for ts in test_df["timestamp"].to_list()],
            high=test_df["high"].to_numpy().astype(np.float64),
            low=test_df["low"].to_numpy().astype(np.float64),
            close=test_df["close"].to_numpy().astype(np.float64),
            volume=test_df["volume"].to_numpy().astype(np.float64),
            mu_120s=mu_120s,
            sigma_30s=tf_sig[:, 0].astype(np.float64),
            sigma_120s=tf_sig[:, 1].astype(np.float64),
            features=np.nan_to_num(
                test_df.select(feat_cols).to_numpy().astype(np.float64),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            ),
        )
        logger.info("Initialized runtime for %s (%d test bars)", sym, len(test_df))

    return runtimes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle loading models, configs, OMS, and RiskGuard."""
    app.state.runtimes = await asyncio.to_thread(_build_symbol_runtimes)
    yield
    for rt in getattr(app.state, "runtimes", {}).values():
        await rt.adapter.close()


app = FastAPI(
    title="MFT Alpha & Stochastic Execution Telemetry Server",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def serve_dashboard() -> FileResponse:
    """Serve the interactive dark-mode institutional trading terminal UI."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(INDEX_HTML_PATH)


@app.get("/api/metrics")
async def get_metrics() -> dict[str, Any]:
    """Return combined offline benchmark and execution attribution metrics."""
    return {
        "baselines": _load_json_if_exists(RESULTS_DIR / "baseline_alpha_metrics.json"),
        "transformer": _load_json_if_exists(RESULTS_DIR / "transformer_alpha_metrics.json"),
        "ensemble": _load_json_if_exists(RESULTS_DIR / "ensemble_alpha_metrics.json"),
        "execution": _load_json_if_exists(RESULTS_DIR / "execution_attribution.json"),
    }


@app.post("/api/kill-switch")
async def control_kill_switch(req: KillSwitchRequest) -> dict[str, Any]:
    """Manually trip or reset the RiskGuard KillSwitch for a symbol (or ALL)."""
    runtimes: dict[str, SymbolRuntime] = getattr(app.state, "runtimes", {})
    sym = req.symbol.upper()
    targets = list(runtimes.values()) if sym == "ALL" else ([runtimes[sym]] if sym in runtimes else [])

    if not targets:
        raise HTTPException(status_code=404, detail=f"Symbol runtime not found: {sym}")

    results: dict[str, Any] = {}
    for rt in targets:
        if req.action == "trip":
            rt.risk_guard.kill_switch.trip("manual_dashboard_trigger")
            await rt.adapter.cancel_all(rt.symbol)
            for order in rt.order_manager.get_open_orders(rt.symbol):
                try:
                    if order.state != OrderState.PENDING_CANCEL:
                        rt.order_manager.transition_order(order.client_order_id, OrderState.PENDING_CANCEL)
                    rt.order_manager.transition_order(order.client_order_id, OrderState.CANCELED)
                except InvalidOrderTransitionError:
                    pass
        else:
            rt.risk_guard.kill_switch.reset()
            rt.risk_guard.record_heartbeat()

        results[rt.symbol] = {
            "kill_switch_tripped": rt.risk_guard.kill_switch.tripped,
            "reason": rt.risk_guard.kill_switch.reason,
        }

    return {"action": req.action, "symbol": sym, "states": results}


@app.websocket("/ws/live")
async def websocket_live(
    websocket: WebSocket,
    symbol: str = Query(default="SOLUSDT"),
    mode: str = Query(default="replay"),
    speed: int = Query(default=10, ge=1, le=50),
) -> None:
    """Stream live/replayed 5s telemetry, quotes, PSI drift, and PnL attribution."""
    await websocket.accept()
    runtimes: dict[str, SymbolRuntime] = getattr(app.state, "runtimes", {})
    sym = symbol.upper()
    if sym not in runtimes:
        await websocket.send_json({"error": f"Unknown symbol {sym}"})
        await websocket.close(code=1008)
        return

    rt = runtimes[sym]
    # Fresh per-session OMS/Adapter/RiskGuard state (preserving manual kill_switch if tripped)
    rate_limiter = TokenBucketRateLimiter(rate_per_sec=200.0, burst=400)
    om = OrderManager(rate_limiter=rate_limiter)
    adapter = LivePaperAdapter(rate_limiter=rate_limiter, maker_fee_bps=-0.5)
    guard = rt.risk_guard
    guard.record_heartbeat()

    n_bars = len(rt.close)
    psi_window = 4320
    start_idx = max(0, n_bars - 2000) if mode == "live" else min(psi_window, max(0, n_bars - 500))

    spread_capture = 0.0
    fees_total = 0.0
    adverse_selection = 0.0
    pending_adv_fills: list[tuple[int, float, float]] = []  # (bar_idx, signed_qty, fill_mid)
    sleep_sec = 1.0 / float(max(1, min(50, speed)))

    try:
        for t in range(start_idx, n_bars):
            mid = float(rt.close[t])
            hi = float(rt.high[t])
            lo = float(rt.low[t])
            vol = float(rt.volume[t])

            # 1. Process incoming fills
            tick_fills = await adapter.on_market_tick(sym, hi, lo, mid, vol)
            for fill in tick_fills:
                _, applied = om.apply_fill(
                    client_order_id=fill["client_order_id"],
                    fill_qty=fill["qty"],
                    fill_price=fill["price"],
                    trade_id=fill["trade_id"],
                    fee_usd=fill["fee_usd"],
                )
                if applied:
                    side_sign = 1.0 if fill["side"] == "BUY" else -1.0
                    fill_qty = float(fill["qty"])
                    fill_price = float(fill["price"])
                    fees_total += float(fill["fee_usd"])
                    spread_capture += fill_qty * (
                        (mid - fill_price) if side_sign > 0 else (fill_price - mid)
                    )
                    pending_adv_fills.append((t, side_sign * fill_qty, mid))

            # Settle 6-bar (30s) adverse selection on matured fills
            still_pending = []
            for f_bar, s_qty, f_mid in pending_adv_fills:
                if t - f_bar >= 6:
                    drift_30s = s_qty * (mid - f_mid)
                    if drift_30s < 0.0:
                        adverse_selection += drift_30s
                else:
                    still_pending.append((f_bar, s_qty, f_mid))
            pending_adv_fills = still_pending

            # 2. Mark-to-market & RiskGuard
            pos = om.get_position(sym)
            pos.update_mark(mid)
            net_pnl = om.total_equity_pnl()
            guard.record_heartbeat()
            guard.update_equity(net_pnl)

            # 3. PSI Drift Check
            w_start = max(0, t - psi_window + 1)
            drift_rep = rt.drift_monitor.evaluate(rt.features[w_start : t + 1])

            mu_bps = float(rt.mu_120s[t])
            sigma_bps = float(rt.sigma_120s[t])
            sigma_30 = float(rt.sigma_30s[t])
            inv_usd = pos.qty * mid
            inv_pct = (inv_usd / rt.controller.max_inventory_usd) * 100.0
            norm_q = max(-1.0, min(1.0, inv_usd / rt.controller.max_inventory_usd))

            bid_q: float | None = None
            ask_q: float | None = None
            snr = abs(mu_bps) / max(sigma_bps, 1e-8)

            # Cancel prior open quotes
            for order in om.get_open_orders(sym):
                try:
                    if order.state != OrderState.PENDING_CANCEL:
                        om.transition_order(order.client_order_id, OrderState.PENDING_CANCEL)
                    await adapter.cancel_order(order.client_order_id, sym)
                    om.transition_order(order.client_order_id, OrderState.CANCELED)
                except InvalidOrderTransitionError:
                    pass

            if not guard.kill_switch.tripped and drift_rep.status != DriftStatus.DRIFT_HALT:
                quote = rt.controller.quote(
                    mid_price=mid,
                    mu_bps=mu_bps,
                    sigma_bps=sigma_bps,
                    norm_inventory=norm_q,
                    sigma_30s_bps=sigma_30,
                )
                bid_q, ask_q = quote.bid_quote, quote.ask_quote
                if drift_rep.spread_multiplier > 1.0:
                    widened_usd = mid * (quote.half_spread_bps * drift_rep.spread_multiplier * 1e-4)
                    if bid_q is not None:
                        bid_q = max(1e-8, quote.reservation_price - widened_usd)
                    if ask_q is not None:
                        ask_q = max((bid_q or quote.reservation_price) + 1e-8, quote.reservation_price + widened_usd)

                for side, q_price in (("BUY", bid_q), ("SELL", ask_q)):
                    if q_price is None:
                        continue
                    qty = rt.controller.clip_usd / q_price
                    allowed, _ = guard.validate_order(sym, side, q_price, qty, mid, pos.qty)
                    if not allowed:
                        if side == "BUY":
                            bid_q = None
                        else:
                            ask_q = None
                        continue
                    o = om.create_order(sym, side, q_price, qty)
                    ack = await adapter.place_limit_order(o.client_order_id, sym, side, q_price, qty)
                    om.transition_order(o.client_order_id, OrderState.OPEN, ack.get("exchange_order_id"))

            directional_alpha = (net_pnl + fees_total - spread_capture) - adverse_selection

            await websocket.send_json(
                {
                    "timestamp": rt.timestamps[t],
                    "symbol": sym,
                    "mode": mode,
                    "mid_price": mid,
                    "bid_quote": bid_q,
                    "ask_quote": ask_q,
                    "mu_bps": mu_bps,
                    "sigma_bps": sigma_bps,
                    "snr": snr,
                    "inventory_usd": inv_usd,
                    "inventory_pct": inv_pct,
                    "open_orders_count": len(om.get_open_orders(sym)),
                    "psi_score": drift_rep.mean_psi,
                    "drift_status": drift_rep.status.value,
                    "kill_switch_tripped": guard.kill_switch.tripped,
                    "attribution": {
                        "net_pnl": net_pnl,
                        "spread_capture": spread_capture,
                        "directional_alpha": directional_alpha,
                        "adverse_selection": adverse_selection,
                        "fees": fees_total,
                    },
                }
            )
            await asyncio.sleep(sleep_sec)
    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected (%s)", sym)
    finally:
        await adapter.close()
