"""FastAPI WebSocket Telemetry, Risk Control, and PnL Attribution Server."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import torch
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import Ridge

from src.data.features import build_feature_matrix
from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.models.baselines import HORIZON_NAMES, fit_predict_baselines
from src.models.dataset import DEFAULT_SYMBOLS, build_purged_splits, detect_feature_columns
from src.models.distributional_transformer import sigma_from_log_var
from src.models.ensemble import ENSEMBLE_COMPONENTS
from src.models.retrain import run_rolling_retrain
from src.models.train import load_transformer_from_checkpoint, predict_dataset
from src.oms.exchange_adapter import LivePaperAdapter
from src.oms.live_recorder import BAR_SCHEMA, LiveBarRecorder
from src.oms.order_manager import (
    InvalidOrderTransitionError,
    OrderManager,
    OrderState,
    TokenBucketRateLimiter,
)
from src.oms.risk_guard import DriftReport, DriftStatus, FeatureDriftMonitor, RiskGuard
from src.serving.live_feed import stream_live_snapshots

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
RESULTS_DIR = Path("results")
DATA_FEATURES_DIR = Path("data/features")
CHECKPOINT_PATH = Path("checkpoints/mft_distributional_best.pt")
PSI_BINS_DIR = Path("checkpoints/psi_bins")


class KillSwitchRequest(BaseModel):
    action: Literal["trip", "reset"]
    symbol: str = "SOLUSDT"


class AccountSizeRequest(BaseModel):
    symbol: str = "SOLUSDT"
    account_size_usd: float = Field(..., ge=100.0)


@dataclass
class SymbolRuntime:
    symbol: str
    controller: AvellanedaStoikovController
    order_manager: OrderManager
    risk_guard: RiskGuard
    drift_monitor: FeatureDriftMonitor
    adapter: LivePaperAdapter
    feature_cols: list[str]
    timestamps: list[str]
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    mu_120s: np.ndarray
    sigma_30s: np.ndarray
    sigma_120s: np.ndarray
    features: np.ndarray
    raw_bars_tail: list[dict[str, Any]] | None = None


class LiveFeatureEstimator:
    """5-second bar feature builder using exact ``build_feature_matrix`` Z-score logic."""

    def __init__(
        self,
        seed_features: np.ndarray,
        feature_cols: list[str],
        seed_raw_bars: list[dict[str, Any]] | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.n_features = len(feature_cols)
        self.norm_buf: deque[np.ndarray] = deque(maxlen=4320)
        for row in seed_features[-4320:]:
            self.norm_buf.append(row.astype(np.float64, copy=False))

        self.raw_bars: deque[dict[str, Any]] = deque(maxlen=845)
        if seed_raw_bars:
            for bar in seed_raw_bars[-845:]:
                self.raw_bars.append(dict(bar))
        self._rescaled = False

    def append_5s_bar(self, bar_dict: dict[str, Any]) -> np.ndarray:
        """Append a completed 5s bar and recompute normalized features causally."""
        bar = dict(bar_dict)
        if not self._rescaled and self.raw_bars:
            last_hist_close = max(float(self.raw_bars[-1]["close"]), 1e-8)
            scale = float(bar["close"]) / last_hist_close
            base_ts = bar["timestamp"]
            n_seed = len(self.raw_bars)
            rescaled_seed: list[dict[str, Any]] = []
            for idx, b in enumerate(self.raw_bars):
                offset_sec = 5 * (n_seed - idx)
                nb = dict(b)
                nb["timestamp"] = base_ts - timedelta(seconds=offset_sec)
                for pcol in ("open", "high", "low", "close", "vwap"):
                    nb[pcol] = float(nb[pcol]) * scale
                rescaled_seed.append(nb)
            self.raw_bars.clear()
            self.raw_bars.extend(rescaled_seed)
            self._rescaled = True

        # Carry forward last non-zero OI / LS / depth if live REST hasn't populated yet
        if self.raw_bars:
            prev = self.raw_bars[-1]
            if float(bar.get("sum_open_interest_value", 0.0)) <= 0.0:
                bar["sum_open_interest_value"] = float(prev.get("sum_open_interest_value", 0.0))
            if float(bar.get("count_toptrader_long_short_ratio", 0.0)) <= 0.0:
                bar["count_toptrader_long_short_ratio"] = float(
                    prev.get("count_toptrader_long_short_ratio", 1.0)
                )

        self.raw_bars.append(bar)

        if len(self.raw_bars) >= 725:
            bars_df = pl.DataFrame(list(self.raw_bars), schema=BAR_SCHEMA)
            feat_df = build_feature_matrix(bars_df, btc_bars=bars_df, drop_warmup=False)
            last_row = feat_df.tail(1).select(self.feature_cols).to_numpy()[0]
            z = np.nan_to_num(last_row.astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
        else:
            z = self.norm_buf[-1].copy() if self.norm_buf else np.zeros(self.n_features, dtype=np.float64)

        self.norm_buf.append(z)
        return z

    def get_seq_and_drift_window(self) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(self.norm_buf, dtype=np.float64)
        return arr[-72:], arr[-4320:]


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_symbol_runtimes(app: FastAPI) -> dict[str, SymbolRuntime]:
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
    app.state.ensemble_weights = weights

    available_symbols = [
        sym for sym in DEFAULT_SYMBOLS if (DATA_FEATURES_DIR / f"{sym}_mft.parquet").exists()
    ]
    if not available_symbols or not CHECKPOINT_PATH.exists():
        logger.warning("Feature parquets or checkpoint missing; starting with empty runtimes.")
        app.state.model = None
        app.state.ridge_120s = None
        app.state.device = torch.device("cpu")
        return runtimes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)

    splits = build_purged_splits(symbols=available_symbols, features_dir=DATA_FEATURES_DIR)
    baseline_preds = fit_predict_baselines(splits)
    model, _ = load_transformer_from_checkpoint(CHECKPOINT_PATH, device=device)

    # Fit lightweight Ridge 120s model for real-time live inference
    x_tr, y_tr = splits.train_dataset.get_tabular_xy()
    ridge_120s = Ridge(alpha=10.0)
    ridge_120s.fit(x_tr, y_tr[:, 1])

    app.state.model = model
    app.state.ridge_120s = ridge_120s
    app.state.device = device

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

        psi_file = PSI_BINS_DIR / f"{sym}_psi.json"
        drift_mon = (
            FeatureDriftMonitor.load(psi_file)
            if psi_file.exists()
            else FeatureDriftMonitor.from_parquet(parquet_path)
        )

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
            drift_monitor=drift_mon,
            adapter=LivePaperAdapter(rate_limiter=rate_limiter, maker_fee_bps=-0.5),
            feature_cols=feat_cols,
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
            raw_bars_tail=test_df.tail(845).select(list(BAR_SCHEMA.keys())).cast(BAR_SCHEMA).to_dicts(),
        )
        logger.info("Initialized runtime for %s (%d test bars)", sym, len(test_df))

    return runtimes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle loading models, configs, OMS, and RiskGuard."""
    app.state.retrain_status = {
        "status": "IDLE",
        "champion_val_rank_ic": None,
        "challenger_val_rank_ic": None,
        "promoted": None,
        "started_at": None,
        "finished_at": None,
        "error": None,
    }
    app.state.retrain_task = None
    app.state.runtimes = await asyncio.to_thread(_build_symbol_runtimes, app)
    yield
    task = getattr(app.state, "retrain_task", None)
    if task is not None and not task.done():
        task.cancel()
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
    return FileResponse(INDEX_HTML_PATH, headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
async def favicon() -> Response:
    """Return 204 No Content to suppress /favicon.ico 404 logs."""
    return Response(status_code=204)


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


@app.post("/api/account-size")
async def update_account_size(req: AccountSizeRequest) -> dict[str, Any]:
    """Dynamically scale quote clip, inventory caps, and 2% drawdown limits."""
    runtimes: dict[str, SymbolRuntime] = getattr(app.state, "runtimes", {})
    sym = req.symbol.upper()
    targets = list(runtimes.values()) if sym == "ALL" else ([runtimes[sym]] if sym in runtimes else [])

    if not targets:
        raise HTTPException(status_code=404, detail=f"Symbol runtime not found: {sym}")

    updated: dict[str, Any] = {}
    for rt in targets:
        rt.controller.configure_for_account_size(req.account_size_usd)
        rt.risk_guard.configure_for_account_size(req.account_size_usd)
        await rt.adapter.cancel_all(rt.symbol)
        for order in rt.order_manager.get_open_orders(rt.symbol):
            try:
                if order.state != OrderState.PENDING_CANCEL:
                    rt.order_manager.transition_order(order.client_order_id, OrderState.PENDING_CANCEL)
                rt.order_manager.transition_order(order.client_order_id, OrderState.CANCELED)
            except InvalidOrderTransitionError:
                pass

        updated[rt.symbol] = {
            "account_size_usd": rt.risk_guard.initial_capital_usd,
            "clip_usd": rt.controller.clip_usd,
            "max_inventory_usd": rt.controller.max_inventory_usd,
            "max_order_notional_usd": rt.risk_guard.max_order_notional_usd,
            "max_drawdown_usd": rt.risk_guard.max_drawdown_usd,
        }

    return {"symbol": sym, "account_size_usd": req.account_size_usd, "updated": updated}


def _hot_reload_promoted_state(app: FastAPI) -> None:
    """Reload promoted Champion checkpoint, ensemble weights, and PSI reference bins."""
    runtimes: dict[str, SymbolRuntime] = getattr(app.state, "runtimes", {})
    device = getattr(app.state, "device", torch.device("cpu"))
    if CHECKPOINT_PATH.exists():
        model, _ = load_transformer_from_checkpoint(CHECKPOINT_PATH, device=device)
        app.state.model = model

    ens_data = _load_json_if_exists(RESULTS_DIR / "ensemble_alpha_metrics.json")
    if "weights" in ens_data:
        app.state.ensemble_weights = [
            np.array([ens_data["weights"][h][k] for k in ENSEMBLE_COMPONENTS], dtype=np.float64)
            for h in HORIZON_NAMES
        ]

    for sym, rt in runtimes.items():
        psi_file = PSI_BINS_DIR / f"{sym}_psi.json"
        if psi_file.exists():
            rt.drift_monitor = FeatureDriftMonitor.load(psi_file)
        else:
            pq = DATA_FEATURES_DIR / f"{sym}_mft.parquet"
            if pq.exists():
                rt.drift_monitor = FeatureDriftMonitor.from_parquet(pq)


async def _retrain_worker(app: FastAPI) -> None:
    """Background async retraining task that hot-reloads promoted models."""
    try:
        result = await asyncio.to_thread(
            run_rolling_retrain,
            symbols=list(DEFAULT_SYMBOLS),
        )
        if result.get("promoted"):
            await asyncio.to_thread(_hot_reload_promoted_state, app)

        app.state.retrain_status = {
            "status": result["status"],
            "champion_val_rank_ic": result["champion_val_rank_ic"],
            "challenger_val_rank_ic": result["challenger_val_rank_ic"],
            "promoted": result["promoted"],
            "started_at": app.state.retrain_status.get("started_at"),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        }
    except Exception as exc:
        logger.exception("Background retraining failed: %s", exc)
        app.state.retrain_status = {
            "status": "FAILED",
            "champion_val_rank_ic": None,
            "challenger_val_rank_ic": None,
            "promoted": False,
            "started_at": app.state.retrain_status.get("started_at"),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        }


@app.post("/api/retrain")
async def trigger_retrain() -> dict[str, Any]:
    """Trigger asynchronous rolling Champion/Challenger retraining without blocking WS."""
    existing_task = getattr(app.state, "retrain_task", None)
    if existing_task is not None and not existing_task.done():
        return dict(app.state.retrain_status)

    app.state.retrain_status = {
        "status": "RUNNING",
        "champion_val_rank_ic": None,
        "challenger_val_rank_ic": None,
        "promoted": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "error": None,
    }
    app.state.retrain_task = asyncio.create_task(_retrain_worker(app))
    return dict(app.state.retrain_status)


@app.get("/api/retrain/status")
async def get_retrain_status() -> dict[str, Any]:
    """Return current retraining status and Champion vs. Challenger Rank IC."""
    status = dict(getattr(app.state, "retrain_status", {"status": "IDLE"}))
    hist_path = RESULTS_DIR / "retrain_history.json"
    history_count = 0
    if hist_path.exists():
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                history_count = len(data)
        except Exception:
            pass
    status["history_count"] = history_count
    return status


@dataclass
class _SessionAccounting:
    spread_capture: float = 0.0
    fees_total: float = 0.0
    adverse_selection: float = 0.0
    pending_adv_fills: list[tuple[int, float, float]] | None = None
    recent_fills: deque[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.pending_adv_fills is None:
            self.pending_adv_fills = []
        if self.recent_fills is None:
            self.recent_fills = deque(maxlen=25)


async def _cancel_single_order(
    om: OrderManager,
    adapter: LivePaperAdapter,
    sym: str,
    order,
) -> None:
    try:
        if order.state != OrderState.PENDING_CANCEL:
            om.transition_order(order.client_order_id, OrderState.PENDING_CANCEL)
        await adapter.cancel_order(order.client_order_id, sym)
        om.transition_order(order.client_order_id, OrderState.CANCELED)
    except InvalidOrderTransitionError:
        pass


async def _step_oms_and_telemetry(
    step_idx: int,
    timestamp_str: str,
    sym: str,
    mode: str,
    mid: float,
    hi: float,
    lo: float,
    vol: float,
    mu_bps: float,
    sigma_30: float,
    sigma_bps: float,
    drift_window: np.ndarray,
    rt: SymbolRuntime,
    om: OrderManager,
    adapter: LivePaperAdapter,
    guard: RiskGuard,
    acct: _SessionAccounting,
    exchange_name: str | None = None,
    precomputed_drift_rep: DriftReport | None = None,
    max_half_spread_bps: float | None = None,
    prints: list[tuple[float, float]] | None = None,
    allow_requote: bool = True,
    requote_threshold_bps: float = 0.0,
) -> dict[str, Any]:
    """Execute one OMS / RiskGuard / Avellaneda-Stoikov / Attribution cycle."""
    tick_fills: list[dict[str, Any]] = []
    if prints:
        for trade_price, trade_qty in prints:
            tick_fills.extend(
                await adapter.on_price_tick(sym, float(trade_price), float(trade_qty))
            )
    if vol > 0.0 or not prints:
        tick_fills.extend(await adapter.on_market_tick(sym, hi, lo, mid, vol))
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
            acct.fees_total += float(fill["fee_usd"])
            acct.spread_capture += fill_qty * (
                (mid - fill_price) if side_sign > 0 else (fill_price - mid)
            )
            acct.pending_adv_fills.append((step_idx, side_sign * fill_qty, mid))
            acct.recent_fills.appendleft(
                {
                    "timestamp": timestamp_str,
                    "symbol": sym,
                    "side": fill["side"],
                    "price": fill_price,
                    "qty": fill_qty,
                    "fee_usd": float(fill["fee_usd"]),
                    "trade_id": fill.get("trade_id", ""),
                }
            )

    still_pending: list[tuple[int, float, float]] = []
    for f_bar, s_qty, f_mid in acct.pending_adv_fills:
        if step_idx - f_bar >= 6:
            drift_30s = s_qty * (mid - f_mid)
            if drift_30s < 0.0:
                acct.adverse_selection += drift_30s
        else:
            still_pending.append((f_bar, s_qty, f_mid))
    acct.pending_adv_fills = still_pending

    pos = om.get_position(sym)
    pos.update_mark(mid)
    net_pnl = om.total_equity_pnl()
    guard.record_heartbeat()
    guard.update_equity(net_pnl)

    drift_rep = (
        precomputed_drift_rep
        if precomputed_drift_rep is not None
        else rt.drift_monitor.evaluate(drift_window)
    )
    inv_usd = pos.qty * mid
    inv_pct = (inv_usd / max(rt.controller.max_inventory_usd, 1e-8)) * 100.0
    norm_q = rt.controller.normalize_inventory(inv_usd)

    bid_q: float | None = None
    ask_q: float | None = None
    snr = abs(mu_bps) / max(sigma_bps, 1e-8)

    if guard.kill_switch.tripped or drift_rep.status == DriftStatus.DRIFT_HALT:
        for order in om.get_open_orders(sym):
            await _cancel_single_order(om, adapter, sym, order)
    elif allow_requote:
        quote = rt.controller.quote(
            mid_price=mid,
            mu_bps=mu_bps,
            sigma_bps=sigma_bps,
            norm_inventory=norm_q,
            sigma_30s_bps=sigma_30,
            max_half_spread_bps=max_half_spread_bps,
        )
        target_bid, target_ask = quote.bid_quote, quote.ask_quote
        if drift_rep.spread_multiplier > 1.0:
            widened_usd = mid * (quote.half_spread_bps * drift_rep.spread_multiplier * 1e-4)
            if target_bid is not None:
                target_bid = max(1e-8, quote.reservation_price - widened_usd)
            if target_ask is not None:
                target_ask = max(
                    (target_bid or quote.reservation_price) + 1e-8,
                    quote.reservation_price + widened_usd,
                )

        for side, q_price in (("BUY", target_bid), ("SELL", target_ask)):
            side_orders = [o for o in om.get_open_orders(sym) if o.side == side]
            if q_price is None:
                for order in side_orders:
                    await _cancel_single_order(om, adapter, sym, order)
                continue

            new_qty = rt.controller.compute_order_qty(q_price)
            if new_qty <= 0.0:
                for order in side_orders:
                    await _cancel_single_order(om, adapter, sym, order)
                continue

            if len(side_orders) == 1 and requote_threshold_bps > 0.0:
                resting = side_orders[0]
                shift_bps = abs(q_price - resting.price) / max(resting.price, 1e-8) * 1e4
                qty_diff_ratio = abs(new_qty - resting.qty) / max(resting.qty, 1e-8)
                if shift_bps <= requote_threshold_bps and qty_diff_ratio <= 0.05:
                    continue

            for order in side_orders:
                await _cancel_single_order(om, adapter, sym, order)

            allowed, _ = guard.validate_order(sym, side, q_price, new_qty, mid, pos.qty)
            if not allowed:
                continue
            o = om.create_order(sym, side, q_price, new_qty)
            ack = await adapter.place_limit_order(o.client_order_id, sym, side, q_price, new_qty)
            om.transition_order(o.client_order_id, OrderState.OPEN, ack.get("exchange_order_id"))

    open_orders = om.get_open_orders(sym)
    for o in open_orders:
        if o.side == "BUY" and bid_q is None:
            bid_q = o.price
        elif o.side == "SELL" and ask_q is None:
            ask_q = o.price

    directional_alpha = (net_pnl + acct.fees_total - acct.spread_capture) - acct.adverse_selection
    active_orders = [
        {
            "client_order_id": o.client_order_id,
            "symbol": o.symbol,
            "side": o.side,
            "price": o.price,
            "qty": o.qty,
            "notional_usd": o.price * o.qty,
            "distance_bps": ((o.price - mid) / max(mid, 1e-8)) * 1e4,
            "state": o.state.value,
        }
        for o in open_orders
    ]

    account_size_usd = guard.initial_capital_usd
    net_pnl_pct = (100.0 * net_pnl / max(account_size_usd, 1e-8))

    frame = {
        "timestamp": timestamp_str,
        "symbol": sym,
        "mode": mode,
        "account_size_usd": account_size_usd,
        "clip_usd": rt.controller.clip_usd,
        "max_inventory_usd": rt.controller.max_inventory_usd,
        "max_drawdown_usd": guard.max_drawdown_usd,
        "net_pnl_pct": net_pnl_pct,
        "mid_price": mid,
        "bid_quote": bid_q,
        "ask_quote": ask_q,
        "mu_bps": mu_bps,
        "sigma_bps": sigma_bps,
        "snr": snr,
        "inventory_usd": inv_usd,
        "inventory_pct": inv_pct,
        "open_orders_count": len(open_orders),
        "active_orders": active_orders,
        "recent_fills": list(acct.recent_fills),
        "psi_score": drift_rep.mean_psi,
        "drift_status": drift_rep.status.value,
        "kill_switch_tripped": guard.kill_switch.tripped,
        "attribution": {
            "net_pnl": net_pnl,
            "spread_capture": acct.spread_capture,
            "directional_alpha": directional_alpha,
            "adverse_selection": acct.adverse_selection,
            "fees": acct.fees_total,
        },
    }
    if exchange_name is not None:
        frame["exchange"] = exchange_name
    return frame


@app.websocket("/ws/live")
async def websocket_live(
    websocket: WebSocket,
    symbol: str = Query(default="SOLUSDT"),
    mode: str = Query(default="replay"),
    speed: int = Query(default=10, ge=1, le=50),
    account_size: float = Query(default=10000.0, ge=100.0),
) -> None:
    """Stream either real-time exchange live ticks (mode=live) or out-of-sample replay."""
    await websocket.accept()
    runtimes: dict[str, SymbolRuntime] = getattr(app.state, "runtimes", {})
    sym = symbol.upper()
    if sym not in runtimes:
        await websocket.send_json({"error": f"Unknown symbol {sym}"})
        await websocket.close(code=1008)
        return

    rt = runtimes[sym]
    rt.controller.configure_for_account_size(account_size)
    rt.risk_guard.configure_for_account_size(account_size)
    rate_limiter = TokenBucketRateLimiter(rate_per_sec=200.0, burst=400)
    om = OrderManager(rate_limiter=rate_limiter)
    adapter = LivePaperAdapter(rate_limiter=rate_limiter, maker_fee_bps=-0.5)
    guard = rt.risk_guard
    guard.record_heartbeat()
    acct = _SessionAccounting()

    def _infer_live_alpha(seq_win: np.ndarray) -> tuple[float, float, float]:
        model = getattr(app.state, "model", None)
        ridge_120s = getattr(app.state, "ridge_120s", None)
        device = getattr(app.state, "device", torch.device("cpu"))
        weights = getattr(
            app.state,
            "ensemble_weights",
            [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
        )
        if model is not None:
            x_seq = torch.from_numpy(seq_win.astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(x_seq)
                tf_mu_120 = float(out[0, 1, 0].float().cpu().item())
                tf_sig = sigma_from_log_var(out[0, :, 1]).float().cpu().numpy()
                s30, s120 = float(tf_sig[0]), float(tf_sig[1])
        else:
            tf_mu_120, s30, s120 = 0.0, 6.0, 12.0
        ridge_mu_120 = (
            float(ridge_120s.predict(seq_win[-1:].astype(np.float32))[0])
            if ridge_120s is not None
            else 0.0
        )
        m120 = float(weights[1][0] * ridge_mu_120 + weights[1][2] * tf_mu_120)
        return m120, s30, s120

    recorder: LiveBarRecorder | None = None
    try:
        if mode == "live":
            recorder = LiveBarRecorder(symbol=sym)
            estimator = LiveFeatureEstimator(
                rt.features, rt.feature_cols, seed_raw_bars=rt.raw_bars_tail
            )
            step_idx = 0

            # Initialize 5s-calibrated model & PSI state before first 5s bar closes
            seq_win, drift_win = estimator.get_seq_and_drift_window()
            last_drift_rep = rt.drift_monitor.evaluate(drift_win)
            last_mu_120, last_sigma_30, last_sigma_120 = _infer_live_alpha(seq_win)

            async for event in stream_live_snapshots(sym, emit_interval_sec=1.0):
                if event.get("type") == "warning":
                    await websocket.send_json(
                        {
                            "type": "warning",
                            "symbol": sym,
                            "mode": "live",
                            "warning": event["warning"],
                        }
                    )
                    continue

                mid_live = float(event["mid_price"])
                await recorder.poll_rest_metrics(mid_live)
                completed_bars = recorder.record_snapshot(event)
                recorder.maybe_flush()

                # Only update rolling feature matrix, Alpha/Transformer, and PSI on completed 5s bars
                if completed_bars:
                    for bar in completed_bars:
                        estimator.append_5s_bar(bar)
                    seq_win, drift_win = estimator.get_seq_and_drift_window()
                    last_drift_rep = rt.drift_monitor.evaluate(drift_win)
                    last_mu_120, last_sigma_30, last_sigma_120 = _infer_live_alpha(seq_win)

                frame = await _step_oms_and_telemetry(
                    step_idx=step_idx,
                    timestamp_str=datetime.now(timezone.utc).isoformat(),
                    sym=sym,
                    mode="live",
                    mid=mid_live,
                    hi=float(event["high"]),
                    lo=float(event["low"]),
                    vol=float(event["volume"]),
                    mu_bps=last_mu_120,
                    sigma_30=last_sigma_30,
                    sigma_bps=last_sigma_120,
                    drift_window=drift_win,
                    rt=rt,
                    om=om,
                    adapter=adapter,
                    guard=guard,
                    acct=acct,
                    exchange_name=event.get("exchange"),
                    precomputed_drift_rep=last_drift_rep,
                    max_half_spread_bps=15.0,
                    prints=event.get("prints"),
                    allow_requote=bool(completed_bars) or (step_idx == 0),
                    requote_threshold_bps=1.0,
                )
                await websocket.send_json(frame)
                step_idx += 1
        else:
            n_bars = len(rt.close)
            psi_window = 4320
            start_idx = min(psi_window, max(0, n_bars - 500))
            sleep_sec = 1.0 / float(max(1, min(50, speed)))

            for t in range(start_idx, n_bars):
                w_start = max(0, t - psi_window + 1)
                frame = await _step_oms_and_telemetry(
                    step_idx=t,
                    timestamp_str=rt.timestamps[t],
                    sym=sym,
                    mode="replay",
                    mid=float(rt.close[t]),
                    hi=float(rt.high[t]),
                    lo=float(rt.low[t]),
                    vol=float(rt.volume[t]),
                    mu_bps=float(rt.mu_120s[t]),
                    sigma_30=float(rt.sigma_30s[t]),
                    sigma_bps=float(rt.sigma_120s[t]),
                    drift_window=rt.features[w_start : t + 1],
                    rt=rt,
                    om=om,
                    adapter=adapter,
                    guard=guard,
                    acct=acct,
                )
                await websocket.send_json(frame)
                await asyncio.sleep(sleep_sec)
    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected (%s)", sym)
    finally:
        if recorder is not None:
            await recorder.close()
        await adapter.close()
