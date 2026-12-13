"""Async Live Paper / Binance Futures Testnet Trading Runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import torch

from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.models.baselines import HORIZON_NAMES, fit_predict_baselines
from src.models.dataset import build_purged_splits, detect_feature_columns
from src.models.distributional_transformer import sigma_from_log_var
from src.models.ensemble import ENSEMBLE_COMPONENTS
from src.models.train import load_transformer_from_checkpoint
from src.oms.exchange_adapter import (
    BaseExchangeAdapter,
    BinanceTestnetAdapter,
    LivePaperAdapter,
)
from src.oms.order_manager import (
    InvalidOrderTransitionError,
    OrderManager,
    OrderState,
    TokenBucketRateLimiter,
)
from src.oms.risk_guard import DriftStatus, FeatureDriftMonitor, RiskGuard

logger = logging.getLogger(__name__)


def _load_controller_for_symbol(
    symbol: str,
    execution_attr_path: Path = Path("results/execution_attribution.json"),
) -> AvellanedaStoikovController:
    """Load Validation-calibrated Avellaneda-Stoikov parameters for ``symbol``."""
    if execution_attr_path.exists():
        with open(execution_attr_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cal = data.get("calibrated_params", {}).get(symbol.upper())
        if cal:
            return AvellanedaStoikovController(
                gamma=float(cal["gamma"]),
                kappa=1.5,
                horizon_sec=120.0,
                min_half_spread_bps=float(cal["base_min_half_spread_bps"]),
                max_inventory_usd=10000.0,
                clip_usd=1000.0,
                snr_gate=0.20,
                pull_snr_threshold=float(cal["pull_snr_threshold"]),
                vol_spread_mult=float(cal.get("vol_spread_mult", 0.50)),
            )
    return AvellanedaStoikovController()


def _load_ensemble_weights(
    ensemble_path: Path = Path("results/ensemble_alpha_metrics.json"),
) -> list[np.ndarray]:
    if ensemble_path.exists():
        with open(ensemble_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "weights" in data:
            return [
                np.array([data["weights"][h][k] for k in ENSEMBLE_COMPONENTS], dtype=np.float64)
                for h in HORIZON_NAMES
            ]
    return [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]


async def _cancel_open_orders(
    order_manager: OrderManager,
    adapter: BaseExchangeAdapter,
    symbol: str,
) -> int:
    """Transition active orders through PENDING_CANCEL -> CANCELED via adapter."""
    canceled = 0
    for order in order_manager.get_open_orders(symbol):
        try:
            if order.state != OrderState.PENDING_CANCEL:
                order_manager.transition_order(order.client_order_id, OrderState.PENDING_CANCEL)
            await adapter.cancel_order(order.client_order_id, symbol)
            order_manager.transition_order(order.client_order_id, OrderState.CANCELED)
            canceled += 1
        except InvalidOrderTransitionError:
            continue
    return canceled


async def run_live_loop(
    symbol: str = "SOLUSDT",
    mode: str = "paper",
    duration: float = 30.0,
    tick_interval: float = 0.05,
    features_dir: Path = Path("data/features"),
    checkpoint_path: Path = Path("checkpoints/mft_distributional_best.pt"),
) -> dict:
    """Run async event loop wiring OMS, RiskGuard, DriftMonitor, Alpha, and Adapter."""
    sym = symbol.upper()
    parquet_path = features_dir / f"{sym}_mft.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Feature parquet not found: {parquet_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)

    # Load model, ensemble weights, drift monitor, and calibrated controller
    model, _ = load_transformer_from_checkpoint(checkpoint_path, device=device)
    weights = _load_ensemble_weights()
    controller = _load_controller_for_symbol(sym)
    drift_monitor = FeatureDriftMonitor.from_parquet(parquet_path)

    # Fit baselines on Train slice & load held-out Test stream for live replay
    splits = build_purged_splits(symbols=(sym,), features_dir=features_dir)
    baseline_preds = fit_predict_baselines(splits)
    ridge_te = baseline_preds["ridge"]["test_by_symbol"][sym]
    lgbm_te = baseline_preds["lightgbm"]["test_by_symbol"][sym]

    df = pl.read_parquet(parquet_path).sort("timestamp").slice(720)
    n = len(df)
    test_start = int(0.85 * n) + 72
    test_df = df.slice(test_start)
    feature_cols = detect_feature_columns(df)

    feat_mat = np.nan_to_num(
        test_df.select(feature_cols).to_numpy().astype(np.float32),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )
    highs = test_df["high"].to_numpy().astype(np.float64)
    lows = test_df["low"].to_numpy().astype(np.float64)
    closes = test_df["close"].to_numpy().astype(np.float64)
    volumes = test_df["volume"].to_numpy().astype(np.float64)

    rate_limiter = TokenBucketRateLimiter(rate_per_sec=10.0, burst=20)
    order_manager = OrderManager(rate_limiter=rate_limiter)
    risk_guard = RiskGuard(
        max_notional_usd=controller.max_inventory_usd,
        max_order_notional_usd=2000.0,
        max_drawdown_pct=2.0,
        price_collar_bps=200.0,
        heartbeat_timeout_sec=15.0,
        initial_capital_usd=controller.max_inventory_usd,
    )

    if mode == "paper":
        adapter: BaseExchangeAdapter = LivePaperAdapter(rate_limiter=rate_limiter, maker_fee_bps=-0.5)
    elif mode == "testnet":
        adapter = BinanceTestnetAdapter(rate_limiter=rate_limiter)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    seq_len = 72
    psi_window = 4320  # 6 hours of 5s bars for stable 10-bin quantile PSI
    total_bars = len(test_df)
    start_bar = max(seq_len - 1, min(psi_window, max(seq_len - 1, total_bars - 500)))
    start_ts = time.monotonic()
    bars_processed = 0
    fills_count = 0
    orders_placed = 0
    drift_warnings = 0
    drift_halts = 0
    last_drift_status = DriftStatus.OK
    last_psi = 0.0

    logger.info(
        "Starting async MFT runner | symbol=%s | mode=%s | duration=%.1fs | controller=(min_hs=%.1f, gamma=%.2f, pull_snr=%.2f)",
        sym,
        mode,
        duration,
        controller.min_half_spread_bps,
        controller.gamma,
        controller.pull_snr_threshold,
    )

    try:
        for t in range(start_bar, total_bars):
            if time.monotonic() - start_ts >= duration:
                break

            bar_high, bar_low, bar_close, bar_vol = highs[t], lows[t], closes[t], volumes[t]
            seq_idx = t - (seq_len - 1)

            # 1. Process incoming fills
            tick_fills = await adapter.on_market_tick(sym, bar_high, bar_low, bar_close, bar_vol)
            for fill in tick_fills:
                _, applied = order_manager.apply_fill(
                    client_order_id=fill["client_order_id"],
                    fill_qty=fill["qty"],
                    fill_price=fill["price"],
                    trade_id=fill["trade_id"],
                    fee_usd=fill["fee_usd"],
                )
                if applied:
                    fills_count += 1

            # 2. Update mark-to-market equity & heartbeat
            pos = order_manager.get_position(sym)
            pos.update_mark(bar_close)
            risk_guard.record_heartbeat()
            risk_guard.update_equity(order_manager.total_equity_pnl())

            if risk_guard.kill_switch.tripped:
                await _cancel_open_orders(order_manager, adapter, sym)
                await adapter.cancel_all(sym)
                logger.critical("KillSwitch halted runner: %s", risk_guard.kill_switch.reason)
                break

            # 3. Evaluate PSI concept drift on trailing 6-hour feature window
            drift_win_start = max(0, t - psi_window + 1)
            drift_report = drift_monitor.evaluate(feat_mat[drift_win_start : t + 1])
            last_drift_status = drift_report.status
            last_psi = drift_report.mean_psi

            if drift_report.status == DriftStatus.DRIFT_HALT:
                drift_halts += 1
                await _cancel_open_orders(order_manager, adapter, sym)
                bars_processed += 1
                await asyncio.sleep(tick_interval)
                continue
            if drift_report.status == DriftStatus.DRIFT_WARNING:
                drift_warnings += 1

            # 4. Run Meta-Ensemble inference on (1, 72, F) window
            x_seq = torch.from_numpy(feat_mat[t - seq_len + 1 : t + 1]).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(x_seq)
                tf_mu = out[0, :, 0].float().cpu().numpy()
                tf_sig = sigma_from_log_var(out[0, :, 1]).float().cpu().numpy()

            mu_120s = float(
                weights[1][0] * ridge_te[seq_idx, 1]
                + weights[1][1] * lgbm_te[seq_idx, 1]
                + weights[1][2] * tf_mu[1]
            )
            sigma_30s = float(tf_sig[0])
            sigma_120s = float(tf_sig[1])

            # 5. Compute Avellaneda-Stoikov quotes (widened by 1.5x if DRIFT_WARNING)
            inv_usd = pos.qty * bar_close
            norm_q = max(-1.0, min(1.0, inv_usd / controller.max_inventory_usd))
            quote = controller.quote(
                mid_price=bar_close,
                mu_bps=mu_120s,
                sigma_bps=sigma_120s,
                norm_inventory=norm_q,
                sigma_30s_bps=sigma_30s,
            )

            # Apply drift warning spread multiplier around reservation price
            bid_q = quote.bid_quote
            ask_q = quote.ask_quote
            if drift_report.spread_multiplier > 1.0:
                widened_usd = bar_close * (quote.half_spread_bps * drift_report.spread_multiplier * 1e-4)
                if bid_q is not None:
                    bid_q = max(1e-8, quote.reservation_price - widened_usd)
                if ask_q is not None:
                    ask_q = max((bid_q or quote.reservation_price) + 1e-8, quote.reservation_price + widened_usd)

            # 6. Replace resting quotes cleanly via OMS
            await _cancel_open_orders(order_manager, adapter, sym)

            for side, q_price in (("BUY", bid_q), ("SELL", ask_q)):
                if q_price is None:
                    continue
                qty = controller.clip_usd / q_price
                allowed, reason = risk_guard.validate_order(
                    symbol=sym,
                    side=side,
                    price=q_price,
                    qty=qty,
                    mid_price=bar_close,
                    current_pos_qty=pos.qty,
                )
                if not allowed:
                    logger.debug("RiskGuard blocked %s %s: %s", side, sym, reason)
                    continue

                order = order_manager.create_order(symbol=sym, side=side, price=q_price, qty=qty)
                try:
                    ack = await adapter.place_limit_order(
                        client_order_id=order.client_order_id,
                        symbol=sym,
                        side=side,
                        price=q_price,
                        qty=qty,
                    )
                    order_manager.transition_order(
                        order.client_order_id,
                        OrderState.OPEN,
                        exchange_order_id=ack.get("exchange_order_id"),
                    )
                    orders_placed += 1
                except Exception as exc:
                    logger.warning("Order placement failed for %s: %s", order.client_order_id, exc)
                    order_manager.transition_order(order.client_order_id, OrderState.REJECTED)

            bars_processed += 1
            if bars_processed % 20 == 0:
                exch_pos = await adapter.get_positions()
                order_manager.reconcile(exch_pos)

            await asyncio.sleep(tick_interval)
    finally:
        await _cancel_open_orders(order_manager, adapter, sym)
        await adapter.cancel_all(sym)
        await adapter.close()

    pos = order_manager.get_position(sym)
    summary = {
        "symbol": sym,
        "mode": mode,
        "elapsed_sec": round(time.monotonic() - start_ts, 2),
        "bars_processed": bars_processed,
        "orders_placed": orders_placed,
        "fills_count": fills_count,
        "position_qty": pos.qty,
        "realized_pnl_usd": pos.realized_pnl,
        "unrealized_pnl_usd": pos.unrealized_pnl,
        "total_pnl_usd": order_manager.total_equity_pnl(),
        "last_drift_status": last_drift_status.value,
        "last_mean_psi": last_psi,
        "drift_warnings": drift_warnings,
        "drift_halts": drift_halts,
        "kill_switch_tripped": risk_guard.kill_switch.tripped,
        "kill_switch_reason": risk_guard.kill_switch.reason,
    }
    logger.info("Runner summary: %s", summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async MFT OMS Trading Runner.")
    parser.add_argument("--symbol", type=str, default="SOLUSDT")
    parser.add_argument("--mode", choices=["paper", "testnet"], default="paper")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--tick-interval", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    asyncio.run(
        run_live_loop(
            symbol=args.symbol,
            mode=args.mode,
            duration=args.duration,
            tick_interval=args.tick_interval,
        )
    )


if __name__ == "__main__":
    main()
