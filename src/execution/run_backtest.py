"""Run Validation-calibrated Avellaneda-Stoikov backtests & generate tearsheet."""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.execution.backtester import BacktestResult, run_symbol_backtest
from src.models.baselines import HORIZON_NAMES, fit_predict_baselines
from src.models.dataset import DEFAULT_SYMBOLS, build_purged_splits
from src.models.ensemble import ENSEMBLE_COMPONENTS, fit_stacking_weights
from src.models.train import load_transformer_from_checkpoint, predict_dataset

logger = logging.getLogger(__name__)

FEE_TIERS: tuple[tuple[str, str, float], ...] = (
    ("institutional_maker", "Institutional Maker (-0.5 bps)", -0.5),
    ("standard_vip", "Standard VIP (+1.0 bps)", 1.0),
)

BASE_MIN_HALF_SPREAD_GRID: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0)
GAMMA_GRID: tuple[float, ...] = (0.01, 0.05, 0.15, 0.30)
PULL_SNR_GRID: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50)


def _load_split_market_bars(
    symbol: str,
    split_name: str,
    features_dir: Path,
    seq_len: int = 72,
    warmup: int = 720,
    purge_bars: int = 72,
) -> pl.DataFrame:
    """Load exact aligned OHLCV slice matching ``build_purged_splits``."""
    parquet_path = features_dir / f"{symbol.upper()}_mft.parquet"
    df = pl.read_parquet(parquet_path).sort("timestamp")
    if warmup > 0:
        df = df.slice(warmup)
    n = len(df)
    train_end = int(0.70 * n)
    val_start = train_end + purge_bars
    val_end = int(0.85 * n)
    test_start = val_end + purge_bars

    if split_name == "val":
        num_samples = (val_end - val_start) - seq_len + 1
        return df.slice(val_start + seq_len - 1, num_samples)
    if split_name == "test":
        return df.slice(test_start + seq_len - 1)
    raise ValueError(f"Unsupported split_name: {split_name}")


def _load_or_fit_ensemble_weights(
    ensemble_metrics_path: Path,
    val_y: np.ndarray,
    tf_val_mu: np.ndarray,
    baseline_preds: dict,
) -> list[np.ndarray]:
    """Load Validation-calibrated stacking weights or compute via SLSQP."""
    if ensemble_metrics_path.exists():
        with open(ensemble_metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "weights" in data:
            weights = []
            for h_name in HORIZON_NAMES:
                w_dict = data["weights"][h_name]
                weights.append(
                    np.array([w_dict[k] for k in ENSEMBLE_COMPONENTS], dtype=np.float64)
                )
            return weights

    weights = []
    for h_idx in range(len(HORIZON_NAMES)):
        val_matrix = np.column_stack(
            [
                baseline_preds["ridge"]["val"][:, h_idx],
                baseline_preds["lightgbm"]["val"][:, h_idx],
                tf_val_mu[:, h_idx],
            ]
        )
        weights.append(fit_stacking_weights(val_matrix, val_y[:, h_idx]))
    return weights


def _build_market_dict(
    bars_df: pl.DataFrame,
    ridge_pred: np.ndarray,
    lgbm_pred: np.ndarray,
    tf_mu: np.ndarray,
    tf_sig: np.ndarray,
    weights: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Construct aligned OHLCV + Meta-Ensemble prediction arrays."""
    ens_mu_30s = (
        weights[0][0] * ridge_pred[:, 0]
        + weights[0][1] * lgbm_pred[:, 0]
        + weights[0][2] * tf_mu[:, 0]
    )
    ens_mu_120s = (
        weights[1][0] * ridge_pred[:, 1]
        + weights[1][1] * lgbm_pred[:, 1]
        + weights[1][2] * tf_mu[:, 1]
    )
    return {
        "high": bars_df["high"].to_numpy().astype(np.float64),
        "low": bars_df["low"].to_numpy().astype(np.float64),
        "close": bars_df["close"].to_numpy().astype(np.float64),
        "volume": bars_df["volume"].to_numpy().astype(np.float64),
        "mu_30s": ens_mu_30s.astype(np.float64),
        "mu_120s": ens_mu_120s.astype(np.float64),
        "sigma_30s": tf_sig[:, 0].astype(np.float64),
        "sigma_120s": tf_sig[:, 1].astype(np.float64),
    }


def calibrate_symbol_on_validation(
    symbol: str,
    val_md: dict[str, np.ndarray],
    maker_fee_bps: float = -0.5,
    min_fills: int = 20,
) -> tuple[AvellanedaStoikovController, dict]:
    """Grid-search (base_min_half_spread_bps, gamma, pull_snr_threshold) on Val split."""
    best_sharpe = -float("inf")
    best_ctrl: AvellanedaStoikovController | None = None
    best_info: dict = {}

    fallback_sharpe = -float("inf")
    fallback_ctrl: AvellanedaStoikovController | None = None
    fallback_info: dict = {}

    for min_hs, gamma, pull_snr in itertools.product(
        BASE_MIN_HALF_SPREAD_GRID, GAMMA_GRID, PULL_SNR_GRID
    ):
        ctrl = AvellanedaStoikovController(
            gamma=gamma,
            kappa=1.5,
            horizon_sec=120.0,
            min_half_spread_bps=min_hs,
            max_inventory_usd=10000.0,
            clip_usd=1000.0,
            snr_gate=0.20,
            pull_snr_threshold=pull_snr,
            vol_spread_mult=0.50,
        )
        res = run_symbol_backtest(
            symbol=symbol,
            high=val_md["high"],
            low=val_md["low"],
            close=val_md["close"],
            volume=val_md["volume"],
            mu_30s=val_md["mu_30s"],
            mu_120s=val_md["mu_120s"],
            sigma_30s=val_md["sigma_30s"],
            sigma_120s=val_md["sigma_120s"],
            controller=ctrl,
            maker_fee_bps=maker_fee_bps,
            fee_tier="validation_calibration",
        )
        rpt = res.report
        info = {
            "base_min_half_spread_bps": min_hs,
            "gamma": gamma,
            "pull_snr_threshold": pull_snr,
            "vol_spread_mult": 0.50,
            "val_sharpe": rpt.annualized_sharpe,
            "val_net_pnl_usd": rpt.net_pnl_usd,
            "val_num_fills": rpt.num_fills,
        }

        if rpt.num_fills >= min_fills and rpt.annualized_sharpe > best_sharpe:
            best_sharpe = rpt.annualized_sharpe
            best_ctrl = ctrl
            best_info = info
        if rpt.num_fills > 0 and rpt.annualized_sharpe > fallback_sharpe:
            fallback_sharpe = rpt.annualized_sharpe
            fallback_ctrl = ctrl
            fallback_info = info

    if best_ctrl is None:
        if fallback_ctrl is None:
            fallback_ctrl = AvellanedaStoikovController()
            fallback_info = {
                "base_min_half_spread_bps": fallback_ctrl.min_half_spread_bps,
                "gamma": fallback_ctrl.gamma,
                "pull_snr_threshold": fallback_ctrl.pull_snr_threshold,
                "vol_spread_mult": fallback_ctrl.vol_spread_mult,
                "val_sharpe": 0.0,
                "val_net_pnl_usd": 0.0,
                "val_num_fills": 0,
            }
        best_ctrl, best_info = fallback_ctrl, fallback_info

    logger.info(
        "Calibrated %-8s on Val | min_hs=%.1f | gamma=%.2f | pull_snr=%.2f | val_sharpe=%.2f | val_pnl=$%.2f | fills=%d",
        symbol,
        best_info["base_min_half_spread_bps"],
        best_info["gamma"],
        best_info["pull_snr_threshold"],
        best_info["val_sharpe"],
        best_info["val_net_pnl_usd"],
        best_info["val_num_fills"],
    )
    return best_ctrl, best_info


def plot_execution_tearsheet(
    results_by_tier: dict[str, dict[str, BacktestResult]],
    timestamps_by_symbol: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Generate 3-panel publication-grade execution tearsheet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 13), dpi=150)

    colors = {"BTCUSDT": "#1f77b4", "ETHUSDT": "#ff7f0e", "SOLUSDT": "#2ca02c"}
    inst_results = results_by_tier["institutional_maker"]
    vip_results = results_by_tier["standard_vip"]

    # Panel 1: Out-of-Sample Cumulative Net Equity Curves ($)
    ax1 = axes[0]
    for sym, res in inst_results.items():
        ts = timestamps_by_symbol[sym]
        ax1.plot(ts, res.cum_pnl_usd, color=colors.get(sym, None), linewidth=1.8, label=f"{sym} (-0.5 bps Maker)")
    for sym, res in vip_results.items():
        ts = timestamps_by_symbol[sym]
        ax1.plot(
            ts,
            res.cum_pnl_usd,
            color=colors.get(sym, None),
            linewidth=1.2,
            linestyle="--",
            alpha=0.75,
            label=f"{sym} (+1.0 bps VIP)",
        )
    ax1.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax1.set_title("Panel 1: Out-of-Sample Cumulative Net Equity Curves ($)")
    ax1.set_ylabel("Cumulative Net PnL (USD)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=3, fontsize=8)

    # Panel 2: Real-Time Inventory Control (q_t in USD) under Institutional Maker
    ax2 = axes[1]
    for sym, res in inst_results.items():
        ts = timestamps_by_symbol[sym]
        ax2.plot(ts, res.inventory_usd, color=colors.get(sym, None), linewidth=1.0, alpha=0.85, label=sym)
    max_inv = max(
        float(np.max(np.abs(res.inventory_usd))) for res in inst_results.values()
    )
    bound = max(10000.0, max_inv)
    ax2.axhline(bound, color="red", linewidth=1.0, linestyle="--", alpha=0.6, label="Max Inventory Bound")
    ax2.axhline(-bound, color="red", linewidth=1.0, linestyle="--", alpha=0.6)
    ax2.axhline(0.0, color="black", linewidth=0.7, linestyle=":")
    ax2.set_title("Panel 2: Real-Time Inventory Control ($q_t$ in USD)")
    ax2.set_ylabel("Inventory (USD)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=4, fontsize=8)

    # Panel 3: PnL Attribution Stacked Bar Chart across symbols & fee tiers
    ax3 = axes[2]
    labels = []
    spread_vals = []
    alpha_vals = []
    adv_vals = []
    fee_vals = []

    for tier_key, tier_short in (("institutional_maker", "-0.5bps"), ("standard_vip", "+1.0bps")):
        for sym, res in results_by_tier[tier_key].items():
            rpt = res.report
            labels.append(f"{sym}\n({tier_short})")
            spread_vals.append(rpt.spread_capture_usd)
            alpha_vals.append(rpt.directional_alpha_usd)
            adv_vals.append(rpt.adverse_selection_usd)
            fee_vals.append(-rpt.fees_usd)

    x = np.arange(len(labels))
    width = 0.55

    pos_bottom = np.zeros(len(labels))
    neg_bottom = np.zeros(len(labels))
    comp_specs = (
        ("Spread Capture", np.array(spread_vals), "#2ca02c"),
        ("Directional Alpha", np.array(alpha_vals), "#1f77b4"),
        ("Adverse Selection", np.array(adv_vals), "#d62728"),
        ("Net Fees / Rebates", np.array(fee_vals), "#9467bd"),
    )
    for comp_name, vals, comp_color in comp_specs:
        pos_mask = vals >= 0.0
        bottoms = np.where(pos_mask, pos_bottom, neg_bottom)
        ax3.bar(x, vals, width, bottom=bottoms, color=comp_color, alpha=0.88, label=comp_name)
        pos_bottom = np.where(pos_mask, pos_bottom + vals, pos_bottom)
        neg_bottom = np.where(~pos_mask, neg_bottom + vals, neg_bottom)

    net_vals = np.array(spread_vals) + np.array(alpha_vals) + np.array(adv_vals) + np.array(fee_vals)
    ax3.plot(x, net_vals, color="black", marker="D", markersize=6, linestyle="None", label="Net PnL")
    ax3.axhline(0.0, color="black", linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_title("Panel 3: PnL Attribution Breakdown ($)")
    ax3.set_ylabel("USD")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(ncol=5, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved 3-panel execution tearsheet to %s", output_path)


def print_execution_table(results_by_tier: dict[str, dict[str, BacktestResult]]) -> None:
    """Print full out-of-sample performance and PnL attribution table."""
    header = (
        f"{'Fee Tier':<28} | {'Symbol':<8} | {'Net PnL':>9} | {'Spread':>9} | "
        f"{'DirAlpha':>9} | {'AdvSel':>9} | {'Fees':>8} | {'Sharpe':>7} | "
        f"{'Sortino':>7} | {'MaxDD%':>7} | {'WinRate':>7} | {'Vol ($M)':>8} | {'Fills':>6}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for tier_key, tier_label, _ in FEE_TIERS:
        tier_res = results_by_tier[tier_key]
        for sym, res in tier_res.items():
            r = res.report
            print(
                f"{tier_label:<28} | {sym:<8} | {r.net_pnl_usd:>9.2f} | {r.spread_capture_usd:>9.2f} | "
                f"{r.directional_alpha_usd:>9.2f} | {r.adverse_selection_usd:>9.2f} | "
                f"{r.fees_usd:>8.2f} | {r.annualized_sharpe:>7.2f} | {r.sortino_ratio:>7.2f} | "
                f"{r.max_drawdown_pct:>6.2f}% | {r.win_rate * 100:>6.2f}% | "
                f"{r.total_volume_usd / 1e6:>8.2f} | {r.num_fills:>6d}"
            )
        print(sep)


def run_all_backtests(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    features_dir: Path = Path("data/features"),
    checkpoint_path: Path = Path("checkpoints/mft_distributional_best.pt"),
    ensemble_metrics_path: Path = Path("results/ensemble_alpha_metrics.json"),
    output_json_path: Path = Path("results/execution_attribution.json"),
    output_plot_path: Path = Path("results/mft_execution_tearsheet.png"),
) -> dict:
    """Calibrate per symbol on Validation split, lock parameters, and evaluate on Test."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Transformer checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)

    splits = build_purged_splits(symbols=symbols, features_dir=features_dir)
    baseline_preds = fit_predict_baselines(splits)
    model, _ = load_transformer_from_checkpoint(checkpoint_path, device=device)

    val_y, tf_val_mu, _ = predict_dataset(model, splits.val_dataset, device=device)
    weights = _load_or_fit_ensemble_weights(
        ensemble_metrics_path=ensemble_metrics_path,
        val_y=val_y,
        tf_val_mu=tf_val_mu,
        baseline_preds=baseline_preds,
    )

    calibrated_controllers: dict[str, AvellanedaStoikovController] = {}
    calibrated_params: dict[str, dict] = {}
    test_market_data: dict[str, dict[str, np.ndarray]] = {}
    timestamps_by_symbol: dict[str, np.ndarray] = {}

    for sym_raw in symbols:
        sym = sym_raw.upper()

        # 1. Calibrate on Validation split ONLY
        va_ds = splits.val_by_symbol[sym]
        va_y_sym, tf_va_mu, tf_va_sig = predict_dataset(model, va_ds, device=device)
        val_bars_df = _load_split_market_bars(sym, "val", features_dir=features_dir)
        if len(val_bars_df) != len(va_y_sym):
            raise RuntimeError(
                f"Val alignment mismatch for {sym}: bars={len(val_bars_df)} vs val_ds={len(va_y_sym)}"
            )
        val_md = _build_market_dict(
            val_bars_df,
            baseline_preds["ridge"]["val_by_symbol"][sym],
            baseline_preds["lightgbm"]["val_by_symbol"][sym],
            tf_va_mu,
            tf_va_sig,
            weights,
        )
        ctrl, cal_info = calibrate_symbol_on_validation(sym, val_md, maker_fee_bps=-0.5)
        calibrated_controllers[sym] = ctrl
        calibrated_params[sym] = cal_info

        # 2. Prepare held-out Test split market data
        te_ds = splits.test_by_symbol[sym]
        te_y_sym, tf_te_mu, tf_te_sig = predict_dataset(model, te_ds, device=device)
        test_bars_df = _load_split_market_bars(sym, "test", features_dir=features_dir)
        if len(test_bars_df) != len(te_y_sym):
            raise RuntimeError(
                f"Test alignment mismatch for {sym}: bars={len(test_bars_df)} vs test_ds={len(te_y_sym)}"
            )
        timestamps_by_symbol[sym] = test_bars_df["timestamp"].to_numpy()
        test_market_data[sym] = _build_market_dict(
            test_bars_df,
            baseline_preds["ridge"]["test_by_symbol"][sym],
            baseline_preds["lightgbm"]["test_by_symbol"][sym],
            tf_te_mu,
            tf_te_sig,
            weights,
        )

    # 3. Evaluate locked parameters once on held-out Test split across fee tiers
    results_by_tier: dict[str, dict[str, BacktestResult]] = {}
    json_payload: dict[str, dict] = {
        "calibrated_params": calibrated_params,
        "fee_tiers": {},
    }

    for tier_key, tier_label, fee_bps in FEE_TIERS:
        results_by_tier[tier_key] = {}
        tier_dict: dict[str, dict] = {}
        for sym_raw in symbols:
            sym = sym_raw.upper()
            md = test_market_data[sym]
            res = run_symbol_backtest(
                symbol=sym,
                high=md["high"],
                low=md["low"],
                close=md["close"],
                volume=md["volume"],
                mu_30s=md["mu_30s"],
                mu_120s=md["mu_120s"],
                sigma_30s=md["sigma_30s"],
                sigma_120s=md["sigma_120s"],
                controller=calibrated_controllers[sym],
                maker_fee_bps=fee_bps,
                fee_tier=tier_key,
            )
            results_by_tier[tier_key][sym] = res
            tier_dict[sym] = res.report.to_dict()

        json_payload["fee_tiers"][tier_key] = {
            "label": tier_label,
            "maker_fee_bps": fee_bps,
            "symbols": tier_dict,
            "portfolio_totals": {
                "net_pnl_usd": float(sum(d["net_pnl_usd"] for d in tier_dict.values())),
                "spread_capture_usd": float(sum(d["spread_capture_usd"] for d in tier_dict.values())),
                "directional_alpha_usd": float(sum(d["directional_alpha_usd"] for d in tier_dict.values())),
                "adverse_selection_usd": float(sum(d["adverse_selection_usd"] for d in tier_dict.values())),
                "fees_usd": float(sum(d["fees_usd"] for d in tier_dict.values())),
                "total_volume_usd": float(sum(d["total_volume_usd"] for d in tier_dict.values())),
                "num_fills": int(sum(d["num_fills"] for d in tier_dict.values())),
            },
        }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)
    logger.info("Saved execution attribution JSON to %s", output_json_path)

    plot_execution_tearsheet(
        results_by_tier=results_by_tier,
        timestamps_by_symbol=timestamps_by_symbol,
        output_path=output_plot_path,
    )
    print_execution_table(results_by_tier)
    return json_payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_all_backtests()


if __name__ == "__main__":
    main()
