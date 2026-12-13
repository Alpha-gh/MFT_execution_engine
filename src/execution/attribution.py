"""Institutional PnL attribution and risk/performance metrics for MFT market making."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

BARS_PER_HOUR_5S = 720  # 3600s / 5s
HOURS_PER_YEAR = 8760.0  # 365 * 24 hours per year (24/7 crypto)
BARS_PER_YEAR_5S = HOURS_PER_YEAR * BARS_PER_HOUR_5S


@dataclass(frozen=True)
class FillRecord:
    """Single executed passive limit fill."""

    bar_idx: int
    side: int  # +1 for buy, -1 for sell
    mid_price: float
    fill_price: float
    qty_base: float
    notional_usd: float
    fee_usd: float
    spread_capture_usd: float


@dataclass(frozen=True)
class AttributionReport:
    """Complete PnL attribution and risk metrics for one backtest run."""

    net_pnl_usd: float
    spread_capture_usd: float
    directional_alpha_usd: float
    adverse_selection_usd: float
    fees_usd: float
    annualized_sharpe: float
    sortino_ratio: float
    max_drawdown_pct: float
    win_rate: float
    total_volume_usd: float
    inventory_mean_utilization: float
    inventory_max_utilization: float
    num_fills: int
    num_buys: int
    num_sells: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_attribution_report(
    mid_prices: np.ndarray,
    cum_pnl_usd: np.ndarray,
    inventory_usd: np.ndarray,
    fills: list[FillRecord],
    max_inventory_usd: float,
    adverse_horizon_bars: int = 6,
) -> AttributionReport:
    """Compute exact PnL decomposition and risk statistics from a backtest trajectory."""
    n_bars = len(mid_prices)
    net_pnl = float(cum_pnl_usd[-1]) if n_bars > 0 else 0.0

    spread_capture = float(sum(f.spread_capture_usd for f in fills))
    total_fees = float(sum(f.fee_usd for f in fills))
    total_volume = float(sum(f.notional_usd for f in fills))
    num_buys = sum(1 for f in fills if f.side > 0)
    num_sells = sum(1 for f in fills if f.side < 0)

    adverse_selection = 0.0
    winning_fills = 0
    for f in fills:
        look_idx = min(f.bar_idx + adverse_horizon_bars, n_bars - 1)
        signed_qty = f.side * f.qty_base
        post_drift = signed_qty * float(mid_prices[look_idx] - f.mid_price)
        if post_drift < 0.0:
            adverse_selection += post_drift
        fill_net = f.spread_capture_usd + post_drift - f.fee_usd
        if fill_net > 0.0:
            winning_fills += 1

    # Remaining mark-to-market inventory PnL driven by directional drift.
    # Preserves exact identity:
    # spread_capture + directional_alpha + adverse_selection - fees == net_pnl
    total_mtm_pnl = net_pnl + total_fees - spread_capture
    directional_alpha = total_mtm_pnl - adverse_selection

    # Risk-adjusted return metrics resampled to 1-hour intervals (annualized by sqrt(8760))
    if n_bars > 1:
        equity = max_inventory_usd + cum_pnl_usd
        if n_bars >= BARS_PER_HOUR_5S * 2:
            # 1-hour endpoints every 720 5-second bars
            hourly_ends = equity[BARS_PER_HOUR_5S - 1 :: BARS_PER_HOUR_5S]
            if (n_bars % BARS_PER_HOUR_5S) != 0:
                hourly_ends = np.append(hourly_ends, equity[-1])
            hourly_series = np.concatenate([[max_inventory_usd], hourly_ends])
            hourly_returns = np.diff(hourly_series) / np.maximum(hourly_series[:-1], 1e-8)
            ann_scale = math.sqrt(HOURS_PER_YEAR)
        else:
            # Fallback for short synthetic test series (< 2 hours)
            pnl_diff = np.diff(cum_pnl_usd, prepend=0.0)
            hourly_returns = pnl_diff / max(max_inventory_usd, 1e-8)
            ann_scale = math.sqrt(BARS_PER_YEAR_5S)

        mean_ret = float(np.mean(hourly_returns))
        std_ret = float(np.std(hourly_returns))
        sharpe = (mean_ret / std_ret * ann_scale) if std_ret > 1e-12 else 0.0

        downside = np.minimum(0.0, hourly_returns)
        downside_std = float(np.sqrt(np.mean(downside ** 2)))
        sortino = (mean_ret / downside_std * ann_scale) if downside_std > 1e-12 else 0.0

        running_peak = np.maximum.accumulate(np.maximum(equity, max_inventory_usd))
        dd_pct = float(np.max((running_peak - equity) / np.maximum(running_peak, 1e-8)) * 100.0)
    else:
        sharpe = 0.0
        sortino = 0.0
        dd_pct = 0.0

    win_rate = (winning_fills / len(fills)) if fills else 0.0
    abs_util = np.abs(inventory_usd) / max(max_inventory_usd, 1e-8)
    inv_mean_util = float(np.mean(abs_util)) if n_bars > 0 else 0.0
    inv_max_util = float(np.max(abs_util)) if n_bars > 0 else 0.0

    return AttributionReport(
        net_pnl_usd=net_pnl,
        spread_capture_usd=spread_capture,
        directional_alpha_usd=float(directional_alpha),
        adverse_selection_usd=float(adverse_selection),
        fees_usd=total_fees,
        annualized_sharpe=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown_pct=dd_pct,
        win_rate=float(win_rate),
        total_volume_usd=total_volume,
        inventory_mean_utilization=inv_mean_util,
        inventory_max_utilization=inv_max_util,
        num_fills=len(fills),
        num_buys=num_buys,
        num_sells=num_sells,
    )
