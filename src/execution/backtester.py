"""Queue-aware bar-by-bar MFT market-making backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.execution.attribution import AttributionReport, FillRecord, compute_attribution_report
from src.execution.avellaneda_stoikov import AvellanedaStoikovController


@dataclass
class BacktestResult:
    """Full trajectory and attribution output for one symbol and fee tier."""

    symbol: str
    fee_tier: str
    maker_fee_bps: float
    cum_pnl_usd: np.ndarray
    inventory_usd: np.ndarray
    bid_quotes: np.ndarray
    ask_quotes: np.ndarray
    fills: list[FillRecord]
    report: AttributionReport


def run_symbol_backtest(
    symbol: str,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    mu_30s: np.ndarray,
    mu_120s: np.ndarray,
    sigma_30s: np.ndarray,
    sigma_120s: np.ndarray,
    controller: AvellanedaStoikovController,
    maker_fee_bps: float = -0.5,
    fee_tier: str = "institutional_maker",
) -> BacktestResult:
    """Simulate bar-by-bar Avellaneda-Stoikov market making over an out-of-sample split.

    At bar ``t`` (mid ``s_t = close[t]``), quotes are generated from ``(mu_120s[t], sigma_120s[t])``
    (or 30s when ``controller.horizon_sec <= 30``) and executed against bar ``t + 1``'s
    ``[low[t+1], high[t+1]]`` range when ``volume[t+1] > 0``.
    """
    n_bars = len(close)
    if not (
        len(high)
        == len(low)
        == len(volume)
        == len(mu_30s)
        == len(mu_120s)
        == len(sigma_30s)
        == len(sigma_120s)
        == n_bars
    ):
        raise ValueError("All price, volume, and prediction arrays must have equal length.")

    use_30s = controller.horizon_sec <= 30.0
    mu_arr = mu_30s if use_30s else mu_120s
    sig_arr = sigma_30s if use_30s else sigma_120s

    cum_pnl = np.zeros(n_bars, dtype=np.float64)
    inv_usd_traj = np.zeros(n_bars, dtype=np.float64)
    bid_quotes = np.full(n_bars, np.nan, dtype=np.float64)
    ask_quotes = np.full(n_bars, np.nan, dtype=np.float64)
    fills: list[FillRecord] = []

    cash_usd = 0.0
    qty_base = 0.0
    max_inv = controller.max_inventory_usd
    clip_usd = controller.clip_usd
    fee_mult = maker_fee_bps * 1e-4

    for t in range(n_bars - 1):
        s_t = float(close[t])
        inv_usd = qty_base * s_t
        inv_usd_traj[t] = inv_usd
        cum_pnl[t] = cash_usd + inv_usd

        norm_q = max(-1.0, min(1.0, inv_usd / max_inv))
        quote = controller.quote(
            mid_price=s_t,
            mu_bps=float(mu_arr[t]),
            sigma_bps=float(sig_arr[t]),
            norm_inventory=norm_q,
            sigma_30s_bps=float(sigma_30s[t]),
        )

        # Enforce strict [-max_inventory_usd, +max_inventory_usd] inventory bounds
        # and respect asymmetric quote-pull (None disables that side).
        can_buy = (quote.bid_quote is not None) and (inv_usd < max_inv - 1e-6)
        can_sell = (quote.ask_quote is not None) and (inv_usd > -max_inv + 1e-6)

        if can_buy:
            bid_quotes[t] = quote.bid_quote
        if can_sell:
            ask_quotes[t] = quote.ask_quote

        next_vol = float(volume[t + 1])
        if next_vol <= 0.0:
            continue

        next_low = float(low[t + 1])
        next_high = float(high[t + 1])

        buy_fill = can_buy and (quote.bid_quote is not None) and (next_low <= quote.bid_quote)
        sell_fill = can_sell and (quote.ask_quote is not None) and (next_high >= quote.ask_quote)

        if buy_fill and quote.bid_quote is not None:
            avail_buy_usd = min(clip_usd, max_inv - inv_usd)
            if avail_buy_usd > 1e-6:
                p_fill = quote.bid_quote
                d_qty = avail_buy_usd / p_fill
                fee = avail_buy_usd * fee_mult
                cash_usd -= avail_buy_usd + fee
                qty_base += d_qty
                inv_usd = qty_base * s_t
                fills.append(
                    FillRecord(
                        bar_idx=t,
                        side=1,
                        mid_price=s_t,
                        fill_price=p_fill,
                        qty_base=d_qty,
                        notional_usd=avail_buy_usd,
                        fee_usd=fee,
                        spread_capture_usd=d_qty * (s_t - p_fill),
                    )
                )

        if sell_fill and quote.ask_quote is not None:
            avail_sell_usd = min(clip_usd, max_inv + inv_usd)
            if avail_sell_usd > 1e-6:
                p_fill = quote.ask_quote
                d_qty = avail_sell_usd / p_fill
                fee = avail_sell_usd * fee_mult
                cash_usd += avail_sell_usd - fee
                qty_base -= d_qty
                inv_usd -= avail_sell_usd
                fills.append(
                    FillRecord(
                        bar_idx=t,
                        side=-1,
                        mid_price=s_t,
                        fill_price=p_fill,
                        qty_base=d_qty,
                        notional_usd=avail_sell_usd,
                        fee_usd=fee,
                        spread_capture_usd=d_qty * (p_fill - s_t),
                    )
                )

    if n_bars > 0:
        last_s = float(close[-1])
        inv_usd_traj[-1] = qty_base * last_s
        cum_pnl[-1] = cash_usd + inv_usd_traj[-1]

    report = compute_attribution_report(
        mid_prices=close,
        cum_pnl_usd=cum_pnl,
        inventory_usd=inv_usd_traj,
        fills=fills,
        max_inventory_usd=max_inv,
        adverse_horizon_bars=6,
    )

    return BacktestResult(
        symbol=symbol,
        fee_tier=fee_tier,
        maker_fee_bps=maker_fee_bps,
        cum_pnl_usd=cum_pnl,
        inventory_usd=inv_usd_traj,
        bid_quotes=bid_quotes,
        ask_quotes=ask_quotes,
        fills=fills,
        report=report,
    )
