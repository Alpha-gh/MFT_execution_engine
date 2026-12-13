"""Unit tests for AvellanedaStoikovController, MFT backtester, and PnL attribution."""

from __future__ import annotations

import math

import numpy as np

from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.execution.backtester import run_symbol_backtest


def test_long_inventory_shifts_quotes_downward() -> None:
    """Positive inventory q_t > 0 must strictly shift both bid and ask downward."""
    ctrl = AvellanedaStoikovController(
        gamma=0.15,
        kappa=1.5,
        horizon_sec=120.0,
        min_half_spread_bps=0.5,
        snr_gate=0.20,
        pull_snr_threshold=0.35,
    )
    neutral = ctrl.quote(mid_price=50_000.0, mu_bps=0.0, sigma_bps=12.0, norm_inventory=0.0)
    long_q = ctrl.quote(mid_price=50_000.0, mu_bps=0.0, sigma_bps=12.0, norm_inventory=0.5)
    short_q = ctrl.quote(mid_price=50_000.0, mu_bps=0.0, sigma_bps=12.0, norm_inventory=-0.5)

    assert neutral.bid_quote is not None and neutral.ask_quote is not None
    assert long_q.bid_quote is not None and long_q.ask_quote is not None
    assert short_q.bid_quote is not None and short_q.ask_quote is not None

    assert long_q.bid_quote < neutral.bid_quote
    assert long_q.ask_quote < neutral.ask_quote
    assert long_q.reservation_price < neutral.reservation_price
    assert short_q.bid_quote > neutral.bid_quote
    assert short_q.ask_quote > neutral.ask_quote
    assert neutral.bid_quote < neutral.ask_quote
    assert long_q.bid_quote < long_q.ask_quote


def test_higher_uncertainty_widens_optimal_spread_and_dynamic_floor() -> None:
    """Higher sigma_t and higher sigma_30s must widen the quoted spread."""
    ctrl = AvellanedaStoikovController(
        gamma=0.15,
        kappa=1.5,
        min_half_spread_bps=0.5,
        vol_spread_mult=0.50,
    )
    low_vol = ctrl.quote(
        mid_price=1_500.0, mu_bps=0.0, sigma_bps=5.0, norm_inventory=0.0, sigma_30s_bps=4.0
    )
    high_vol = ctrl.quote(
        mid_price=1_500.0, mu_bps=0.0, sigma_bps=20.0, norm_inventory=0.0, sigma_30s_bps=16.0
    )
    assert low_vol.bid_quote is not None and low_vol.ask_quote is not None
    assert high_vol.bid_quote is not None and high_vol.ask_quote is not None

    spread_low = low_vol.ask_quote - low_vol.bid_quote
    spread_high = high_vol.ask_quote - high_vol.bid_quote
    assert spread_high > spread_low
    assert high_vol.half_spread_bps > low_vol.half_spread_bps

    # Verify dynamic spread floor scales with sigma_30s when AS spread is smaller
    ctrl_small_gamma = AvellanedaStoikovController(
        gamma=0.01, kappa=10.0, min_half_spread_bps=0.5, vol_spread_mult=0.50
    )
    q_dyn = ctrl_small_gamma.quote(
        mid_price=100.0, mu_bps=0.0, sigma_bps=2.0, norm_inventory=0.0, sigma_30s_bps=10.0
    )
    assert q_dyn.half_spread_bps >= 5.0


def test_asymmetric_alpha_quote_pull_and_snr_gate() -> None:
    """Verify high positive SNR pulls ask, high negative SNR pulls bid, low SNR zeroes alpha."""
    ctrl = AvellanedaStoikovController(snr_gate=0.20, pull_snr_threshold=0.35)

    low_snr = ctrl.quote(mid_price=100.0, mu_bps=1.0, sigma_bps=10.0, norm_inventory=0.0)
    assert low_snr.alpha_hat_usd == 0.0
    assert low_snr.bid_quote is not None and low_snr.ask_quote is not None

    pos_snr = ctrl.quote(mid_price=100.0, mu_bps=5.0, sigma_bps=10.0, norm_inventory=0.0)
    assert pos_snr.bid_quote is not None
    assert pos_snr.ask_quote is None

    neg_snr = ctrl.quote(mid_price=100.0, mu_bps=-5.0, sigma_bps=10.0, norm_inventory=0.0)
    assert neg_snr.bid_quote is None
    assert neg_snr.ask_quote is not None


def test_pnl_attribution_exact_identity_and_hourly_sharpe() -> None:
    """Verify exact PnL attribution identity and hourly-resampled risk metrics."""
    rng = np.random.default_rng(123)
    n_bars = 2160  # 3 hours of 5s bars -> tests hourly resampling path
    rets = rng.normal(0.0, 0.0012, size=n_bars)
    close = 1_500.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.0015, size=n_bars)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.0015, size=n_bars)))
    volume = rng.uniform(10.0, 100.0, size=n_bars)
    mu_30 = rng.normal(0.0, 2.0, size=n_bars)
    mu_120 = rng.normal(0.0, 4.0, size=n_bars)
    sig_30 = np.full(n_bars, 6.0)
    sig_120 = np.full(n_bars, 10.0)

    ctrl = AvellanedaStoikovController(
        gamma=0.15,
        kappa=1.5,
        horizon_sec=120.0,
        min_half_spread_bps=0.5,
        max_inventory_usd=10_000.0,
        clip_usd=1_000.0,
        snr_gate=0.20,
        pull_snr_threshold=0.35,
        vol_spread_mult=0.50,
    )

    for fee_bps, tier in ((-0.5, "institutional_maker"), (1.0, "standard_vip")):
        res = run_symbol_backtest(
            symbol="ETHUSDT",
            high=high,
            low=low,
            close=close,
            volume=volume,
            mu_30s=mu_30,
            mu_120s=mu_120,
            sigma_30s=sig_30,
            sigma_120s=sig_120,
            controller=ctrl,
            maker_fee_bps=fee_bps,
            fee_tier=tier,
        )
        r = res.report
        assert r.num_fills > 0
        reconstructed = (
            r.spread_capture_usd
            + r.directional_alpha_usd
            + r.adverse_selection_usd
            - r.fees_usd
        )
        assert math.isclose(reconstructed, r.net_pnl_usd, abs_tol=1e-6)
        assert r.adverse_selection_usd <= 0.0
        assert math.isfinite(r.annualized_sharpe)
        assert math.isfinite(r.sortino_ratio)
        assert np.max(np.abs(res.inventory_usd)) <= ctrl.max_inventory_usd * 1.05
