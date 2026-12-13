"""Unit tests for 5s bar aggregation, cross-asset features, targets, and zero leakage."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from src.data.bars import build_bars
from src.data.features import ALL_FEATURE_COLS, build_feature_matrix
from src.data.targets import TARGET_COLS, compute_targets


def _make_synthetic_agg_trades(
    n_bars: int = 1200,
    base_price: float = 50_000.0,
    seed: int = 42,
    skip_indices: set[int] | None = None,
) -> pl.DataFrame:
    """Create synthetic aggTrades across ``n_bars`` 5-second buckets."""
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    skip = skip_indices or set()

    timestamps: list[datetime] = []
    prices: list[float] = []
    quantities: list[float] = []
    is_buyer_maker: list[bool] = []
    agg_ids: list[int] = []

    price = base_price
    trade_id = 1
    for i in range(n_bars):
        if i in skip:
            continue
        bar_ts = start + timedelta(seconds=5 * i)
        # 2 trades per bar (one buy-initiated, one sell-initiated)
        for j in range(2):
            price *= math.exp(float(rng.normal(0.0, 0.0004)))
            timestamps.append(bar_ts + timedelta(seconds=j * 2))
            prices.append(price)
            quantities.append(float(rng.uniform(0.1, 5.0)))
            is_buyer_maker.append(bool(j % 2 == 1))
            agg_ids.append(trade_id)
            trade_id += 1

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "agg_trade_id": agg_ids,
            "price": prices,
            "quantity": quantities,
            "first_trade_id": agg_ids,
            "last_trade_id": agg_ids,
            "is_buyer_maker": is_buyer_maker,
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))


def _make_synthetic_book_depth(n_bars: int = 1200, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(0, n_bars, 6):  # every 30s
        ts = start + timedelta(seconds=5 * i)
        for pct in (-2.0, -1.0, 1.0, 2.0):
            rows.append(
                {
                    "timestamp": ts,
                    "percentage": pct,
                    "depth": float(rng.uniform(50.0, 200.0)),
                    "notional": float(rng.uniform(1e6, 5e6)),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))


def _make_synthetic_metrics(n_bars: int = 1200, seed: int = 13) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    oi = 1e9
    for i in range(0, n_bars, 60):  # every 5m
        ts = start + timedelta(seconds=5 * i)
        oi *= 1.0 + float(rng.normal(0.0, 0.002))
        rows.append(
            {
                "timestamp": ts,
                "sum_open_interest_value": oi,
                "count_toptrader_long_short_ratio": float(rng.uniform(0.8, 1.5)),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))


def test_schema_zero_nans_and_target_math() -> None:
    """Verify exact output schema, zero NaNs/nulls after warmup, and bps target math."""
    n_bars = 1200
    btc_agg = _make_synthetic_agg_trades(n_bars=n_bars, base_price=60_000.0, seed=1, skip_indices={10, 11})
    eth_agg = _make_synthetic_agg_trades(n_bars=n_bars, base_price=3_000.0, seed=2)
    eth_bd = _make_synthetic_book_depth(n_bars=n_bars, seed=3)
    eth_met = _make_synthetic_metrics(n_bars=n_bars, seed=4)

    btc_bars = build_bars(btc_agg)
    eth_bars = build_bars(eth_agg, book_depth=eth_bd, metrics=eth_met)

    # Empty bars in BTC (indices 10, 11) must be contiguous with volume=0 and ffilled close
    assert btc_bars.height == n_bars
    empty_row = btc_bars.row(10, named=True)
    prev_row = btc_bars.row(9, named=True)
    assert empty_row["volume"] == 0.0
    assert empty_row["trade_count"] == 0.0
    assert empty_row["close"] == prev_row["close"]

    feat_df = build_feature_matrix(eth_bars, btc_bars=btc_bars, drop_warmup=True)
    final_df = compute_targets(feat_df, drop_tail_nulls=True)

    # Schema check
    for col in ALL_FEATURE_COLS:
        assert col in final_df.columns, f"Missing feature column: {col}"
    for col in TARGET_COLS:
        assert col in final_df.columns, f"Missing target column: {col}"

    # Zero nulls and zero NaNs
    for col in list(ALL_FEATURE_COLS) + list(TARGET_COLS):
        assert final_df[col].null_count() == 0, f"Nulls found in {col}"
        assert final_df[col].is_nan().sum() == 0, f"NaNs found in {col}"

    # Clipping check [-10.0, 10.0]
    for col in ALL_FEATURE_COLS:
        assert final_df[col].min() >= -10.0
        assert final_df[col].max() <= 10.0

    # Verify target bps math directly against raw bars
    unfiltered = compute_targets(feat_df, drop_tail_nulls=False)
    idx = 50
    c_t = unfiltered["close"][idx]
    c_t6 = unfiltered["close"][idx + 6]
    c_t24 = unfiltered["close"][idx + 24]
    expected_6_bps = 1e4 * math.log(c_t6 / c_t)
    expected_24_bps = 1e4 * math.log(c_t24 / c_t)
    assert math.isclose(unfiltered["target_ret_6_bps"][idx], expected_6_bps, rel_tol=1e-12)
    assert math.isclose(unfiltered["target_ret_24_bps"][idx], expected_24_bps, rel_tol=1e-12)


def test_zero_lookahead_leakage_after_index_1000() -> None:
    """Corrupting prices/volumes from index 1000 onward must leave features < 1000 identical."""
    n_bars = 1200
    btc_agg = _make_synthetic_agg_trades(n_bars=n_bars, base_price=60_000.0, seed=10)
    eth_agg = _make_synthetic_agg_trades(n_bars=n_bars, base_price=3_000.0, seed=11)
    eth_bd = _make_synthetic_book_depth(n_bars=n_bars, seed=12)
    eth_met = _make_synthetic_metrics(n_bars=n_bars, seed=13)

    btc_bars_clean = build_bars(btc_agg)
    eth_bars_clean = build_bars(eth_agg, book_depth=eth_bd, metrics=eth_met)
    feat_clean = build_feature_matrix(eth_bars_clean, btc_bars=btc_bars_clean, drop_warmup=False)

    # Corrupt bars from index 1000 onward
    cutoff_ts = eth_bars_clean["timestamp"][1000]
    eth_agg_corrupt = eth_agg.with_columns(
        pl.when(pl.col("timestamp") >= cutoff_ts)
        .then(pl.col("price") * 5.0)
        .otherwise(pl.col("price"))
        .alias("price"),
        pl.when(pl.col("timestamp") >= cutoff_ts)
        .then(pl.col("quantity") * 100.0)
        .otherwise(pl.col("quantity"))
        .alias("quantity"),
    )
    btc_agg_corrupt = btc_agg.with_columns(
        pl.when(pl.col("timestamp") >= cutoff_ts)
        .then(pl.col("price") * 3.0)
        .otherwise(pl.col("price"))
        .alias("price"),
    )

    btc_bars_corrupt = build_bars(btc_agg_corrupt)
    eth_bars_corrupt = build_bars(eth_agg_corrupt, book_depth=eth_bd, metrics=eth_met)
    feat_corrupt = build_feature_matrix(
        eth_bars_corrupt, btc_bars=btc_bars_corrupt, drop_warmup=False
    )

    pre_clean = feat_clean.slice(0, 1000).select(list(ALL_FEATURE_COLS))
    pre_corrupt = feat_corrupt.slice(0, 1000).select(list(ALL_FEATURE_COLS))

    for col in ALL_FEATURE_COLS:
        s_clean = pre_clean[col].to_numpy()
        s_corrupt = pre_corrupt[col].to_numpy()
        # Bit-for-bit equality (including NaNs/nulls in warmup)
        assert np.array_equal(s_clean, s_corrupt, equal_nan=True), (
            f"Look-ahead leakage detected in column {col} before index 1000!"
        )


def test_causal_join_asof_strictly_backward() -> None:
    """A bookDepth or metrics update at t + 1s must never appear in bar t."""
    t0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=5)

    agg = pl.DataFrame(
        {
            "timestamp": [t0, t1],
            "agg_trade_id": [1, 2],
            "price": [100.0, 101.0],
            "quantity": [1.0, 1.0],
            "first_trade_id": [1, 2],
            "last_trade_id": [1, 2],
            "is_buyer_maker": [False, False],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    # bookDepth update at t0 (bid=10) and t0 + 1s (bid=9999)
    bd = pl.DataFrame(
        {
            "timestamp": [
                t0,
                t0,
                t0 + timedelta(seconds=1),
                t0 + timedelta(seconds=1),
            ],
            "percentage": [-1.0, 1.0, -1.0, 1.0],
            "depth": [10.0, 20.0, 9999.0, 8888.0],
            "notional": [1000.0, 2000.0, 999900.0, 888800.0],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    # metrics update at t0 (oi=500) and t0 + 1s (oi=999999)
    met = pl.DataFrame(
        {
            "timestamp": [t0, t0 + timedelta(seconds=1)],
            "sum_open_interest_value": [500.0, 999_999.0],
            "count_toptrader_long_short_ratio": [1.1, 9.9],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))

    bars = build_bars(agg, book_depth=bd, metrics=met)
    row_t0 = bars.row(0, named=True)
    row_t1 = bars.row(1, named=True)

    # Bar at t0 must ONLY see t0 values, NOT t0 + 1s
    assert row_t0["bid_depth_1pct"] == 10.0
    assert row_t0["ask_depth_1pct"] == 20.0
    assert row_t0["sum_open_interest_value"] == 500.0
    assert row_t0["count_toptrader_long_short_ratio"] == 1.1

    # Bar at t1 (= t0 + 5s) may see the t0 + 1s update
    assert row_t1["bid_depth_1pct"] == 9999.0
    assert row_t1["ask_depth_1pct"] == 8888.0
    assert row_t1["sum_open_interest_value"] == 999_999.0
    assert row_t1["count_toptrader_long_short_ratio"] == 9.9
