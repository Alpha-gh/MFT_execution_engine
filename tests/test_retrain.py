"""Tests for LiveBarRecorder, Champion/Challenger promotion gate, and retrain API."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import torch
from fastapi.testclient import TestClient

import src.serving.app as serving_app
from src.models.distributional_transformer import DistributionalPatchTransformer
from src.models.retrain import (
    _merge_historical_and_live_bars,
    apply_promotion_gate,
    run_rolling_retrain,
)
from src.oms.live_recorder import BAR_SCHEMA, LiveBarRecorder
from src.oms.risk_guard import FeatureDriftMonitor


def test_live_bar_recorder_aggregates_and_deduplicates(tmp_path: Path) -> None:
    """Verify LiveBarRecorder aggregates 5s bars, handles REST fallback, and deduplicates."""

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/depth":
            return httpx.Response(
                200,
                json={
                    "bids": [["100.0", "12.0"], ["99.5", "8.0"]],
                    "asks": [["100.2", "10.0"], ["100.8", "5.0"]],
                },
            )
        if request.url.path == "/fapi/v1/openInterest":
            return httpx.Response(200, json={"openInterest": "2500.0"})
        if request.url.path == "/futures/data/topLongShortAccountRatio":
            return httpx.Response(429, json={"msg": "rate limit"})  # fallback test
        return httpx.Response(404)

    async def _run() -> None:
        client = httpx.AsyncClient(
            base_url="https://fapi.binance.com",
            transport=httpx.MockTransport(_mock_handler),
        )
        rec = LiveBarRecorder(symbol="SOLUSDT", output_dir=tmp_path, http_client=client)
        await rec.poll_rest_metrics(mid_price=100.1, force=True)
        assert rec.bid_depth_1pct == 20.0
        assert rec.ask_depth_1pct == 15.0
        assert rec.sum_open_interest_value == 2500.0 * 100.1
        assert rec.count_toptrader_long_short_ratio == 1.0  # fallback preserved

        t0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        rec.record_snapshot({"mid_price": 100.0, "high": 100.2, "low": 99.9, "volume": 2.0, "buy_vol": 1.2, "sell_vol": 0.8, "trade_count": 3}, ts=t0)
        rec.record_snapshot({"mid_price": 100.5, "high": 100.6, "low": 100.0, "volume": 3.0, "buy_vol": 2.0, "sell_vol": 1.0, "trade_count": 4}, ts=t0 + timedelta(seconds=2))
        rec.record_snapshot({"mid_price": 101.0, "high": 101.1, "low": 100.8, "volume": 1.5, "buy_vol": 1.0, "sell_vol": 0.5, "trade_count": 2}, ts=t0 + timedelta(seconds=5))
        rec.flush(include_current=True)

        # Record overlapping bar at t0+5s and flush again -> must deduplicate
        rec.record_snapshot({"mid_price": 101.2, "high": 101.3, "low": 100.9, "volume": 4.0, "buy_vol": 3.0, "sell_vol": 1.0, "trade_count": 5}, ts=t0 + timedelta(seconds=5))
        rec.flush(include_current=True)
        await client.aclose()

    asyncio.run(_run())

    df = pl.read_parquet(tmp_path / "SOLUSDT_live.parquet").sort("timestamp")
    assert len(df) == 2
    assert df["timestamp"].n_unique() == 2
    assert df["close"][1] == 101.2


def test_champion_challenger_promotion_and_rejection_gate(tmp_path: Path) -> None:
    """Verify degraded Challenger is rejected without overwrite and superior Challenger promotes."""
    model_cfg = {
        "in_features": 6,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
        "seq_len": 72,
        "patch_len": 6,
        "stride": 3,
        "num_horizons": 2,
        "dropout": 0.1,
    }
    champ = DistributionalPatchTransformer(**model_cfg)
    chal = DistributionalPatchTransformer(**model_cfg)
    with torch.no_grad():
        for p in chal.parameters():
            p.add_(1.0)

    ckpt_path = tmp_path / "mft_distributional_best.pt"
    ens_path = tmp_path / "ensemble_alpha_metrics.json"
    psi_dir = tmp_path / "psi_bins"
    hist_path = tmp_path / "retrain_history.json"

    champ_state = {k: v.clone() for k, v in champ.state_dict().items()}
    torch.save({"val_mean_rank_ic": 0.02, "in_features": 6, "model_config": model_cfg, "model_state_dict": champ_state}, ckpt_path)
    orig_weights = {"30s": {"ridge": 1.0, "lightgbm": 0.0, "patch_transformer": 0.0}, "120s": {"ridge": 0.8, "lightgbm": 0.0, "patch_transformer": 0.2}}
    ens_path.write_text(json.dumps({"weights": orig_weights}), encoding="utf-8")

    rng = np.random.default_rng(1)
    ref_feats = {"SOLUSDT": rng.normal(0.0, 1.0, size=(500, 6))}
    psi_dir.mkdir(parents=True, exist_ok=True)
    FeatureDriftMonitor.from_reference_array(ref_feats["SOLUSDT"]).save(psi_dir / "SOLUSDT_psi.json")
    orig_psi_bytes = (psi_dir / "SOLUSDT_psi.json").read_bytes()

    chal_weights = {"30s": {"ridge": 0.5, "lightgbm": 0.0, "patch_transformer": 0.5}, "120s": {"ridge": 0.5, "lightgbm": 0.0, "patch_transformer": 0.5}}

    # 1. Degraded Challenger (val_rank_ic < 0) -> REJECTED, Champion untouched
    rej = apply_promotion_gate(
        champion_val_rank_ic=0.02,
        challenger_val_rank_ic=-0.015,
        challenger_state_dict=chal.state_dict(),
        challenger_weights=chal_weights,
        model_config=model_cfg,
        feature_cols=[f"f{i}" for i in range(6)],
        train_features_by_symbol={"SOLUSDT": rng.normal(3.0, 1.0, size=(500, 6))},
        checkpoint_path=ckpt_path,
        ensemble_metrics_path=ens_path,
        psi_bins_dir=psi_dir,
        retrain_history_path=hist_path,
    )
    assert rej["status"] == "REJECTED"
    assert rej["promoted"] is False
    loaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded_ckpt["val_mean_rank_ic"] == 0.02
    assert json.loads(ens_path.read_text(encoding="utf-8"))["weights"] == orig_weights
    assert (psi_dir / "SOLUSDT_psi.json").read_bytes() == orig_psi_bytes

    # 2. Superior Challenger (0.045 >= 0.02 - 0.002 and > 0) -> PROMOTED, PSI bins updated
    shifted_feats = {"SOLUSDT": rng.normal(2.5, 1.0, size=(500, 6))}
    prom = apply_promotion_gate(
        champion_val_rank_ic=0.02,
        challenger_val_rank_ic=0.045,
        challenger_state_dict=chal.state_dict(),
        challenger_weights=chal_weights,
        model_config=model_cfg,
        feature_cols=[f"f{i}" for i in range(6)],
        train_features_by_symbol=shifted_feats,
        checkpoint_path=ckpt_path,
        ensemble_metrics_path=ens_path,
        psi_bins_dir=psi_dir,
        retrain_history_path=hist_path,
    )
    assert prom["status"] == "PROMOTED"
    assert prom["promoted"] is True
    loaded_ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded_ckpt2["val_mean_rank_ic"] == 0.045
    assert json.loads(ens_path.read_text(encoding="utf-8"))["weights"] == chal_weights
    # New PSI monitor built on N(2.5, 1.0) must see N(2.5, 1.0) as OK (low PSI)
    reloaded_mon = FeatureDriftMonitor.load(psi_dir / "SOLUSDT_psi.json")
    assert reloaded_mon.evaluate(shifted_feats["SOLUSDT"]).mean_psi < 0.05

    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    assert len(hist) == 2


def test_rolling_retrain_end_to_end_synthetic(tmp_path: Path) -> None:
    """Verify run_rolling_retrain executes fine-tuning + gate on synthetic Parquet."""
    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    n_rows = 600
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    ts = [start + timedelta(seconds=5 * i) for i in range(n_rows)]
    rng = np.random.default_rng(7)

    f1 = rng.normal(size=n_rows)
    f2 = rng.normal(size=n_rows)
    f3 = rng.normal(size=n_rows)
    y30 = 2.0 * f1 + rng.normal(scale=0.5, size=n_rows)
    y120 = 3.0 * f2 + rng.normal(scale=0.5, size=n_rows)

    df = pl.DataFrame(
        {
            "timestamp": ts,
            "open": np.ones(n_rows),
            "close": np.ones(n_rows),
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "target_ret_6_bps": y30,
            "target_ret_24_bps": y120,
            "target_rv_6": np.abs(rng.normal(size=n_rows)),
            "target_rv_24": np.abs(rng.normal(size=n_rows)),
        }
    )
    df.write_parquet(feat_dir / "SOLUSDT_mft.parquet")

    cfg = {
        "in_features": 3,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
        "seq_len": 72,
        "patch_len": 6,
        "stride": 3,
        "num_horizons": 2,
        "dropout": 0.1,
    }
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {"val_mean_rank_ic": 0.0, "in_features": 3, "model_config": cfg, "model_state_dict": DistributionalPatchTransformer(**cfg).state_dict()},
        ckpt_path,
    )

    res = run_rolling_retrain(
        symbols=("SOLUSDT",),
        finetune_epochs=1,
        lr=1e-4,
        data_dir=tmp_path / "data",
        checkpoint_path=ckpt_path,
        ensemble_metrics_path=tmp_path / "ens.json",
        retrain_history_path=tmp_path / "hist.json",
        psi_bins_dir=tmp_path / "psi_bins",
        refresh_download=False,
        rebuild_features=False,
        batch_size=64,
    )
    assert res["status"] in {"PROMOTED", "REJECTED"}
    assert (tmp_path / "hist.json").exists()


def test_retrain_api_endpoints_and_hot_reload(monkeypatch) -> None:
    """Verify POST /api/retrain and GET /api/retrain/status without blocking server."""
    reload_called = {"count": 0}

    def _fake_retrain(**kwargs):
        return {
            "status": "PROMOTED",
            "promoted": True,
            "champion_val_rank_ic": 0.0136,
            "challenger_val_rank_ic": 0.0285,
        }

    def _fake_reload(app):
        reload_called["count"] += 1

    monkeypatch.setattr(serving_app, "run_rolling_retrain", _fake_retrain)
    monkeypatch.setattr(serving_app, "_hot_reload_promoted_state", _fake_reload)

    with TestClient(serving_app.app) as client:
        r_init = client.get("/api/retrain/status")
        assert r_init.status_code == 200
        assert r_init.json()["status"] == "IDLE"

        r_post = client.post("/api/retrain")
        assert r_post.status_code == 200
        assert r_post.json()["status"] in {"RUNNING", "PROMOTED"}

        # Poll briefly until background task completes
        final_status = None
        for _ in range(30):
            r_poll = client.get("/api/retrain/status")
            final_status = r_poll.json()
            if final_status["status"] in {"PROMOTED", "REJECTED", "FAILED"}:
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "PROMOTED"
        assert final_status["challenger_val_rank_ic"] == 0.0285
        assert reload_called["count"] == 1


def test_merge_historical_and_live_bars_swapped_columns(tmp_path: Path) -> None:
    """Regression test: _merge_historical_and_live_bars handles swapped vwap/volume columns."""
    pq_dir = tmp_path / "parquet"
    agg_dir = pq_dir / "aggTrades" / "SOLUSDT"
    live_dir = tmp_path / "live"
    agg_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)
    agg_df = pl.DataFrame(
        {
            "timestamp": [t0, t0 + timedelta(seconds=5)],
            "agg_trade_id": [1, 2],
            "price": [100.0, 100.5],
            "quantity": [10.0, 12.0],
            "first_trade_id": [1, 2],
            "last_trade_id": [1, 2],
            "is_buyer_maker": [False, True],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    agg_df.write_parquet(agg_dir / "2026-12-14.parquet")

    # Live bar parquet has BAR_SCHEMA order (vwap BEFORE volume), whereas build_symbol_bars_from_parquet
    # produces volume BEFORE vwap. Include one overlapping timestamp and one new timestamp.
    live_rows = [
        {
            "timestamp": t0 + timedelta(seconds=5),
            "open": 100.5,
            "high": 100.8,
            "low": 100.4,
            "close": 100.6,
            "vwap": 100.55,
            "volume": 20.0,
            "buy_vol": 12.0,
            "sell_vol": 8.0,
            "trade_count": 5.0,
            "bid_depth_1pct": 50.0,
            "ask_depth_1pct": 40.0,
            "bid_depth_2pct": 90.0,
            "ask_depth_2pct": 85.0,
            "sum_open_interest_value": 1e7,
            "count_toptrader_long_short_ratio": 1.1,
        },
        {
            "timestamp": t0 + timedelta(seconds=10),
            "open": 100.6,
            "high": 101.0,
            "low": 100.5,
            "close": 100.9,
            "vwap": 100.75,
            "volume": 15.0,
            "buy_vol": 9.0,
            "sell_vol": 6.0,
            "trade_count": 4.0,
            "bid_depth_1pct": 52.0,
            "ask_depth_1pct": 41.0,
            "bid_depth_2pct": 92.0,
            "ask_depth_2pct": 86.0,
            "sum_open_interest_value": 1e7,
            "count_toptrader_long_short_ratio": 1.1,
        },
    ]
    pl.DataFrame(live_rows, schema=BAR_SCHEMA).write_parquet(live_dir / "SOLUSDT_live.parquet")

    merged = _merge_historical_and_live_bars("SOLUSDT", pq_dir, live_dir)
    assert len(merged) == 3
    assert merged["close"].to_list() == [100.0, 100.6, 100.9]

