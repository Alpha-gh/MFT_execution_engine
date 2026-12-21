"""Rolling Retraining & Champion/Challenger Promotion Gate for MFT Alpha Models."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.bars import build_symbol_bars_from_parquet
from src.data.downloader import download_binance_vision
from src.data.features import build_feature_matrix
from src.data.targets import compute_targets
from src.models.baselines import HORIZON_NAMES
from src.models.dataset import (
    DEFAULT_SYMBOLS,
    RET_TARGET_COLS,
    RV_TARGET_COLS,
    MultiAssetMFTDataset,
    _SymbolSequenceSlice,
    detect_feature_columns,
)
from src.models.distributional_transformer import GaussianNLLWithICLoss
from src.models.ensemble import ENSEMBLE_COMPONENTS, fit_stacking_weights
from src.models.train import load_transformer_from_checkpoint, mean_rank_ic, predict_dataset
from src.oms.live_recorder import BAR_SCHEMA
from src.oms.risk_guard import FeatureDriftMonitor

logger = logging.getLogger(__name__)


def _merge_historical_and_live_bars(
    symbol: str,
    parquet_dir: Path,
    live_dir: Path,
) -> pl.DataFrame:
    """Load historical 5s bars and merge any recorded live 5s bars cleanly."""
    sym = symbol.upper()
    hist_bars = build_symbol_bars_from_parquet(sym, parquet_dir).cast(BAR_SCHEMA)
    live_path = live_dir / f"{sym}_live.parquet"
    if not live_path.exists():
        return hist_bars

    live_bars = pl.read_parquet(live_path)
    if live_bars.is_empty():
        return hist_bars

    live_bars = live_bars.cast(hist_bars.schema).select(hist_bars.columns)
    merged = (
        pl.concat([hist_bars, live_bars], how="vertical_relaxed")
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )
    # Keep 5s grid contiguous across any gap between historical and live data
    merged = merged.upsample(time_column="timestamp", every="5s")
    merged = merged.with_columns(pl.col("close").forward_fill()).filter(
        pl.col("close").is_not_null()
    )
    merged = merged.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        pl.coalesce([pl.col("open"), pl.col("close")]).alias("open"),
        pl.coalesce([pl.col("high"), pl.col("close")]).alias("high"),
        pl.coalesce([pl.col("low"), pl.col("close")]).alias("low"),
        pl.coalesce([pl.col("vwap"), pl.col("close")]).alias("vwap"),
        pl.col("volume").fill_null(0.0),
        pl.col("buy_vol").fill_null(0.0),
        pl.col("sell_vol").fill_null(0.0),
        pl.col("trade_count").fill_null(0.0),
        pl.col("bid_depth_1pct").forward_fill().fill_null(0.0),
        pl.col("ask_depth_1pct").forward_fill().fill_null(0.0),
        pl.col("bid_depth_2pct").forward_fill().fill_null(0.0),
        pl.col("ask_depth_2pct").forward_fill().fill_null(0.0),
        pl.col("sum_open_interest_value").forward_fill(),
        pl.col("count_toptrader_long_short_ratio").forward_fill(),
    )
    return merged


def _refresh_feature_lake(
    symbols: Sequence[str],
    data_dir: Path,
    refresh_download: bool = True,
) -> dict[str, int]:
    """Refresh 30d Binance Data Vision lake, merge live bars, and rebuild features."""
    if refresh_download:
        try:
            asyncio.run(download_binance_vision(symbols=symbols, days=30, data_dir=data_dir))
        except Exception as exc:
            logger.warning("Binance Data Vision refresh failed (%s); using local Parquet.", exc)

    parquet_dir = data_dir / "parquet"
    live_dir = data_dir / "live"
    features_dir = data_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    ordered = [s.upper() for s in symbols]
    if "BTCUSDT" not in ordered and (parquet_dir / "aggTrades" / "BTCUSDT").exists():
        ordered = ["BTCUSDT"] + ordered

    bars_by_sym: dict[str, pl.DataFrame] = {}
    live_counts: dict[str, int] = {}

    for sym in ordered:
        live_path = live_dir / f"{sym}_live.parquet"
        live_counts[sym] = len(pl.read_parquet(live_path)) if live_path.exists() else 0
        bars_by_sym[sym] = _merge_historical_and_live_bars(sym, parquet_dir, live_dir)

    btc_bars = bars_by_sym.get("BTCUSDT")
    for sym in [s.upper() for s in symbols]:
        feat_df = build_feature_matrix(bars_by_sym[sym], btc_bars=btc_bars)
        final_df = compute_targets(feat_df, drop_tail_nulls=True)
        out_path = features_dir / f"{sym}_mft.parquet"
        tmp_path = out_path.with_suffix(".parquet.tmp")
        final_df.write_parquet(tmp_path, compression="zstd")
        tmp_path.replace(out_path)

    return live_counts


def apply_promotion_gate(
    champion_val_rank_ic: float,
    challenger_val_rank_ic: float,
    challenger_state_dict: dict[str, Any],
    challenger_weights: dict[str, dict[str, float]],
    model_config: dict[str, Any],
    feature_cols: list[str],
    train_features_by_symbol: dict[str, np.ndarray],
    checkpoint_path: Path,
    ensemble_metrics_path: Path,
    psi_bins_dir: Path,
    retrain_history_path: Path,
    audit_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Champion vs Challenger Rank IC and atomically promote or reject."""
    promoted = bool(
        challenger_val_rank_ic > 0.0
        and challenger_val_rank_ic >= champion_val_rank_ic - 0.002
    )
    status = "PROMOTED" if promoted else "REJECTED"

    if promoted:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "val_mean_rank_ic": float(challenger_val_rank_ic),
                "in_features": int(model_config["in_features"]),
                "feature_cols": feature_cols,
                "model_config": model_config,
                "model_state_dict": challenger_state_dict,
            },
            tmp_ckpt,
        )
        tmp_ckpt.replace(checkpoint_path)

        ens_payload: dict[str, Any] = {}
        if ensemble_metrics_path.exists():
            with open(ensemble_metrics_path, "r", encoding="utf-8") as f:
                ens_payload = json.load(f)
        ens_payload["weights"] = challenger_weights
        ens_payload["last_retrained_at"] = datetime.now(timezone.utc).isoformat()
        ens_payload["challenger_val_rank_ic"] = float(challenger_val_rank_ic)

        ensemble_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ens = ensemble_metrics_path.with_suffix(".json.tmp")
        with open(tmp_ens, "w", encoding="utf-8") as f:
            json.dump(ens_payload, f, indent=2)
        tmp_ens.replace(ensemble_metrics_path)

        psi_bins_dir.mkdir(parents=True, exist_ok=True)
        for sym, ref_arr in train_features_by_symbol.items():
            monitor = FeatureDriftMonitor.from_reference_array(ref_arr)
            monitor.save(psi_bins_dir / f"{sym}_psi.json")

        logger.info(
            "PROMOTED Challenger (val_rank_ic=%.4f >= %.4f - 0.002)",
            challenger_val_rank_ic,
            champion_val_rank_ic,
        )
    else:
        logger.warning(
            "REJECTED Challenger (val_rank_ic=%.4f vs Champion=%.4f)",
            challenger_val_rank_ic,
            champion_val_rank_ic,
        )

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "promoted": promoted,
        "champion_val_rank_ic": float(champion_val_rank_ic),
        "challenger_val_rank_ic": float(challenger_val_rank_ic),
        "weights": challenger_weights,
    }
    if audit_extra:
        record.update(audit_extra)

    history: list[dict[str, Any]] = []
    if retrain_history_path.exists():
        try:
            with open(retrain_history_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    history.append(record)
    retrain_history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_hist = retrain_history_path.with_suffix(".json.tmp")
    with open(tmp_hist, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    tmp_hist.replace(retrain_history_path)
    return record


def run_rolling_retrain(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    recent_weight: float = 2.0,
    finetune_epochs: int = 3,
    lr: float = 5e-5,
    data_dir: Path = Path("data"),
    checkpoint_path: Path = Path("checkpoints/mft_distributional_best.pt"),
    ensemble_metrics_path: Path = Path("results/ensemble_alpha_metrics.json"),
    retrain_history_path: Path = Path("results/retrain_history.json"),
    psi_bins_dir: Path = Path("checkpoints/psi_bins"),
    refresh_download: bool = True,
    rebuild_features: bool = True,
    batch_size: int = 512,
    val_hours: int = 12,
    recent_hours: int = 48,
    purge_bars: int = 72,
    seq_len: int = 72,
    seed: int = 42,
) -> dict[str, Any]:
    """Refresh data, fine-tune Challenger with recency weighting, and apply promotion gate."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    live_counts: dict[str, int] = {}
    if rebuild_features and (data_dir / "parquet" / "aggTrades").exists():
        live_counts = _refresh_feature_lake(
            symbols=symbols,
            data_dir=data_dir,
            refresh_download=refresh_download,
        )

    features_dir = data_dir / "features"
    train_slices: list[_SymbolSequenceSlice] = []
    val_slices: list[_SymbolSequenceSlice] = []
    sample_weights_list: list[np.ndarray] = []
    train_features_by_symbol: dict[str, np.ndarray] = {}
    feature_cols: list[str] | None = None

    recent_bars = recent_hours * 720
    target_val_bars = val_hours * 720

    for sym_raw in symbols:
        sym = sym_raw.upper()
        parquet_path = features_dir / f"{sym}_mft.parquet"
        df = pl.read_parquet(parquet_path).sort("timestamp")
        cols = detect_feature_columns(df)
        if feature_cols is None:
            feature_cols = cols

        feat_arr = np.nan_to_num(
            df.select(feature_cols).to_numpy().astype(np.float32, copy=False),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        y_ret_arr = df.select(list(RET_TARGET_COLS)).to_numpy().astype(np.float32, copy=False)
        y_rv_arr = df.select(list(RV_TARGET_COLS)).to_numpy().astype(np.float32, copy=False)

        n = len(df)
        val_bars = min(target_val_bars, max(seq_len + 16, int(0.15 * n)))
        train_end = n - val_bars - purge_bars
        val_start = train_end + purge_bars
        if train_end <= seq_len:
            raise ValueError(f"Insufficient rows ({n}) for rolling retrain on {sym}.")

        tr_slice = _SymbolSequenceSlice(
            sym, feat_arr[:train_end], y_ret_arr[:train_end], y_rv_arr[:train_end], seq_len=seq_len
        )
        va_slice = _SymbolSequenceSlice(
            sym, feat_arr[val_start:], y_ret_arr[val_start:], y_rv_arr[val_start:], seq_len=seq_len
        )
        train_slices.append(tr_slice)
        val_slices.append(va_slice)
        train_features_by_symbol[sym] = feat_arr[:train_end].astype(np.float64)

        w_sym = np.ones(tr_slice.num_samples, dtype=np.float64)
        cutoff = max(0, tr_slice.num_samples - recent_bars)
        w_sym[cutoff:] = float(recent_weight)
        sample_weights_list.append(w_sym)

    train_ds = MultiAssetMFTDataset(train_slices)
    recent_val_ds = MultiAssetMFTDataset(val_slices)
    sample_weights = np.concatenate(sample_weights_list)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if amp_enabled:
        torch.backends.cuda.enable_flash_sdp(False)

    # Evaluate current Champion on most recent 12h purged validation window
    champion_model, ckpt = load_transformer_from_checkpoint(checkpoint_path, device=device)
    model_config = ckpt.get(
        "model_config",
        {
            "in_features": len(feature_cols or []),
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "seq_len": seq_len,
            "patch_len": 6,
            "stride": 3,
            "num_horizons": 2,
            "dropout": 0.25,
        },
    )

    val_y, champ_val_mu, _ = predict_dataset(champion_model, recent_val_ds, device=device)
    champion_val_rank_ic = mean_rank_ic(val_y, champ_val_mu)

    # Clone Champion into Challenger for low-LR fine-tuning
    challenger_model = copy.deepcopy(champion_model).to(device)
    challenger_model.train()

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(train_ds),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    eff_batch = min(batch_size, max(16, len(train_ds)))
    train_loader = DataLoader(
        train_ds,
        batch_size=eff_batch,
        sampler=sampler,
        num_workers=0,
        pin_memory=amp_enabled,
        drop_last=False,
    )

    criterion = GaussianNLLWithICLoss(ic_weight=0.2)
    optimizer = torch.optim.AdamW(challenger_model.parameters(), lr=lr, weight_decay=5e-2)
    total_steps = max(1, finetune_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_chal_ic = -float("inf")
    best_chal_state = copy.deepcopy(challenger_model.state_dict())

    for epoch in range(1, finetune_epochs + 1):
        challenger_model.train()
        for x, y_ret, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y_ret = y_ret.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred = challenger_model(x)
                loss = criterion(pred.float(), y_ret)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(challenger_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        _, ep_mu, _ = predict_dataset(challenger_model, recent_val_ds, device=device)
        ep_ic = mean_rank_ic(val_y, ep_mu)
        logger.info("Retrain epoch %d/%d | challenger_val_rank_ic=%.4f", epoch, finetune_epochs, ep_ic)
        if ep_ic > best_chal_ic:
            best_chal_ic = ep_ic
            best_chal_state = copy.deepcopy(challenger_model.state_dict())

    challenger_model.load_state_dict(best_chal_state)
    _, chal_val_mu, _ = predict_dataset(challenger_model, recent_val_ds, device=device)

    # Refit Ridge & LightGBM with recency weighting & compute Challenger stacking weights
    x_tr_tab, y_tr_tab = train_ds.get_tabular_xy()
    x_val_tab, _ = recent_val_ds.get_tabular_xy()

    challenger_weights: dict[str, dict[str, float]] = {}
    for h_idx, h_name in enumerate(HORIZON_NAMES):
        ridge = Ridge(alpha=10.0)
        ridge.fit(x_tr_tab, y_tr_tab[:, h_idx], sample_weight=sample_weights)
        r_val = ridge.predict(x_val_tab)

        lgbm = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(x_tr_tab, y_tr_tab[:, h_idx], sample_weight=sample_weights)
        l_val = lgbm.predict(x_val_tab)

        val_mat = np.column_stack([r_val, l_val, chal_val_mu[:, h_idx]])
        w = fit_stacking_weights(val_mat, val_y[:, h_idx])
        challenger_weights[h_name] = {
            name: float(w[i]) for i, name in enumerate(ENSEMBLE_COMPONENTS)
        }

    return apply_promotion_gate(
        champion_val_rank_ic=champion_val_rank_ic,
        challenger_val_rank_ic=best_chal_ic,
        challenger_state_dict=best_chal_state,
        challenger_weights=challenger_weights,
        model_config=model_config,
        feature_cols=feature_cols or [],
        train_features_by_symbol=train_features_by_symbol,
        checkpoint_path=checkpoint_path,
        ensemble_metrics_path=ensemble_metrics_path,
        psi_bins_dir=psi_bins_dir,
        retrain_history_path=retrain_history_path,
        audit_extra={
            "symbols": [s.upper() for s in symbols],
            "finetune_epochs": finetune_epochs,
            "lr": lr,
            "recent_weight": recent_weight,
            "live_bars_merged": live_counts,
        },
    )
