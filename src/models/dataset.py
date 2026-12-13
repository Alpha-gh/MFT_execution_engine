"""Multi-Asset Purged Walk-Forward Dataset for 5-second MFT alpha modeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

DEFAULT_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")

RAW_BAR_COLS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "volume",
        "buy_vol",
        "sell_vol",
        "trade_count",
        "bid_depth_1pct",
        "ask_depth_1pct",
        "bid_depth_2pct",
        "ask_depth_2pct",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
    }
)

RET_TARGET_COLS: tuple[str, str] = ("target_ret_6_bps", "target_ret_24_bps")
RV_TARGET_COLS: tuple[str, str] = ("target_rv_6", "target_rv_24")


def detect_feature_columns(df: pl.DataFrame) -> list[str]:
    """Automatically detect normalized feature columns (excluding timestamp, raw bars, and target_*)."""
    return [
        col
        for col in df.columns
        if col != "timestamp"
        and not col.startswith("target_")
        and col not in RAW_BAR_COLS
    ]


class _SymbolSequenceSlice:
    """Contiguous single-symbol slice backing a MultiAssetMFTDataset."""

    def __init__(
        self,
        symbol: str,
        features: np.ndarray,
        y_ret: np.ndarray,
        y_rv: np.ndarray,
        seq_len: int,
    ) -> None:
        if len(features) < seq_len:
            raise ValueError(
                f"{symbol} split length ({len(features)}) is smaller than seq_len ({seq_len})."
            )
        self.symbol = symbol
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        self.y_ret = torch.from_numpy(np.ascontiguousarray(y_ret, dtype=np.float32))
        self.y_rv = torch.from_numpy(np.ascontiguousarray(y_rv, dtype=np.float32))
        self.seq_len = seq_len
        self.num_samples = len(features) - seq_len + 1

    def get_sample(self, local_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        end = local_idx + self.seq_len
        x = self.features[local_idx:end]
        target_idx = end - 1
        return x, self.y_ret[target_idx], self.y_rv[target_idx]

    def get_tabular_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X_last_bar, y_ret) aligned to the exact sequence endpoints."""
        offset = self.seq_len - 1
        x_tab = self.features[offset:].numpy()
        y_tab = self.y_ret[offset:].numpy()
        return x_tab, y_tab


class MultiAssetMFTDataset(Dataset):
    """Unified multi-asset PyTorch Dataset over one or more symbol slices."""

    def __init__(self, slices: Sequence[_SymbolSequenceSlice]) -> None:
        self.slices = list(slices)
        self.cum_sizes = np.cumsum([s.num_samples for s in self.slices])
        self.total_samples = int(self.cum_sizes[-1]) if len(self.cum_sizes) > 0 else 0
        self.num_features = int(self.slices[0].features.shape[1]) if self.slices else 0
        self.seq_len = int(self.slices[0].seq_len) if self.slices else 0

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.total_samples
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(f"Index {idx} out of bounds for length {self.total_samples}")

        slice_idx = int(np.searchsorted(self.cum_sizes, idx, side="right"))
        prev_cum = int(self.cum_sizes[slice_idx - 1]) if slice_idx > 0 else 0
        local_idx = idx - prev_cum
        return self.slices[slice_idx].get_sample(local_idx)

    def get_tabular_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return concatenated (X, y_ret) arrays for tabular baselines (Ridge, LightGBM)."""
        xs, ys = zip(*(s.get_tabular_xy() for s in self.slices))
        return np.vstack(xs), np.vstack(ys)


@dataclass
class PurgedSplits:
    train_dataset: MultiAssetMFTDataset
    val_dataset: MultiAssetMFTDataset
    test_dataset: MultiAssetMFTDataset
    test_by_symbol: dict[str, MultiAssetMFTDataset]
    feature_cols: list[str]
    val_by_symbol: dict[str, MultiAssetMFTDataset] | None = None


def build_purged_splits(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    seq_len: int = 72,
    warmup: int = 720,
    purge_bars: int = 72,
    features_dir: Path = Path("data/features"),
) -> PurgedSplits:
    """Load feature Parquets and split each symbol chronologically with purge gaps.

    Split proportions per symbol (after ``warmup``):
    - Train: ``[0, 0.70 * N)``
    - Purge: ``purge_bars``
    - Val:   ``[0.70 * N + purge_bars, 0.85 * N)``
    - Purge: ``purge_bars``
    - Test:  ``[0.85 * N + purge_bars, N)``
    """
    train_slices: list[_SymbolSequenceSlice] = []
    val_slices: list[_SymbolSequenceSlice] = []
    test_slices: list[_SymbolSequenceSlice] = []
    val_by_symbol: dict[str, MultiAssetMFTDataset] = {}
    test_by_symbol: dict[str, MultiAssetMFTDataset] = {}
    feature_cols: list[str] | None = None

    for sym in symbols:
        sym_upper = sym.upper()
        parquet_path = features_dir / f"{sym_upper}_mft.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Feature file not found: {parquet_path}")

        df = pl.read_parquet(parquet_path).sort("timestamp")
        if warmup > 0:
            df = df.slice(warmup)

        detected = detect_feature_columns(df)
        if feature_cols is None:
            feature_cols = detected
        elif detected != feature_cols:
            raise ValueError(
                f"Feature schema mismatch for {sym_upper}: {detected} != {feature_cols}"
            )

        feat_arr = np.nan_to_num(
            df.select(feature_cols).to_numpy().astype(np.float32, copy=False),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        y_ret_arr = df.select(list(RET_TARGET_COLS)).to_numpy().astype(np.float32, copy=False)
        y_rv_arr = df.select(list(RV_TARGET_COLS)).to_numpy().astype(np.float32, copy=False)

        n = len(df)
        train_end = int(0.70 * n)
        val_start = train_end + purge_bars
        val_end = int(0.85 * n)
        test_start = val_end + purge_bars

        if val_start >= val_end or test_start >= n:
            raise ValueError(
                f"Dataset too small (n={n}) for 70/15/15 split with purge_bars={purge_bars}."
            )

        tr_slice = _SymbolSequenceSlice(
            sym_upper,
            feat_arr[:train_end],
            y_ret_arr[:train_end],
            y_rv_arr[:train_end],
            seq_len=seq_len,
        )
        va_slice = _SymbolSequenceSlice(
            sym_upper,
            feat_arr[val_start:val_end],
            y_ret_arr[val_start:val_end],
            y_rv_arr[val_start:val_end],
            seq_len=seq_len,
        )
        te_slice = _SymbolSequenceSlice(
            sym_upper,
            feat_arr[test_start:],
            y_ret_arr[test_start:],
            y_rv_arr[test_start:],
            seq_len=seq_len,
        )

        train_slices.append(tr_slice)
        val_slices.append(va_slice)
        test_slices.append(te_slice)
        val_by_symbol[sym_upper] = MultiAssetMFTDataset([va_slice])
        test_by_symbol[sym_upper] = MultiAssetMFTDataset([te_slice])

    return PurgedSplits(
        train_dataset=MultiAssetMFTDataset(train_slices),
        val_dataset=MultiAssetMFTDataset(val_slices),
        test_dataset=MultiAssetMFTDataset(test_slices),
        test_by_symbol=test_by_symbol,
        feature_cols=feature_cols or [],
        val_by_symbol=val_by_symbol,
    )
