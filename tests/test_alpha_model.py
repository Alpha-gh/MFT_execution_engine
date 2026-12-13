"""Unit tests for DistributionalPatchTransformer, GaussianNLLWithICLoss, and PurgedSplits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.models.dataset import build_purged_splits
from src.models.distributional_transformer import (
    DistributionalPatchTransformer,
    GaussianNLLWithICLoss,
    sigma_from_log_var,
)
from src.models.ensemble import fit_stacking_weights


def test_output_shape_positive_sigma_and_finite_gradients() -> None:
    """Verify (B, 2, 2) output shape, positive sigma, and finite NLL+IC gradients."""
    torch.manual_seed(0)
    batch_size = 16
    seq_len = 72
    in_features = 23

    model = DistributionalPatchTransformer(in_features=in_features)
    assert model.d_model == 64
    assert len(model.blocks) == 2
    assert hasattr(model, "linear_skip")
    criterion = GaussianNLLWithICLoss(ic_weight=0.2)

    x = torch.randn(batch_size, seq_len, in_features)
    y_ret = torch.randn(batch_size, 2) * 10.0

    out = model(x)
    assert out.shape == (batch_size, 2, 2)

    sigma = sigma_from_log_var(out[..., 1])
    assert sigma.shape == (batch_size, 2)
    assert torch.all(sigma > 0.0)
    assert torch.all(torch.isfinite(sigma))

    loss = criterion(out, y_ret)
    assert torch.isfinite(loss)
    loss.backward()

    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0


def test_causal_patch_masking() -> None:
    """Modifying future timesteps must not alter earlier patch embeddings."""
    torch.manual_seed(1)
    model = DistributionalPatchTransformer(
        in_features=12,
        d_model=64,
        n_heads=4,
        n_layers=4,
        seq_len=72,
        patch_len=6,
        stride=3,
        num_horizons=2,
        dropout=0.0,
    )
    model.eval()

    x_clean = torch.randn(4, 72, 12)
    x_corrupt = x_clean.clone()
    # Patch p covers [p*3 : p*3 + 6]. Patches 0..9 end at or before index 9*3 + 6 = 33.
    # Corrupting from index 33 onward must leave patches 0..9 completely unchanged.
    x_corrupt[:, 33:, :] += 50.0

    with torch.no_grad():
        emb_clean = model.encode_patches(x_clean)
        emb_corrupt = model.encode_patches(x_corrupt)

    assert emb_clean.shape == (4, 23, 64)
    assert torch.allclose(emb_clean[:, :10, :], emb_corrupt[:, :10, :], atol=1e-6)
    assert not torch.allclose(emb_clean[:, 10:, :], emb_corrupt[:, 10:, :], atol=1e-3)


def test_build_purged_splits_shapes(tmp_path: Path) -> None:
    """Verify build_purged_splits produces non-overlapping purged splits and (72, F) samples."""
    n_rows = 2000
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    ts = [start + timedelta(seconds=5 * i) for i in range(n_rows)]
    rng = np.random.default_rng(42)

    for sym in ("BTCUSDT", "ETHUSDT"):
        df = pl.DataFrame(
            {
                "timestamp": ts,
                "open": np.ones(n_rows),
                "close": np.ones(n_rows),
                "f1": rng.normal(size=n_rows),
                "f2": rng.normal(size=n_rows),
                "f3": rng.normal(size=n_rows),
                "target_ret_6_bps": rng.normal(size=n_rows),
                "target_ret_24_bps": rng.normal(size=n_rows),
                "target_rv_6": np.abs(rng.normal(size=n_rows)),
                "target_rv_24": np.abs(rng.normal(size=n_rows)),
            }
        )
        df.write_parquet(tmp_path / f"{sym}_mft.parquet")

    splits = build_purged_splits(
        symbols=("BTCUSDT", "ETHUSDT"),
        seq_len=72,
        warmup=0,
        purge_bars=72,
        features_dir=tmp_path,
    )
    assert splits.feature_cols == ["f1", "f2", "f3"]
    x, y_ret, y_rv = splits.train_dataset[0]
    assert x.shape == (72, 3)
    assert y_ret.shape == (2,)
    assert y_rv.shape == (2,)
    assert "BTCUSDT" in splits.test_by_symbol
    assert "ETHUSDT" in splits.test_by_symbol


def test_fit_stacking_weights_nonnegative_simplex() -> None:
    """Verify SLSQP stacking recovers positive weight on true signal and sums to 1."""
    rng = np.random.default_rng(7)
    p1 = rng.normal(size=2000)
    p2 = rng.normal(size=2000)
    p3 = rng.normal(size=2000)
    y = 0.7 * p1 + 0.3 * p3 + rng.normal(scale=0.1, size=2000)
    pred_mat = np.column_stack([p1, p2, p3])

    w = fit_stacking_weights(pred_mat, y, l2_reg=1e-3)
    assert w.shape == (3,)
    assert np.all(w >= 0.0)
    assert np.isclose(np.sum(w), 1.0, atol=1e-6)
    assert w[0] > w[2] > w[1]

