"""Training, evaluation, and calibration diagnostics for DistributionalPatchTransformer."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from src.models.baselines import HORIZON_NAMES, evaluate_multi_horizon
from src.models.dataset import DEFAULT_SYMBOLS, MultiAssetMFTDataset, build_purged_splits
from src.models.distributional_transformer import (
    DistributionalPatchTransformer,
    GaussianNLLWithICLoss,
    sigma_from_log_var,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict_dataset(
    model: DistributionalPatchTransformer,
    dataset: MultiAssetMFTDataset,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on ``dataset`` and return ``(y_true, mu_pred, sigma_pred)``."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    amp_enabled = device.type == "cuda"

    ys: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []

    for x, y_ret, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(x)
            mu = out[..., 0]
            sigma = sigma_from_log_var(out[..., 1])
        ys.append(y_ret.numpy())
        mus.append(mu.float().cpu().numpy())
        sigmas.append(sigma.float().cpu().numpy())

    return np.vstack(ys), np.vstack(mus), np.vstack(sigmas)


def mean_rank_ic(y_true: np.ndarray, mu_pred: np.ndarray) -> float:
    """Compute mean Spearman Rank IC across horizons."""
    ics = []
    for h_idx in range(y_true.shape[1]):
        if np.std(mu_pred[:, h_idx]) < 1e-12:
            ics.append(0.0)
        else:
            r = float(spearmanr(y_true[:, h_idx], mu_pred[:, h_idx]).statistic)
            ics.append(0.0 if np.isnan(r) else r)
    return float(np.mean(ics))


def plot_calibration_and_snr(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Generate 2-panel diagnostic figure: Uncertainty calibration & SNR-filtered return."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Left Panel: Predicted sigma deciles vs Actual |y - mu|
    ax_left = axes[0]
    for h_idx, (h_name, color) in enumerate(zip(HORIZON_NAMES, ("#1f77b4", "#ff7f0e"))):
        sig = sigma_pred[:, h_idx]
        err = np.abs(y_true[:, h_idx] - mu_pred[:, h_idx])
        quantiles = np.quantile(sig, np.linspace(0.0, 1.0, 11))
        decile_sig = []
        decile_err = []
        for q_idx in range(10):
            lo, hi = quantiles[q_idx], quantiles[q_idx + 1]
            if q_idx == 9:
                mask = (sig >= lo) & (sig <= hi)
            else:
                mask = (sig >= lo) & (sig < hi)
            if np.any(mask):
                decile_sig.append(float(np.mean(sig[mask])))
                decile_err.append(float(np.mean(err[mask])))

        ax_left.plot(decile_sig, decile_err, marker="o", linewidth=2, color=color, label=f"{h_name} Horizon")

    lims = [
        min(ax_left.get_xlim()[0], ax_left.get_ylim()[0]),
        max(ax_left.get_xlim()[1], ax_left.get_ylim()[1]),
    ]
    ax_left.plot(lims, lims, linestyle="--", color="gray", alpha=0.7, label="Ideal y = x")
    ax_left.set_title("Uncertainty Calibration: Predicted $\\hat{\\sigma}$ Deciles vs. Realized $|y - \\hat{\\mu}|$")
    ax_left.set_xlabel("Mean Predicted $\\hat{\\sigma}$ (bps)")
    ax_left.set_ylabel("Mean Realized $|y - \\hat{\\mu}|$ (bps)")
    ax_left.grid(True, alpha=0.3)
    ax_left.legend()

    # Right Panel: Cumulative Hypothetical Signal Return by SNR threshold (30s horizon)
    ax_right = axes[1]
    mu_30 = mu_pred[:, 0]
    sig_30 = sigma_pred[:, 0]
    y_30 = y_true[:, 0]
    snr = np.abs(mu_30) / (sig_30 + 1e-8)
    thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]

    for tau in thresholds:
        active = snr > tau
        n_active = int(np.sum(active))
        if n_active == 0:
            continue
        trade_ret = np.where(active, np.sign(mu_30) * y_30, 0.0)
        cum_ret = np.cumsum(trade_ret)
        mean_bps = float(np.mean(trade_ret[active]))
        ax_right.plot(
            cum_ret,
            linewidth=1.6,
            label=f"SNR > {tau:.2f} (n={n_active:,}, avg={mean_bps:+.3f} bps)",
        )

    ax_right.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax_right.set_title("Cumulative Hypothetical Signal Return by SNR (30s Horizon)")
    ax_right.set_xlabel("Test Sample Index")
    ax_right.set_ylabel("Cumulative Signed Return (bps)")
    ax_right.grid(True, alpha=0.3)
    ax_right.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved diagnostic plot to %s", output_path)


def print_comparison_table(
    transformer_metrics: dict,
    baseline_path: Path = Path("results/baseline_alpha_metrics.json"),
    ensemble_metrics: dict | None = None,
) -> None:
    """Print side-by-side Test IC comparison table across models."""
    models: dict[str, dict] = {}
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baselines = json.load(f)
        if "ridge" in baselines:
            models["Ridge"] = baselines["ridge"]
        if "lightgbm" in baselines:
            models["LightGBM"] = baselines["lightgbm"]
    models["PatchTransformer"] = transformer_metrics
    if ensemble_metrics is not None:
        models["Meta-Ensemble"] = ensemble_metrics

    header = (
        f"{'Model':<18} | {'Scope':<8} | {'Horizon':<7} | "
        f"{'Pearson IC':>10} | {'Rank IC':>9} | {'Tail Acc':>9} | {'RMSE (bps)':>10}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for scope in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "OVERALL"):
        for h_name in HORIZON_NAMES:
            for model_name, res in models.items():
                if scope not in res or h_name not in res[scope]:
                    continue
                m = res[scope][h_name]
                print(
                    f"{model_name:<18} | {scope:<8} | {h_name:<7} | "
                    f"{m['pearson_ic']:>10.4f} | {m['spearman_ic']:>9.4f} | "
                    f"{m['tail_dir_acc']:>9.4f} | {m['rmse_bps']:>10.4f}"
                )
        print(sep)


def load_transformer_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[DistributionalPatchTransformer, dict]:
    """Reconstruct DistributionalPatchTransformer from checkpoint metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt.get(
        "model_config",
        {
            "in_features": ckpt["in_features"],
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "seq_len": 72,
            "patch_len": 6,
            "stride": 3,
            "num_horizons": 2,
            "dropout": 0.25,
        },
    )
    model = DistributionalPatchTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train_and_evaluate(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    features_dir: Path = Path("data/features"),
    checkpoint_path: Path = Path("checkpoints/mft_distributional_best.pt"),
    metrics_path: Path = Path("results/transformer_alpha_metrics.json"),
    plot_path: Path = Path("results/alpha_ic_calibration.png"),
    baseline_path: Path = Path("results/baseline_alpha_metrics.json"),
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1.5e-4,
    weight_decay: float = 5e-2,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.25,
    seed: int = 42,
) -> dict:
    """Train regularized DistributionalPatchTransformer and evaluate on Test split."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if amp_enabled:
        torch.backends.cuda.enable_flash_sdp(False)
    logger.info("Training on device=%s (bfloat16 autocast=%s)", device, amp_enabled)

    splits = build_purged_splits(symbols=symbols, features_dir=features_dir)
    in_features = len(splits.feature_cols)
    logger.info(
        "Dataset sizes | train=%d | val=%d | test=%d | features=%d",
        len(splits.train_dataset),
        len(splits.val_dataset),
        len(splits.test_dataset),
        in_features,
    )

    train_loader = DataLoader(
        splits.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=amp_enabled,
        drop_last=True,
    )

    model_config = {
        "in_features": in_features,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "seq_len": 72,
        "patch_len": 6,
        "stride": 3,
        "num_horizons": 2,
        "dropout": dropout,
    }
    model = DistributionalPatchTransformer(**model_config).to(device)

    criterion = GaussianNLLWithICLoss(ic_weight=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    warmup_steps = steps_per_epoch  # 1-epoch linear warmup
    total_steps = max(warmup_steps + 1, epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / float(total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_rank_ic = -float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for x, y_ret, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y_ret = y_ret.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred = model(x)
                loss = criterion(pred.float(), y_ret)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)

        val_y, val_mu, _ = predict_dataset(model, splits.val_dataset, device=device)
        val_ic = mean_rank_ic(val_y, val_mu)
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_mean_rank_ic=%.4f | lr=%.2e",
            epoch,
            epochs,
            avg_loss,
            val_ic,
            scheduler.get_last_lr()[0],
        )

        if val_ic > best_val_rank_ic:
            best_val_rank_ic = val_ic
            torch.save(
                {
                    "epoch": epoch,
                    "val_mean_rank_ic": val_ic,
                    "in_features": in_features,
                    "feature_cols": splits.feature_cols,
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )

    logger.info("Loaded best checkpoint (val_mean_rank_ic=%.4f) from %s", best_val_rank_ic, checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    y_true_by_sym: dict[str, np.ndarray] = {}
    mu_pred_by_sym: dict[str, np.ndarray] = {}
    sigma_pred_by_sym: dict[str, np.ndarray] = {}

    for sym, te_ds in splits.test_by_symbol.items():
        y_t, mu_p, sig_p = predict_dataset(model, te_ds, device=device)
        y_true_by_sym[sym] = y_t
        mu_pred_by_sym[sym] = mu_p
        sigma_pred_by_sym[sym] = sig_p

    test_metrics = evaluate_multi_horizon(y_true_by_sym, mu_pred_by_sym)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    logger.info("Saved Transformer test metrics to %s", metrics_path)

    all_y = np.vstack(list(y_true_by_sym.values()))
    all_mu = np.vstack(list(mu_pred_by_sym.values()))
    all_sig = np.vstack(list(sigma_pred_by_sym.values()))
    plot_calibration_and_snr(all_y, all_mu, all_sig, output_path=plot_path)

    print_comparison_table(test_metrics, baseline_path=baseline_path)
    return test_metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DistributionalPatchTransformer.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
