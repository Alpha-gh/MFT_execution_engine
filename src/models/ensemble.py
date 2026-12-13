"""Out-of-sample Meta-Alpha Ensemble combining Ridge, LightGBM, and PatchTransformer."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.optimize import minimize

from src.models.baselines import HORIZON_NAMES, evaluate_multi_horizon, fit_predict_baselines
from src.models.dataset import DEFAULT_SYMBOLS, build_purged_splits
from src.models.train import (
    load_transformer_from_checkpoint,
    plot_calibration_and_snr,
    predict_dataset,
    print_comparison_table,
)

logger = logging.getLogger(__name__)

ENSEMBLE_COMPONENTS: tuple[str, str, str] = ("ridge", "lightgbm", "patch_transformer")


def fit_stacking_weights(
    pred_matrix: np.ndarray,
    y_true: np.ndarray,
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """Fit non-negative convex stacking weights on Validation predictions via SLSQP.

    Solves ``min_{w >= 0, sum(w) == 1} mean((P @ w - y)^2) + l2_reg * sum(w^2)``.
    """
    p = np.asarray(pred_matrix, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n_models = p.shape[1]
    w0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        resid = p @ w - y
        return float(np.mean(resid ** 2) + l2_reg * np.sum(w ** 2))

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not res.success:
        logger.warning("SLSQP stacking did not converge cleanly (%s); normalizing weights.", res.message)
    weights = np.clip(res.x, 0.0, None)
    total = float(np.sum(weights))
    return weights / total if total > 0.0 else w0


def run_ensemble(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    features_dir: Path = Path("data/features"),
    checkpoint_path: Path = Path("checkpoints/mft_distributional_best.pt"),
    baseline_metrics_path: Path = Path("results/baseline_alpha_metrics.json"),
    transformer_metrics_path: Path = Path("results/transformer_alpha_metrics.json"),
    output_path: Path = Path("results/ensemble_alpha_metrics.json"),
    plot_path: Path = Path("results/alpha_ic_calibration.png"),
) -> dict:
    """Calibrate Meta-Alpha Ensemble weights on Val and evaluate on held-out Test."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Transformer checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)

    splits = build_purged_splits(symbols=symbols, features_dir=features_dir)
    baseline_preds = fit_predict_baselines(splits)

    model, _ = load_transformer_from_checkpoint(checkpoint_path, device=device)
    val_y, tf_val_mu, _ = predict_dataset(model, splits.val_dataset, device=device)

    # Fit Validation-calibrated weights per horizon
    weights_by_horizon: dict[str, dict[str, float]] = {}
    weight_vectors: list[np.ndarray] = []

    for h_idx, h_name in enumerate(HORIZON_NAMES):
        val_matrix = np.column_stack(
            [
                baseline_preds["ridge"]["val"][:, h_idx],
                baseline_preds["lightgbm"]["val"][:, h_idx],
                tf_val_mu[:, h_idx],
            ]
        )
        w = fit_stacking_weights(val_matrix, val_y[:, h_idx])
        weight_vectors.append(w)
        weights_by_horizon[h_name] = {
            name: float(w[i]) for i, name in enumerate(ENSEMBLE_COMPONENTS)
        }
        logger.info(
            "Horizon %-4s stacking weights | Ridge=%.4f | LightGBM=%.4f | PatchTransformer=%.4f",
            h_name,
            w[0],
            w[1],
            w[2],
        )

    # Evaluate on held-out Test split per symbol
    y_true_by_sym: dict[str, np.ndarray] = {}
    ens_pred_by_sym: dict[str, np.ndarray] = {}
    tf_sigma_by_sym: dict[str, np.ndarray] = {}
    tf_mu_by_sym: dict[str, np.ndarray] = {}

    for sym, te_ds in splits.test_by_symbol.items():
        y_t, tf_mu_t, tf_sig_t = predict_dataset(model, te_ds, device=device)
        y_true_by_sym[sym] = y_t
        tf_mu_by_sym[sym] = tf_mu_t
        tf_sigma_by_sym[sym] = tf_sig_t

        ridge_te = baseline_preds["ridge"]["test_by_symbol"][sym]
        lgbm_te = baseline_preds["lightgbm"]["test_by_symbol"][sym]

        ens_cols = []
        for h_idx in range(len(HORIZON_NAMES)):
            w = weight_vectors[h_idx]
            ens_cols.append(
                w[0] * ridge_te[:, h_idx]
                + w[1] * lgbm_te[:, h_idx]
                + w[2] * tf_mu_t[:, h_idx]
            )
        ens_pred_by_sym[sym] = np.column_stack(ens_cols)

    ens_metrics = evaluate_multi_horizon(y_true_by_sym, ens_pred_by_sym)

    # Compute SNR-filtered summary for the Meta-Ensemble using Transformer's calibrated sigma
    all_y = np.vstack(list(y_true_by_sym.values()))
    all_ens_mu = np.vstack(list(ens_pred_by_sym.values()))
    all_tf_sig = np.vstack(list(tf_sigma_by_sym.values()))

    snr_30 = np.abs(all_ens_mu[:, 0]) / (all_tf_sig[:, 0] + 1e-8)
    snr_summary = {}
    for tau in (0.0, 0.25, 0.5, 0.75, 1.0):
        mask = snr_30 > tau
        n_trades = int(np.sum(mask))
        mean_bps = float(np.mean(np.sign(all_ens_mu[mask, 0]) * all_y[mask, 0])) if n_trades > 0 else 0.0
        snr_summary[f"snr_gt_{tau:.2f}"] = {
            "n_trades": n_trades,
            "mean_signed_return_bps": mean_bps,
        }

    payload = {
        "weights": weights_by_horizon,
        "metrics": ens_metrics,
        "snr_30s_summary": snr_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved Meta-Alpha Ensemble metrics to %s", output_path)

    # Regenerate calibration & SNR plot with Meta-Ensemble mu paired with Transformer sigma
    plot_calibration_and_snr(all_y, all_ens_mu, all_tf_sig, output_path=plot_path)

    # Load Transformer metrics if present so we can display all 4 models side-by-side
    if transformer_metrics_path.exists():
        with open(transformer_metrics_path, "r", encoding="utf-8") as f:
            tf_metrics = json.load(f)
    else:
        tf_metrics = evaluate_multi_horizon(y_true_by_sym, tf_mu_by_sym)

    print_comparison_table(
        transformer_metrics=tf_metrics,
        baseline_path=baseline_metrics_path,
        ensemble_metrics=ens_metrics,
    )
    return payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_ensemble()


if __name__ == "__main__":
    main()
