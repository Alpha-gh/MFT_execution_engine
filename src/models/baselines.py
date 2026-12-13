"""Quantitative tabular baselines (Ridge & LightGBM) for multi-asset MFT alpha."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from src.models.dataset import DEFAULT_SYMBOLS, PurgedSplits, build_purged_splits

logger = logging.getLogger(__name__)

HORIZON_NAMES: tuple[str, str] = ("30s", "120s")


def compute_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tail_threshold_bps: float = 5.0,
) -> dict[str, float]:
    """Compute Pearson IC, Spearman Rank IC, Tail Directional Accuracy, and RMSE."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    if np.std(y_p) < 1e-12 or np.std(y_t) < 1e-12:
        pearson_ic = 0.0
        spearman_ic = 0.0
    else:
        pearson_ic = float(pearsonr(y_t, y_p).statistic)
        spearman_ic = float(spearmanr(y_t, y_p).statistic)
        if np.isnan(pearson_ic):
            pearson_ic = 0.0
        if np.isnan(spearman_ic):
            spearman_ic = 0.0

    tail_mask = np.abs(y_t) > tail_threshold_bps
    if np.any(tail_mask):
        tail_dir_acc = float(np.mean(np.sign(y_p[tail_mask]) == np.sign(y_t[tail_mask])))
    else:
        tail_dir_acc = 0.0

    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    return {
        "pearson_ic": pearson_ic,
        "spearman_ic": spearman_ic,
        "tail_dir_acc": tail_dir_acc,
        "rmse_bps": rmse,
        "n_samples": int(len(y_t)),
        "n_tail": int(np.sum(tail_mask)),
    }


def evaluate_multi_horizon(
    y_true_by_symbol: dict[str, np.ndarray],
    y_pred_by_symbol: dict[str, np.ndarray],
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate 30s and 120s predictions per symbol and overall."""
    results: dict[str, dict[str, dict[str, float]]] = {}

    for sym, y_t in y_true_by_symbol.items():
        y_p = y_pred_by_symbol[sym]
        results[sym] = {
            h_name: compute_horizon_metrics(y_t[:, h_idx], y_p[:, h_idx])
            for h_idx, h_name in enumerate(HORIZON_NAMES)
        }

    all_true = np.vstack(list(y_true_by_symbol.values()))
    all_pred = np.vstack(list(y_pred_by_symbol.values()))
    results["OVERALL"] = {
        h_name: compute_horizon_metrics(all_true[:, h_idx], all_pred[:, h_idx])
        for h_idx, h_name in enumerate(HORIZON_NAMES)
    }
    return results


def fit_predict_baselines(
    splits: PurgedSplits,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Fit Ridge and LightGBM on Train split and predict on Val and Test splits.

    Returns ``{model_key: {"val": (N_val, 2), "test_by_symbol": {sym: (N_sym, 2)}}}``.
    """
    x_train, y_train = splits.train_dataset.get_tabular_xy()
    x_val, _ = splits.val_dataset.get_tabular_xy()
    val_xy = {
        sym: ds.get_tabular_xy()
        for sym, ds in (splits.val_by_symbol or {}).items()
    }
    test_xy = {
        sym: ds.get_tabular_xy() for sym, ds in splits.test_by_symbol.items()
    }

    logger.info(
        "Loaded tabular train set: X=%s, y=%s, features=%d",
        x_train.shape,
        y_train.shape,
        len(splits.feature_cols),
    )

    out: dict[str, dict] = {
        "ridge": {
            "val": [],
            "val_by_symbol": {sym: [] for sym in val_xy},
            "test_by_symbol": {sym: [] for sym in test_xy},
        },
        "lightgbm": {
            "val": [],
            "val_by_symbol": {sym: [] for sym in val_xy},
            "test_by_symbol": {sym: [] for sym in test_xy},
        },
    }

    for h_idx, h_name in enumerate(HORIZON_NAMES):
        logger.info("Fitting Ridge(alpha=10.0) for horizon %s...", h_name)
        ridge = Ridge(alpha=10.0)
        ridge.fit(x_train, y_train[:, h_idx])
        out["ridge"]["val"].append(ridge.predict(x_val))
        for sym, (x_va, _) in val_xy.items():
            out["ridge"]["val_by_symbol"][sym].append(ridge.predict(x_va))
        for sym, (x_te, _) in test_xy.items():
            out["ridge"]["test_by_symbol"][sym].append(ridge.predict(x_te))

    for h_idx, h_name in enumerate(HORIZON_NAMES):
        logger.info("Fitting LightGBM for horizon %s...", h_name)
        lgbm = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(x_train, y_train[:, h_idx])
        out["lightgbm"]["val"].append(lgbm.predict(x_val))
        for sym, (x_va, _) in val_xy.items():
            out["lightgbm"]["val_by_symbol"][sym].append(lgbm.predict(x_va))
        for sym, (x_te, _) in test_xy.items():
            out["lightgbm"]["test_by_symbol"][sym].append(lgbm.predict(x_te))

    for model_key in ("ridge", "lightgbm"):
        out[model_key]["val"] = np.column_stack(out[model_key]["val"])
        out[model_key]["val_by_symbol"] = {
            sym: np.column_stack(cols)
            for sym, cols in out[model_key]["val_by_symbol"].items()
        }
        out[model_key]["test_by_symbol"] = {
            sym: np.column_stack(cols)
            for sym, cols in out[model_key]["test_by_symbol"].items()
        }

    return out


def run_baselines(
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    features_dir: Path = Path("data/features"),
    output_path: Path = Path("results/baseline_alpha_metrics.json"),
) -> dict[str, dict]:
    """Train Ridge and LightGBM baselines on unified Train split and evaluate on Test."""
    splits: PurgedSplits = build_purged_splits(symbols=symbols, features_dir=features_dir)
    preds = fit_predict_baselines(splits)

    y_true_by_sym = {
        sym: ds.get_tabular_xy()[1] for sym, ds in splits.test_by_symbol.items()
    }
    ridge_metrics = evaluate_multi_horizon(y_true_by_sym, preds["ridge"]["test_by_symbol"])
    lgb_metrics = evaluate_multi_horizon(y_true_by_sym, preds["lightgbm"]["test_by_symbol"])

    all_metrics = {
        "ridge": ridge_metrics,
        "lightgbm": lgb_metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("Saved baseline metrics to %s", output_path)

    for model_name, res in all_metrics.items():
        for h_name in HORIZON_NAMES:
            ov = res["OVERALL"][h_name]
            logger.info(
                "%-8s | %-4s | Pearson IC=%.4f | Spearman IC=%.4f | Tail Acc=%.4f | RMSE=%.4f",
                model_name.upper(),
                h_name,
                ov["pearson_ic"],
                ov["spearman_ic"],
                ov["tail_dir_acc"],
                ov["rmse_bps"],
            )

    return all_metrics


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_baselines()


if __name__ == "__main__":
    main()
