"""Pre-Trade Risk Guard, Hard KillSwitch, and Rolling PSI Concept-Drift Monitor."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from src.models.dataset import detect_feature_columns

logger = logging.getLogger(__name__)


class DriftStatus(str, Enum):
    OK = "OK"
    DRIFT_WARNING = "DRIFT_WARNING"
    DRIFT_HALT = "DRIFT_HALT"


@dataclass(frozen=True)
class DriftReport:
    status: DriftStatus
    mean_psi: float
    max_psi: float
    spread_multiplier: float
    per_feature_psi: np.ndarray


class FeatureDriftMonitor:
    """Rolling Population Stability Index (PSI) monitor for normalized MFT features."""

    def __init__(
        self,
        bin_edges: list[np.ndarray],
        ref_proportions: list[np.ndarray],
        warning_threshold: float = 0.25,
        halt_threshold: float = 0.40,
        eps: float = 1e-4,
    ) -> None:
        self.bin_edges = bin_edges
        self.ref_proportions = ref_proportions
        self.warning_threshold = float(warning_threshold)
        self.halt_threshold = float(halt_threshold)
        self.eps = float(eps)

    @classmethod
    def from_reference_array(
        cls,
        reference_features: np.ndarray,
        n_bins: int = 10,
        warning_threshold: float = 0.25,
        halt_threshold: float = 0.40,
        eps: float = 1e-4,
    ) -> FeatureDriftMonitor:
        """Fit quantile bin edges and proportions from reference training matrix."""
        ref = np.asarray(reference_features, dtype=np.float64)
        if ref.ndim != 2 or ref.shape[0] < n_bins:
            raise ValueError(
                f"reference_features must be 2D with at least {n_bins} rows, got {ref.shape}"
            )

        n_features = ref.shape[1]
        bin_edges: list[np.ndarray] = []
        ref_props: list[np.ndarray] = []
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)

        for j in range(n_features):
            col = ref[:, j]
            edges = np.quantile(col, quantiles)
            # Ensure strictly increasing bin edges when features have repeated values
            inner = np.unique(edges[1:-1])
            full_edges = np.concatenate(([-np.inf], inner, [np.inf]))
            counts, _ = np.histogram(col, bins=full_edges)
            props = np.clip(counts / max(len(col), 1), eps, None)
            props = props / np.sum(props)
            bin_edges.append(full_edges)
            ref_props.append(props)

        return cls(
            bin_edges=bin_edges,
            ref_proportions=ref_props,
            warning_threshold=warning_threshold,
            halt_threshold=halt_threshold,
            eps=eps,
        )

    @classmethod
    def from_parquet(
        cls,
        parquet_path: Path,
        feature_cols: Sequence[str] | None = None,
        train_fraction: float = 0.70,
        warmup: int = 720,
        n_bins: int = 10,
        warning_threshold: float = 0.25,
        halt_threshold: float = 0.40,
    ) -> FeatureDriftMonitor:
        """Build PSI monitor directly from the training slice of ``{SYMBOL}_mft.parquet``."""
        df = pl.read_parquet(parquet_path).sort("timestamp")
        if warmup > 0 and len(df) > warmup + 100:
            df = df.slice(warmup)
        cols = list(feature_cols) if feature_cols is not None else detect_feature_columns(df)
        train_end = int(train_fraction * len(df))
        ref_arr = np.nan_to_num(
            df.slice(0, train_end).select(cols).to_numpy().astype(np.float64),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        return cls.from_reference_array(
            ref_arr,
            n_bins=n_bins,
            warning_threshold=warning_threshold,
            halt_threshold=halt_threshold,
        )

    def save(self, path: Path) -> None:
        """Persist reference quantile bin edges and proportions to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "warning_threshold": self.warning_threshold,
            "halt_threshold": self.halt_threshold,
            "eps": self.eps,
            "bin_edges": [
                [None if np.isneginf(x) else ("inf" if np.isposinf(x) else float(x)) for x in edges]
                for edges in self.bin_edges
            ],
            "ref_proportions": [props.tolist() for props in self.ref_proportions],
        }
        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> FeatureDriftMonitor:
        """Load persisted reference quantile bin edges and proportions from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        bin_edges = [
            np.array(
                [-np.inf if x is None else (np.inf if x == "inf" else float(x)) for x in edges],
                dtype=np.float64,
            )
            for edges in payload["bin_edges"]
        ]
        ref_props = [np.array(p, dtype=np.float64) for p in payload["ref_proportions"]]
        return cls(
            bin_edges=bin_edges,
            ref_proportions=ref_props,
            warning_threshold=float(payload.get("warning_threshold", 0.25)),
            halt_threshold=float(payload.get("halt_threshold", 0.40)),
            eps=float(payload.get("eps", 1e-4)),
        )

    def evaluate(self, live_window: np.ndarray) -> DriftReport:
        """Compute rolling PSI over ``live_window`` (shape ``(W, F)``)."""
        live = np.asarray(live_window, dtype=np.float64)
        if live.ndim != 2 or live.shape[1] != len(self.bin_edges):
            raise ValueError(
                f"Expected live_window shape (W, {len(self.bin_edges)}), got {live.shape}"
            )
        if live.shape[0] == 0:
            zeros = np.zeros(len(self.bin_edges), dtype=np.float64)
            return DriftReport(DriftStatus.OK, 0.0, 0.0, 1.0, zeros)

        psis = np.zeros(len(self.bin_edges), dtype=np.float64)
        for j, (edges, ref_p) in enumerate(zip(self.bin_edges, self.ref_proportions)):
            counts, _ = np.histogram(live[:, j], bins=edges)
            live_p = np.clip(counts / live.shape[0], self.eps, None)
            live_p = live_p / np.sum(live_p)
            psis[j] = float(np.sum((live_p - ref_p) * np.log(live_p / ref_p)))

        mean_psi = float(np.mean(psis))
        max_psi = float(np.max(psis))

        if mean_psi > self.halt_threshold:
            status = DriftStatus.DRIFT_HALT
            spread_mult = 1.5
        elif mean_psi > self.warning_threshold:
            status = DriftStatus.DRIFT_WARNING
            spread_mult = 1.5
        else:
            status = DriftStatus.OK
            spread_mult = 1.0

        return DriftReport(
            status=status,
            mean_psi=mean_psi,
            max_psi=max_psi,
            spread_multiplier=spread_mult,
            per_feature_psi=psis,
        )


@dataclass
class KillSwitch:
    """Hard circuit breaker blocking quotes and forcing order cancellation."""

    tripped: bool = False
    reason: str | None = None
    tripped_at: float | None = None

    def trip(self, reason: str) -> None:
        if not self.tripped:
            self.tripped = True
            self.reason = reason
            self.tripped_at = time.monotonic()
            logger.critical("KILL SWITCH TRIPPED: %s", reason)

    def reset(self) -> None:
        self.tripped = False
        self.reason = None
        self.tripped_at = None


class RiskGuard:
    """Pre-trade risk checks, drawdown/heartbeat KillSwitch, and drift integration."""

    def __init__(
        self,
        max_notional_usd: float = 10000.0,
        max_order_notional_usd: float = 2000.0,
        max_drawdown_pct: float = 2.0,
        price_collar_bps: float = 200.0,
        heartbeat_timeout_sec: float = 15.0,
        initial_capital_usd: float = 10000.0,
    ) -> None:
        self.max_notional_usd = float(max_notional_usd)
        self.max_order_notional_usd = float(max_order_notional_usd)
        self.max_drawdown_pct = float(max_drawdown_pct)
        self.price_collar_bps = float(price_collar_bps)
        self.heartbeat_timeout_sec = float(heartbeat_timeout_sec)
        self.initial_capital_usd = float(initial_capital_usd)

        self.peak_equity_usd = float(initial_capital_usd)
        self.current_drawdown_pct = 0.0
        self._last_pnl_usd = 0.0
        self.last_heartbeat_ts = time.monotonic()
        self.kill_switch = KillSwitch()

    @property
    def max_drawdown_usd(self) -> float:
        """Dollar drawdown threshold that triggers the KillSwitch."""
        return self.initial_capital_usd * (self.max_drawdown_pct / 100.0)

    def configure_for_account_size(self, account_size_usd: float) -> None:
        """Scale notional caps and 2% drawdown baseline proportionally to account size."""
        acct = float(account_size_usd)
        if acct < 100.0:
            raise ValueError(f"account_size_usd must be >= 100.0, got {account_size_usd}")
        self.initial_capital_usd = acct
        self.max_notional_usd = 1.00 * acct
        self.max_order_notional_usd = 0.20 * acct
        self.max_drawdown_pct = 2.0
        self.peak_equity_usd = max(acct, acct + self._last_pnl_usd)
        self.update_equity(self._last_pnl_usd)

    def record_heartbeat(self, ts: float | None = None) -> None:
        self.last_heartbeat_ts = time.monotonic() if ts is None else float(ts)

    def check_heartbeat(self, now: float | None = None) -> bool:
        """Return True if heartbeat is fresh; trip KillSwitch if stale."""
        current = time.monotonic() if now is None else float(now)
        age = current - self.last_heartbeat_ts
        if age > self.heartbeat_timeout_sec:
            self.kill_switch.trip(
                f"stale_heartbeat (age={age:.2f}s > {self.heartbeat_timeout_sec:.2f}s)"
            )
            return False
        return True

    def update_equity(self, total_pnl_usd: float) -> float:
        """Update equity high-water mark and trip KillSwitch on drawdown breach."""
        self._last_pnl_usd = float(total_pnl_usd)
        equity = self.initial_capital_usd + self._last_pnl_usd
        if equity > self.peak_equity_usd:
            self.peak_equity_usd = equity
        dd_pct = (
            (self.peak_equity_usd - equity) / max(self.peak_equity_usd, 1e-8) * 100.0
        )
        self.current_drawdown_pct = float(dd_pct)
        if dd_pct >= self.max_drawdown_pct:
            self.kill_switch.trip(
                f"max_drawdown_breached (dd={dd_pct:.2f}% >= {self.max_drawdown_pct:.2f}%)"
            )
        return self.current_drawdown_pct

    def validate_order(
        self,
        symbol: str,
        side: str,
        price: float,
        qty: float,
        mid_price: float,
        current_pos_qty: float,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Validate a prospective order against all pre-trade risk limits."""
        if self.kill_switch.tripped:
            return False, f"kill_switch_active:{self.kill_switch.reason}"

        if not self.check_heartbeat(now=now):
            return False, f"kill_switch_active:{self.kill_switch.reason}"

        if price <= 0.0 or qty <= 0.0 or mid_price <= 0.0:
            return False, "invalid_non_positive_price_or_qty"

        order_notional = price * qty
        if order_notional > self.max_order_notional_usd:
            return False, (
                f"max_order_notional_exceeded ({order_notional:.2f} > {self.max_order_notional_usd:.2f})"
            )

        signed_qty = qty if side.upper() == "BUY" else -qty
        curr_notional = abs(current_pos_qty) * mid_price
        projected_notional = abs(current_pos_qty + signed_qty) * mid_price
        # Block orders that increase exposure above max_notional_usd
        if projected_notional > self.max_notional_usd and projected_notional > curr_notional:
            return False, (
                f"max_notional_exceeded ({projected_notional:.2f} > {self.max_notional_usd:.2f})"
            )

        collar_bps = abs(price - mid_price) / mid_price * 1e4
        if collar_bps > self.price_collar_bps:
            return False, (
                f"price_collar_breached ({collar_bps:.2f} bps > {self.price_collar_bps:.2f} bps)"
            )

        return True, "ok"
