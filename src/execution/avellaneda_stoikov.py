"""Avellaneda-Stoikov Stochastic Control Quoting Engine with Asymmetric Quote-Pull."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class QuoteDecision:
    """Output quotes and intermediate control state for a single bar."""

    bid_quote: float | None
    ask_quote: float | None
    reservation_price: float
    half_spread_bps: float
    alpha_hat_usd: float
    snr: float


class AvellanedaStoikovController:
    """Stochastic optimal market-making controller with alpha drift and toxicity guard."""

    def __init__(
        self,
        gamma: float = 0.15,
        kappa: float = 1.5,
        horizon_sec: float = 120.0,
        min_half_spread_bps: float = 0.5,
        max_inventory_usd: float = 10000.0,
        clip_usd: float = 1000.0,
        snr_gate: float = 0.20,
        pull_snr_threshold: float = 0.35,
        vol_spread_mult: float = 0.50,
    ) -> None:
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if max_inventory_usd <= 0.0:
            raise ValueError(f"max_inventory_usd must be positive, got {max_inventory_usd}")
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.horizon_sec = float(horizon_sec)
        self.min_half_spread_bps = float(min_half_spread_bps)
        self.max_inventory_usd = float(max_inventory_usd)
        self.clip_usd = float(clip_usd)
        self.snr_gate = float(snr_gate)
        self.pull_snr_threshold = float(pull_snr_threshold)
        self.vol_spread_mult = float(vol_spread_mult)

    def configure_for_account_size(self, account_size_usd: float) -> None:
        """Scale clip size (10%) and max inventory cap (100%) to account equity."""
        acct = float(account_size_usd)
        if acct < 100.0:
            raise ValueError(f"account_size_usd must be >= 100.0, got {account_size_usd}")
        self.max_inventory_usd = acct
        self.clip_usd = 0.10 * acct

    def compute_order_qty(self, quote_price: float) -> float:
        """Compute rounded order quantity from dynamic clip_usd."""
        if quote_price <= 0.0:
            raise ValueError(f"quote_price must be positive, got {quote_price}")
        return round(self.clip_usd / float(quote_price), 4)

    def normalize_inventory(self, inventory_usd: float) -> float:
        """Normalize USD inventory into [-1, 1] relative to max_inventory_usd."""
        return max(-1.0, min(1.0, float(inventory_usd) / max(self.max_inventory_usd, 1e-8)))

    def quote(
        self,
        mid_price: float,
        mu_bps: float,
        sigma_bps: float,
        norm_inventory: float,
        sigma_30s_bps: float | None = None,
        max_half_spread_bps: float | None = None,
    ) -> QuoteDecision:
        """Compute optimal bid/ask quotes given mid-price, alpha, uncertainty, and inventory.

        - Zeroes out directional drift ``alpha_hat`` when ``|mu / sigma| < snr_gate``.
        - Applies Asymmetric Quote-Pull: suppresses ``ask_quote`` when ``mu / sigma > pull_snr_threshold``
          and suppresses ``bid_quote`` when ``mu / sigma < -pull_snr_threshold``.
        - Widens the minimum half-spread dynamically via ``max(base_min, vol_spread_mult * sigma_30s)``.
        """
        s_t = float(mid_price)
        sigma = max(float(sigma_bps), 1e-8)
        sig_30 = max(float(sigma_30s_bps) if sigma_30s_bps is not None else sigma, 1e-8)
        q_t = max(-1.0, min(1.0, float(norm_inventory)))

        signed_snr = float(mu_bps) / sigma
        snr = abs(signed_snr)
        if snr < self.snr_gate:
            alpha_hat = 0.0
        else:
            alpha_hat = s_t * (float(mu_bps) * 1e-4)

        sigma_usd = sigma * 1e-4 * s_t
        inventory_skew = (
            q_t
            * self.gamma
            * (sigma_usd ** 2)
            * (self.horizon_sec / 120.0)
        )
        reservation_price = s_t + alpha_hat - inventory_skew

        dynamic_min_half_spread = max(
            self.min_half_spread_bps,
            self.vol_spread_mult * sig_30,
        )
        half_spread_bps = max(
            dynamic_min_half_spread,
            0.5 * self.gamma * (sigma ** 2)
            + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa),
        )
        if max_half_spread_bps is not None:
            half_spread_bps = min(half_spread_bps, float(max_half_spread_bps))
        half_spread_usd = s_t * (half_spread_bps * 1e-4)

        eps_price = max(1e-8, s_t * 1e-8)
        raw_bid = max(eps_price, reservation_price - half_spread_usd)
        raw_ask = max(raw_bid + eps_price, reservation_price + half_spread_usd)

        bid_quote: float | None = float(raw_bid)
        ask_quote: float | None = float(raw_ask)

        if signed_snr > self.pull_snr_threshold:
            ask_quote = None
        elif signed_snr < -self.pull_snr_threshold:
            bid_quote = None

        return QuoteDecision(
            bid_quote=bid_quote,
            ask_quote=ask_quote,
            reservation_price=float(reservation_price),
            half_spread_bps=float(half_spread_bps),
            alpha_hat_usd=float(alpha_hat),
            snr=float(snr),
        )
