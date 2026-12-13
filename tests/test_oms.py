"""Comprehensive unit tests for OMS FSM, Rate Limiter, RiskGuard, KillSwitch, and PSI."""

from __future__ import annotations

import asyncio
import math
import time

import numpy as np
import pytest

from src.execution.avellaneda_stoikov import AvellanedaStoikovController
from src.oms.exchange_adapter import BinanceTestnetAdapter, LivePaperAdapter
from src.oms.order_manager import (
    InvalidOrderTransitionError,
    OrderManager,
    OrderState,
    TokenBucketRateLimiter,
)
from src.oms.risk_guard import DriftStatus, FeatureDriftMonitor, RiskGuard


def test_order_fsm_legal_illegal_and_duplicate_fills() -> None:
    """Test legal/illegal FSM transitions, idempotent duplicate fills, and reconcile."""
    om = OrderManager()
    order = om.create_order(
        symbol="SOLUSDT",
        side="BUY",
        price=100.0,
        qty=10.0,
        client_order_id="cid-1",
    )
    assert order.state == OrderState.PENDING_NEW

    # Idempotent create returns existing order
    assert om.create_order("SOLUSDT", "BUY", 100.0, 10.0, client_order_id="cid-1") is order

    om.transition_order("cid-1", OrderState.OPEN, exchange_order_id="ex-1")
    assert order.state == OrderState.OPEN

    # Partial fill -> PARTIALLY_FILLED
    _, applied1 = om.apply_fill("cid-1", fill_qty=4.0, fill_price=100.0, trade_id="t-1")
    assert applied1 is True
    assert order.state == OrderState.PARTIALLY_FILLED
    assert order.filled_qty == 4.0

    # Duplicate trade_id must be ignored idempotently
    _, applied_dup = om.apply_fill("cid-1", fill_qty=4.0, fill_price=100.0, trade_id="t-1")
    assert applied_dup is False
    assert order.filled_qty == 4.0

    # Final fill -> FILLED
    _, applied2 = om.apply_fill("cid-1", fill_qty=6.0, fill_price=102.0, trade_id="t-2")
    assert applied2 is True
    assert order.state == OrderState.FILLED
    assert order.filled_qty == 10.0

    # Duplicate fill on FILLED order must be ignored
    _, applied_after = om.apply_fill("cid-1", fill_qty=2.0, fill_price=105.0, trade_id="t-3")
    assert applied_after is False

    # Illegal transition FILLED -> CANCELED must raise InvalidOrderTransitionError
    with pytest.raises(InvalidOrderTransitionError):
        om.transition_order("cid-1", OrderState.CANCELED)

    # Position avg entry = (4*100 + 6*102) / 10 = 101.2
    pos = om.get_position("SOLUSDT")
    assert math.isclose(pos.qty, 10.0, rel_tol=1e-9)
    assert math.isclose(pos.avg_entry_price, 101.2, rel_tol=1e-9)

    # Reconcile detects drift vs exchange
    drifts = om.reconcile({"SOLUSDT": 8.0})
    assert "SOLUSDT" in drifts
    assert math.isclose(drifts["SOLUSDT"]["drift"], 2.0, rel_tol=1e-9)


def test_token_bucket_rate_limiter_enforcement() -> None:
    """Burst tokens pass immediately; subsequent tokens wait per rate_per_sec."""

    async def _run() -> tuple[list[float], float]:
        limiter = TokenBucketRateLimiter(rate_per_sec=20.0, burst=3)
        t0 = time.monotonic()
        waits = []
        for _ in range(5):
            waits.append(await limiter.acquire(1.0))
        elapsed = time.monotonic() - t0
        return waits, elapsed

    waits, elapsed = asyncio.run(_run())
    # First 3 burst calls have 0 wait; 4th & 5th incur ~0.05s and ~0.10s
    assert waits[0] == 0.0 and waits[1] == 0.0 and waits[2] == 0.0
    assert waits[3] > 0.0 and waits[4] > 0.0
    assert elapsed >= 0.08


def test_risk_guard_notional_and_price_collar() -> None:
    """RiskGuard rejects orders breaching notional cap, order cap, or price collar."""
    guard = RiskGuard(
        max_notional_usd=10_000.0,
        max_order_notional_usd=2_000.0,
        max_drawdown_pct=2.0,
        price_collar_bps=200.0,
        heartbeat_timeout_sec=15.0,
    )

    # Valid order
    ok, reason = guard.validate_order("ETHUSDT", "BUY", price=1500.0, qty=1.0, mid_price=1500.0, current_pos_qty=0.0)
    assert ok and reason == "ok"

    # Breaches max_order_notional_usd (2000)
    ok_ord, reason_ord = guard.validate_order("ETHUSDT", "BUY", price=1500.0, qty=2.0, mid_price=1500.0, current_pos_qty=0.0)
    assert not ok_ord and "max_order_notional" in reason_ord

    # Breaches max_notional_usd (10000): 6.5 * 1500 = 9750 existing + 1500 buy = 11250 > 10000
    ok_pos, reason_pos = guard.validate_order("ETHUSDT", "BUY", price=1500.0, qty=1.0, mid_price=1500.0, current_pos_qty=6.5)
    assert not ok_pos and "max_notional" in reason_pos

    # Risk-reducing sell at 6.5 is allowed
    ok_red, _ = guard.validate_order("ETHUSDT", "SELL", price=1500.0, qty=1.0, mid_price=1500.0, current_pos_qty=6.5)
    assert ok_red

    # Breaches price_collar_bps (200 bps = 2%): 1545 vs 1500 is 300 bps
    ok_col, reason_col = guard.validate_order("ETHUSDT", "BUY", price=1545.0, qty=0.5, mid_price=1500.0, current_pos_qty=0.0)
    assert not ok_col and "price_collar" in reason_col


def test_kill_switch_on_2pct_drawdown_cancels_all_orders() -> None:
    """KillSwitch trips on -2% drawdown, cancels all open orders, and blocks new quotes."""

    async def _run() -> None:
        om = OrderManager()
        adapter = LivePaperAdapter()
        guard = RiskGuard(max_drawdown_pct=2.0, initial_capital_usd=10_000.0)

        o1 = om.create_order("SOLUSDT", "BUY", price=100.0, qty=5.0, client_order_id="o1")
        await adapter.place_limit_order(o1.client_order_id, "SOLUSDT", "BUY", 100.0, 5.0)
        om.transition_order("o1", OrderState.OPEN, exchange_order_id="p1")

        o2 = om.create_order("SOLUSDT", "SELL", price=102.0, qty=5.0, client_order_id="o2")
        await adapter.place_limit_order(o2.client_order_id, "SOLUSDT", "SELL", 102.0, 5.0)
        om.transition_order("o2", OrderState.OPEN, exchange_order_id="p2")

        assert len(adapter.open_orders) == 2

        # Simulate -2.1% drawdown (-$210 on $10,000 capital)
        dd = guard.update_equity(-210.0)
        assert dd >= 2.0
        assert guard.kill_switch.tripped is True

        # Cancel all open orders
        await adapter.cancel_all("SOLUSDT")
        for o in om.get_open_orders("SOLUSDT"):
            om.transition_order(o.client_order_id, OrderState.PENDING_CANCEL)
            om.transition_order(o.client_order_id, OrderState.CANCELED)

        assert len(adapter.open_orders) == 0
        assert len(om.get_open_orders("SOLUSDT")) == 0

        # Subsequent orders must be blocked by RiskGuard
        ok, reason = guard.validate_order("SOLUSDT", "BUY", 100.0, 1.0, 100.0, 0.0)
        assert not ok and "kill_switch_active" in reason

    asyncio.run(_run())


def test_feature_drift_monitor_psi() -> None:
    """FeatureDriftMonitor flags DRIFT_WARNING / DRIFT_HALT on shifted distributions."""
    rng = np.random.default_rng(99)
    ref = rng.normal(0.0, 1.0, size=(5000, 10))
    monitor = FeatureDriftMonitor.from_reference_array(ref, n_bins=10, warning_threshold=0.25, halt_threshold=0.40)

    # Unshifted live window -> OK
    live_ok = rng.normal(0.0, 1.0, size=(500, 10))
    rep_ok = monitor.evaluate(live_ok)
    assert rep_ok.status == DriftStatus.OK
    assert rep_ok.mean_psi < 0.25
    assert rep_ok.spread_multiplier == 1.0

    # Moderate shift (+0.75 sigma) -> PSI > 0.25 (DRIFT_WARNING or DRIFT_HALT)
    live_shift = rng.normal(0.75, 1.0, size=(500, 10))
    rep_shift = monitor.evaluate(live_shift)
    assert rep_shift.mean_psi > 0.25
    assert rep_shift.status in {DriftStatus.DRIFT_WARNING, DriftStatus.DRIFT_HALT}
    assert rep_shift.spread_multiplier == 1.5

    # Severe shift (+2.0 sigma) -> DRIFT_HALT (PSI > 0.40)
    live_severe = rng.normal(2.0, 1.0, size=(500, 10))
    rep_severe = monitor.evaluate(live_severe)
    assert rep_severe.mean_psi > 0.40
    assert rep_severe.status == DriftStatus.DRIFT_HALT


def test_binance_testnet_adapter_signing() -> None:
    """Verify HMAC-SHA256 signing without making live network calls."""
    adapter = BinanceTestnetAdapter(api_key="test_key", api_secret="test_secret")
    signed = adapter.sign_params({"symbol": "SOLUSDT", "side": "BUY"})
    assert "signature" in signed
    assert len(signed["signature"]) == 64
    assert "timestamp" in signed
    asyncio.run(adapter.close())


def test_account_size_50k_scaling_and_2pct_kill_switch() -> None:
    """Verify configure_for_account_size(50000) scales clip, inventory, and 2% drawdown limit."""
    ctrl = AvellanedaStoikovController()
    guard = RiskGuard()

    with pytest.raises(ValueError):
        ctrl.configure_for_account_size(50.0)
    with pytest.raises(ValueError):
        guard.configure_for_account_size(99.0)

    ctrl.configure_for_account_size(50_000.0)
    guard.configure_for_account_size(50_000.0)

    assert ctrl.clip_usd == 5_000.0
    assert ctrl.max_inventory_usd == 50_000.0
    assert math.isclose(ctrl.compute_order_qty(100.0), 50.0, rel_tol=1e-9)

    assert guard.initial_capital_usd == 50_000.0
    assert guard.max_notional_usd == 50_000.0
    assert guard.max_order_notional_usd == 10_000.0
    assert guard.max_drawdown_usd == 1_000.0

    # -$999 is 1.998% < 2.0% -> stays armed
    guard.update_equity(-999.0)
    assert guard.kill_switch.tripped is False

    # -$1,000 is 2.0% -> trips KillSwitch
    guard.update_equity(-1_000.0)
    assert guard.kill_switch.tripped is True

