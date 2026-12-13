# MFT Alpha & Stochastic Execution Engine

Production-grade Medium-Frequency Trading (MFT) research, distributional alpha modeling, Avellaneda-Stoikov stochastic market making, deterministic OMS/risk control, and real-time FastAPI WebSocket telemetry for Binance USD-M Perpetual Futures (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`).

---

## 1. System Architecture

```mermaid
flowchart LR
    A["Binance Data Vision<br/>aggTrades / bookDepth / metrics"] --> B["5s Bar Lake &<br/>Causal Feature Store"]
    B --> C["Purged Walk-Forward<br/>Dataset (70/15/15)"]
    C --> D["Ridge + LightGBM +<br/>DistributionalPatchTransformer"]
    D --> E["SLSQP Meta-Alpha<br/>Ensemble (mu, sigma)"]
    E --> F["Avellaneda-Stoikov<br/>Asymmetric Quoter"]
    F --> G["RiskGuard + PSI Drift<br/>+ Hard KillSwitch"]
    G --> H["Deterministic OMS<br/>FSM + TokenBucket"]
    H --> I["LivePaperAdapter /<br/>BinanceTestnetAdapter"]
    H --> J["FastAPI + WS /ws/live<br/>Dark-Mode Terminal UI"]
```

### Repository Layout
- `src/data/`: Async Binance Data Vision downloader (`downloader.py`), 5-second bar aggregator with strict backward `join_asof` (`bars.py`), cross-asset stationary feature store (`features.py`), continuous bps targets (`targets.py`), and end-to-end runner (`pipeline.py`).
- `src/models/`: Purged walk-forward PyTorch dataset (`dataset.py`), Ridge & LightGBM baselines (`baselines.py`), causal `DistributionalPatchTransformer` + `GaussianNLLWithICLoss` (`distributional_transformer.py`), training/calibration (`train.py`), and SLSQP `Meta-Alpha Ensemble` (`ensemble.py`).
- `src/execution/`: `AvellanedaStoikovController` with asymmetric quote-pull & volatility spread floor (`avellaneda_stoikov.py`), queue-aware backtester (`backtester.py`), exact PnL attribution & hourly Sharpe/Sortino (`attribution.py`), and Validation-calibrated runner (`run_backtest.py`).
- `src/oms/`: Finite-state machine `OrderManager` & `TokenBucketRateLimiter` (`order_manager.py`), `RiskGuard`, `KillSwitch` & `FeatureDriftMonitor` PSI (`risk_guard.py`), `LivePaperAdapter` & `BinanceTestnetAdapter` (`exchange_adapter.py`), and async live runner (`runner.py`).
- `src/serving/`: FastAPI WebSocket telemetry & control server (`app.py`) and dark-mode terminal UI (`static/index.html`).

---

## 2. Multi-Asset MFT Data Lake & Causal Feature Store

- **Universe**: `BTCUSDT`, `ETHUSDT`, `SOLUSDT` (Binance USD-M Perpetual Futures, 30 completed UTC days).
- **Scale**: `518,400` contiguous 5-second bars per symbol; `517,536 × 43` aligned feature+target rows per symbol (`0` nulls/NaNs).
- **Zero-Leakage Guarantees**:
  - `bookDepth` (±1% / ±2%) and `metrics` (`sum_open_interest_value`, `count_toptrader_long_short_ratio`) joined with `join_asof(..., strategy="backward")`.
  - Cross-asset `BTCUSDT` 5s/30s/120s log returns and 30s trade-flow imbalance aligned on exact timestamps.
  - Trailing Z-score normalization (`window=720` bars = 1 hour) shifted by 1 bar (`shift(1)`) and clipped to `[-10.0, 10.0]`.
- **Purged Walk-Forward Splits**: Chronological `70%` Train (`1,085,100` samples) / `15%` Val (`232,137` samples) / `15%` Test (`232,140` samples) separated by `72`-bar (6-minute) purge gaps.

---

## 3. 30-Day Out-of-Sample Alpha Benchmark

The `DistributionalPatchTransformer` (`d_model=64`, `n_heads=4`, `n_layers=2`, `dropout=0.25`, `linear_skip`, 1-epoch linear warmup + cosine decay, `GaussianNLLWithICLoss(ic_weight=0.2)`) is combined with Ridge (`alpha=10.0`) and LightGBM (`n_estimators=300`, `lr=0.03`) via Validation-calibrated non-negative SLSQP simplex stacking:
- **30s Weights**: `Ridge = 1.0000`, `LightGBM = 0.0000`, `PatchTransformer = 0.0000`
- **120s Weights**: `Ridge = 0.8249`, `LightGBM = 0.0000`, `PatchTransformer = 0.1751`

| Model | Scope | Horizon | Pearson IC | Rank IC | Tail Acc | RMSE (bps) |
|---|---|---|---:|---:|---:|---:|
| Ridge | OVERALL | 30s | 0.0267 | 0.0347 | 0.5202 | 6.9644 |
| LightGBM | OVERALL | 30s | 0.0235 | 0.0325 | 0.5194 | 6.9739 |
| PatchTransformer | OVERALL | 30s | 0.0172 | 0.0292 | 0.5158 | 6.9711 |
| **Meta-Ensemble** | **OVERALL** | **30s** | **0.0267** | **0.0347** | **0.5202** | **6.9644** |
| Ridge | OVERALL | 120s | 0.0229 | 0.0182 | 0.5087 | 13.7314 |
| LightGBM | OVERALL | 120s | 0.0070 | 0.0164 | 0.5076 | 13.8281 |
| PatchTransformer | OVERALL | 120s | 0.0170 | 0.0162 | 0.5071 | 13.7224 |
| **Meta-Ensemble** | **OVERALL** | **120s** | **0.0232** | **0.0180** | **0.5076** | **13.7258** |

![Alpha Uncertainty Calibration and SNR Filter](results/alpha_ic_calibration.png)

---

## 4. Avellaneda-Stoikov Stochastic Control & PnL Attribution

Given mid-price $s_t$, Meta-Ensemble expected return $\hat{\mu}_t$ (bps), Transformer predicted volatility $\hat{\sigma}_t$ (bps), short-horizon volatility $\hat{\sigma}_{30s}$ (bps), and normalized inventory $q_t \in [-1, 1]$:

1. **SNR-Gated Drift**:
   $$\hat{\alpha}_t = \begin{cases} 0 & \text{if } |\hat{\mu}_t| / \hat{\sigma}_t < \text{snr\_gate} \\ s_t \cdot (\hat{\mu}_t \cdot 10^{-4}) & \text{otherwise} \end{cases}$$
2. **Reservation Price**:
   $$r_t = s_t + \hat{\alpha}_t - q_t \cdot \gamma \cdot (\hat{\sigma}_t \cdot 10^{-4} \cdot s_t)^2 \cdot \left(\frac{\text{horizon\_sec}}{120.0}\right)$$
3. **Dynamic Spread Floor & Optimal Half-Spread**:
   $$\delta_t = \max\left(\max(\text{base\_min\_half\_spread\_bps},\; \text{vol\_spread\_mult} \cdot \hat{\sigma}_{30s}),\; \frac{1}{2}\gamma\hat{\sigma}_t^2 + \frac{1}{\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right)\right)$$
4. **Asymmetric Quote-Pull**: Suppresses `ask_quote` when $\hat{\mu}_t / \hat{\sigma}_t > \text{pull\_snr\_threshold}$ and suppresses `bid_quote` when $\hat{\mu}_t / \hat{\sigma}_t < -\text{pull\_snr\_threshold}$.

### Out-of-Sample Validation-Calibrated Performance & PnL Attribution
Parameters `(base_min_half_spread_bps, gamma, pull_snr_threshold)` calibrated per symbol strictly on the Validation split and locked for single-pass Test evaluation (Sharpe/Sortino computed on 1-hour resampled returns, annualized by $\sqrt{8760}$):

| Fee Tier | Symbol | Net PnL ($) | Spread ($) | DirAlpha ($) | AdvSel ($) | Fees ($) | Hourly Sharpe | Hourly Sortino | MaxDD% | Vol ($M) | Fills |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Institutional Maker (-0.5 bps) | BTCUSDT | -16.14 | 106.92 | 34.23 | -163.98 | -6.70 | -7.84 | -8.03 | 0.25% | 0.13 | 134 |
| Institutional Maker (-0.5 bps) | ETHUSDT | +119.94 | 2,279.72 | 765.51 | -3,126.58 | -201.29 | 4.46 | 5.80 | 2.40% | 4.03 | 4,039 |
| Institutional Maker (-0.5 bps) | SOLUSDT | +404.61 | 514.58 | 520.62 | -654.31 | -23.71 | 14.19 | 20.66 | 1.47% | 0.47 | 480 |
| **Institutional Maker (-0.5 bps)** | **Portfolio** | **+508.41** | **2,901.22** | **1,320.36** | **-3,944.88** | **-231.71** | — | — | — | **4.63** | **4,653** |
| Standard VIP (+1.0 bps) | BTCUSDT | -36.24 | 106.92 | 34.23 | -163.98 | 13.40 | -16.57 | -16.48 | 0.37% | 0.13 | 134 |
| Standard VIP (+1.0 bps) | ETHUSDT | -483.95 | 2,279.72 | 765.51 | -3,126.58 | 402.59 | -17.24 | -19.46 | 5.76% | 4.03 | 4,039 |
| Standard VIP (+1.0 bps) | SOLUSDT | +333.47 | 514.58 | 520.62 | -654.31 | 47.43 | 11.72 | 16.78 | 1.48% | 0.47 | 480 |
| **Standard VIP (+1.0 bps)** | **Portfolio** | **-186.71** | **2,901.22** | **1,320.36** | **-3,944.88** | **463.41** | — | — | — | **4.63** | **4,653** |

![MFT Execution Tearsheet](results/mft_execution_tearsheet.png)

---

## 5. OMS Finite-State Machine & Risk Controls

- **Order FSM** (`src/oms/order_manager.py`): Enforces strict transitions across `PENDING_NEW -> OPEN -> PARTIALLY_FILLED -> FILLED` and `PENDING_CANCEL -> CANCELED`, raising `InvalidOrderTransitionError` on illegal transitions (e.g. `FILLED -> CANCELED`) and deduplicating duplicate fills by `trade_id`.
- **Rate Limiter**: Async `TokenBucketRateLimiter(rate_per_sec=10.0, burst=20)`.
- **Pre-Trade RiskGuard & KillSwitch** (`src/oms/risk_guard.py`): Enforces `max_notional_usd=10000`, `max_order_notional_usd=2000`, `price_collar_bps=200`, `max_drawdown_pct=2.0`, and `heartbeat_timeout_sec=15.0`.
- **PSI Concept-Drift Monitor**: Evaluates rolling Population Stability Index (`PSI > 0.25` -> `DRIFT_WARNING` widening spreads by `1.5x`; `PSI > 0.40` -> `DRIFT_HALT`).
- **Binance Futures Demo / Testnet**: Configurable via `BINANCE_FUTURES_BASE_URL` (defaults to `https://demo-fapi.binance.com`, also supports `https://testnet.binancefuture.com`) using `BINANCE_TESTNET_API_KEY` and `BINANCE_TESTNET_SECRET`.

---

## 6. Quickstart

### Local Execution
```bash
# 1. Run all unit & API tests
python -m pytest -v

# 2. Build 30-day Parquet data lake & causal feature store
python -m src.data.pipeline --symbols BTCUSDT ETHUSDT SOLUSDT --days 30

# 3. Train baselines, DistributionalPatchTransformer, and Meta-Alpha Ensemble
python -m src.models.baselines
python -m src.models.train --epochs 12
python -m src.models.ensemble

# 4. Run Validation-calibrated backtest & generate tearsheet
python -m src.execution.run_backtest

# 5. Run live paper OMS loop (30s)
python -m src.oms.runner --symbol SOLUSDT --mode paper --duration 30

# 6. Launch FastAPI WebSocket Telemetry & Dashboard (http://localhost:8000)
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

### Docker Deployment
```bash
docker compose up --build
```
