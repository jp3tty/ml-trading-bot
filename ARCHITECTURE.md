# System Architecture

Automated stock trading system using two independent binary ML classifiers — one to detect entry opportunities, one to detect early exits — executed via Alpaca's brokerage API on a twice-daily GitHub Actions schedule.

---

## Table of Contents

1. [Core Strategy](#1-core-strategy)
2. [Full Pipeline](#2-full-pipeline)
3. [Data Layer](#3-data-layer)
4. [Feature Engineering](#4-feature-engineering)
5. [Model Design](#5-model-design)
6. [Execution Engine](#6-execution-engine)
7. [Automation & Monitoring](#7-automation--monitoring)
8. [Key Design Decisions](#8-key-design-decisions)

---

## 1. Core Strategy

The system uses an **early-exit short-term trading** strategy built around two independent binary detectors:

| Detector | Question | Tuned For |
|----------|----------|-----------|
| **BUY** | Is this a valid entry? | F-beta (β=0.5) — precision-weighted; target 55%+ live win rate |
| **SELL** | Is this position turning? | Recall — exit at the first sign of decline |

The system defaults to **HOLD**. A position is only entered when the BUY detector fires above a confidence threshold, and only exited when the SELL detector fires on a currently held position.

### Why Two Detectors?

A single 3-class model (BUY / HOLD / SELL) cannot tune entry and exit independently. Separating them allows:

- The **BUY detector** to be tuned for precision-weighted quality signals, reducing false-positive entries
- The **SELL detector** to act as the safety net, cutting losing positions before they compound

### Objective History

**2026-05-06:** BUY detector switched to recall-first (precision floor 35–40%, ranked by recall). Rationale: SELL detector's 100% recall would bound losses from bad entries.

**2026-06-05 (current):** Reversed to precision-first (F-beta β=0.5, precision floor 50–55%). Rationale: 3-week paper trade produced 40% win rate (-$401.93 P&L). The SELL detector fired prematurely on some positions at large losses while not compensating for the volume of bad BUY entries. A 40% win rate with near-equal average win/loss cannot be profitable regardless of SELL behavior.

**2026-06-13:** Aligned live exit parameters to training parameters. Analysis of the first 4 trading days under the precision model revealed a critical deployment mismatch: the BUY champion was trained with TP=+1.0% / SL=-0.8% triple-barrier labels, but live orders used ATR-based stops (≈-4 to -5%) and no take-profit ceiling. As a result the bracket stop-loss orders were routinely cancelled by `close_position()` when the SELL model fired, leaving positions exposed to -11% to -14% losses against a stated -4% stop. Additionally, `time_in_force="day"` on bracket orders meant overnight positions had no stop protection at all. Fixed: live SL=-0.8% fixed, TP=+1.0% fixed, `time_in_force="gtc"`.

---

## 2. Full Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          DATA COLLECTION                                │
│                                                                         │
│   Alpaca Markets API                                                    │
│   ├── 872 US equities                                                   │
│   ├── 4-hour OHLCV bars  ──▶  saved_data/historical_4h/*.parquet       │
│   └── Daily bars         ──▶  saved_data/historical/*.parquet          │
│                                                                         │
│   FinViz Screener  ──▶  Momentum watchlist (live, per run)             │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        FEATURE ENGINEERING                              │
│                                                                         │
│   Triple-Barrier Labeling (Lopez de Prado)                              │
│   ├── BUY label:  take-profit hit before stop-loss within horizon       │
│   └── SELL label: stop-loss hit before take-profit within horizon       │
│                                                                         │
│   Feature Modes                                                         │
│   ├── indicators  — RSI, momentum, candlestick patterns, MACD, BBands  │
│   ├── catch22     — 22 canonical time series statistics (pycatch22)     │
│   └── combined    — indicators + catch22  [used in production]         │
└──────────────┬────────────────────────────────────┬─────────────────────┘
               │                                    │
               ▼                                    ▼
┌──────────────────────────┐          ┌─────────────────────────────┐
│      BUY DETECTOR        │          │       SELL DETECTOR         │
│                          │          │                             │
│  binary_search.py        │          │  binary_sell_search.py      │
│  Grid search:            │          │  Grid search:               │
│  · window, horizon       │          │  · window, horizon          │
│  · take_profit / SL      │          │  · sell_threshold           │
│  · RF or XGBoost         │          │  · RF or XGBoost            │
│  · n_estimators, depth   │          │  · n_estimators, depth      │
│                          │          │                             │
│  Champion selection:     │          │  Champion selection:        │
│  precision ≥ 50–55%      │          │  precision ≥ 40%            │
│  ranked by F-beta(β=0.5) │          │  recall ≥ 20%               │
│                          │          │  ranked by F1               │
│  champion_buy.pkl        │          │  champion_sell.pkl          │
└──────────────┬───────────┘          └──────────────┬──────────────┘
               │                                     │
               └──────────────────┬──────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          EXECUTION ENGINE                               │
│                            ml_trader.py                                 │
│                                                                         │
│  Pass 1 — SELL                                                          │
│  ├── Fetch all open Alpaca positions                                    │
│  ├── Run SELL detector on each held ticker                              │
│  ├── Gate: skip if (current_price − avg_entry) / avg_entry < +0.5%    │
│  └── Close position if signal fires above confidence floor              │
│                                                                         │
│  Pass 2 — BUY                                                           │
│  ├── Fetch FinViz momentum watchlist                                    │
│  ├── Skip any ticker already held                                       │
│  ├── Run BUY detector on each candidate                                 │
│  └── Place bracket order if confidence ≥ threshold                     │
│      (ATR-based stop loss, no TP ceiling by default)                   │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          ALPACA BROKERAGE                               │
│   Paper trading (default) · Live trading (--live flag)                  │
│   Bracket orders with ATR stop · Position size: equal-weight            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Layer

### Historical Data

| Property | Value |
|----------|-------|
| Source | Alpaca Markets REST API |
| Universe | ~872 US equities |
| Timeframe | **4-hour bars** (training), daily bars (legacy) |
| Format | Parquet, one file per ticker |
| Fields | Open, High, Low, Close, Volume |
| Adjustment | Split- and dividend-adjusted |

Training uses 4-hour bars exclusively. Each ticker is stored as a self-contained `.parquet` file under `saved_data/historical_4h/`, making it trivial to add tickers or refresh data independently.

### Live Inference Data

At inference time, each candidate ticker is fetched from Alpaca directly:

| Property | Value |
|----------|-------|
| Lookback | 90 calendar days |
| Timeframe | 4-hour bars (must match training) |
| Minimum bars | 100 (feature builder requires window=30 + horizon=12 + 50 buffer = 92) |

Tickers returning fewer than 100 bars (recently listed stocks, illiquid names with gaps) are skipped with an "insufficient data" warning rather than failing silently in the feature builder.

### Live Watchlist

At runtime, the system scrapes **FinViz** for a fresh momentum watchlist using these filters:

| Filter | Value |
|--------|-------|
| Market cap | Small cap and above |
| Relative volume | Over 2× average |
| 5-day performance | Positive |
| Sort | Market cap descending |

This produces a focused list of liquid, momentum-driven candidates for each trading session — no static ticker list to maintain.

---

## 4. Feature Engineering

### Labeling: Triple-Barrier Method

Labels are generated using the **triple-barrier method** (Lopez de Prado, *Advances in Financial Machine Learning*). For each candle, the next `horizon` bars are scanned using actual high/low prices:

```
                    ┌─────────────────────────────────┐
                    │  Take-Profit Barrier (+TP%)      │  ← Label 1 (BUY) if hit first
       entry ──▶    │─────────────────────────────────│
                    │  Stop-Loss Barrier (–SL%)        │  ← Label 0 if hit first
                    │                   time barrier   │  ← Label 0 if neither hit
                    └─────────────────────────────────┘
                         horizon candles
```

This produces meaningfully balanced labels tied to real reward:risk outcomes — not a simple return threshold that ignores path.

### Feature Modes

Three feature modes are supported:

**`indicators`** — Technical analysis features computed over a rolling window:
- Normalized OHLCV (open, high, low, close, volume relative to window mean)
- RSI, momentum strength
- Candlestick patterns: hammer, engulfing, doji
- MACD and MACD signal/histogram (normalized)
- Bollinger Band position and width
- Weekly momentum, trend SMA
- Composite bullish/bearish momentum scores

**`catch22`** — 22 canonical time series statistics from [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22), computed independently on the close price and volume series (44 features total). These capture distributional, autocorrelation, and nonlinear dynamics properties that technical indicators do not.

**`combined`** *(production default)* — Flattened indicator window matrix concatenated with catch22 statistics. Gives the model both interpretable pattern features and time series structure features.

---

## 5. Model Design

### BUY Detector

| Property | Value |
|----------|-------|
| Algorithm | XGBoost |
| Window size | 30 bars (4h) |
| Horizon | 12 bars (4h) ≈ 48 hours |
| Take profit / Stop loss (labels) | 1.0% / 0.8% |
| Decision threshold | 0.777 |
| Precision / Recall / F1 | 50.0% / 49.2% / 0.496 |
| Input | Combined features over rolling window |
| Training data | 4-hour bars, 1,312 tickers |
| Labeling | Triple-barrier (take-profit vs stop-loss) |
| Champion selection | `precision ≥ 50%` → ranked by **F-beta (β=0.5)** |
| Search date | 2026-06-07 (full dataset, precision-weighted) |

**Why precision-weighted?** 3 weeks of paper trading (80 closed trades) produced a 40% win rate and -$401.93 P&L. A 40% win rate with near-equal win/loss sizes cannot be profitable regardless of SELL model behavior. The new objective uses F-beta (β=0.5), which weights precision 4× more than recall. Trade frequency is lower but signal quality is higher.

**Previous champion (superseded):** Random Forest, window=21, horizon=6, 38.2% precision, 100% recall.

### SELL Detector

| Property | Value |
|----------|-------|
| Algorithm | Random Forest (n_estimators=200, max_depth=6) |
| Window size | 20 bars (4h) |
| Horizon | 5 bars (4h) |
| Sell threshold | 0.5% |
| Decision threshold | 0.597 |
| Precision / Recall / F1 | 41.3% / 99.9% / 0.585 |
| Runtime confidence floor | 0.30 (`--sell-confidence`) |
| Input | Combined features (inverted labels — SELL is the positive class) |
| Training data | 4-hour bars, same universe |
| Champion selection | `precision ≥ 40%` and `recall ≥ 20%` → ranked by **F1** |
| Search date | 2026-05-30 |

The model's baked-in decision threshold is intentionally sensitive. A **runtime confidence floor** is layered on top so the SELL signal only fires when the model's probability exceeds both the model threshold *and* this floor — preventing hairpin exits on marginal signals without requiring a full retrain.

### Hyperparameter Search

Both detectors are trained via **grid search** across:

```
window_size    · how many historical bars the feature window covers
horizon        · how many bars ahead to scan for the barrier outcome
take_profit    · TP barrier height (BUY) or sell threshold (SELL)
stop_loss      · SL barrier depth
classifier     · random_forest or xgboost
n_estimators   · 100 or 200 trees
max_depth      · tree depth (5, 8, 10, 12, or unlimited)
min_precision  · precision floor for champion eligibility
```

Data is loaded once per unique `(window, horizon, take_profit, stop_loss)` combination, then reused across all classifier variants — this is the most expensive part of the search and the key optimization that makes a 240-combo quick search feasible in ~3 hours.

Champion models are saved as `.pkl` files and promoted to production automatically when a new search completes.

---

## 6. Execution Engine

### Trading Loop (`ml_trader.py`)

Each run executes two independent passes:

```
┌─────────────────────────────────────────────────────┐
│  Pass 1 — SELL (exit management)                    │
│                                                     │
│  1. Fetch all open positions from Alpaca            │
│  2. For each held ticker:                           │
│     a. Pull latest 4h bars                         │
│     b. Build SELL features                         │
│     c. If (current_price − avg_entry) / avg_entry < +0.5%: skip │
│     d. If SELL probability ≥ confidence floor:     │
│        → Close position at market                  │
│                                                     │
│  Note: SELL pass is independent of the watchlist.  │
│  Held tickers are never missed regardless of       │
│  whether FinViz returns them.                      │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│  Pass 2 — BUY (entry scanning)                      │
│                                                     │
│  1. Fetch FinViz momentum watchlist                 │
│  2. Check current positions (max 20)                │
│  3. For each candidate not already held:            │
│     a. Pull latest 4h bars                         │
│     b. Build BUY features                          │
│     c. If BUY probability ≥ confidence threshold:  │
│        → Fetch live ask price                      │
│        → Calculate fixed SL (-0.8%) and TP (+1.0%) │
│        → Place GTC bracket order on Alpaca          │
│        → Log order with RSI, momentum, order ID    │
└─────────────────────────────────────────────────────┘
```

> **Exit priority:** The bracket TP/SL orders placed with Alpaca are the primary exit mechanism. The SELL model pass is a secondary early-exit signal. When `close_position()` is called by the SELL pass, Alpaca cancels any open bracket orders for that symbol before submitting the market sell — so the SELL model effectively overrides the bracket stop whenever it fires. The bracket stop acts as a true safety net only when the SELL model does not fire within the position's lifetime.

### Order Parameters

| Parameter | Value |
|-----------|-------|
| Order type | Bracket (entry + stop loss + take profit) |
| Stop loss | -0.8% below live ask (matches BUY model training SL barrier) |
| Take profit | +1.0% above live ask (matches BUY model training TP barrier) |
| Time-in-force | GTC — stops and TP orders survive overnight |
| Entry price | Live ask price at order time |
| Max positions | 20 concurrent |
| Position sizing | Equal-weight (Alpaca notional) |
| ML SELL gate | P&L ≥ +0.5% required — computed as `(current_price − avg_entry_price) / avg_entry_price` |

Stop and take-profit are fixed percentages deliberately matched to the BUY model's training labels. The champion was trained on a triple-barrier framework with TP=1.0% and SL=0.8%; using different values in live deployment breaks the model's calibration — the model is predicting the outcome of *that specific* reward:risk setup, not a wider or narrower one.

---

## 7. Automation & Monitoring

### GitHub Actions Schedule

The trading loop runs automatically twice per market day via GitHub Actions:

| Run | UTC | Eastern |
|-----|-----|---------|
| Morning | 14:00 | ~10:00 AM EDT |
| Afternoon | 17:00 | ~1:00 PM EDT |

Runs execute Monday–Friday only. A 2-hour buffer is built into the schedule to account for GitHub Actions queue lag while staying safely within market hours (9:30 AM–4:00 PM ET).

After each run, the workflow commits updated `orders.csv` and `signals.csv` back to the repository so the dashboard always reflects current data.

### Streamlit Monitoring Dashboard

A live dashboard at `dashboard/app.py` provides real-time visibility into paper trading performance:

| Section | Content |
|---------|---------|
| **Account Summary** | Portfolio value, buying power, day P&L |
| **Model Behavior** | Buy scores, hit rate by confidence, one scan ranked, SELL model decisions |
| **Active Positions** | Open positions with entry price, current price, unrealized P&L, RSI and momentum at entry |
| **Trade History** | Entry/exit date, entry/exit price, realized P&L, exit type (Take Profit / Stop Loss / Bot Sell) |
| **Signal Log** | Full history of every ticker scored per run |

Deployed on **Streamlit Community Cloud**, connected directly to this repository. No separate data pipeline — the dashboard reads `orders.csv` and `signals.csv` from the repo, which are kept current by the GitHub Actions commit step.

**Exit type classification** (`dashboard/metrics.py`): each exit is named from the type of the sell order that filled. A stop order is the bracket's Stop Loss, a limit order is its Take Profit, and a market order is the bot's own exit through `close_position()` (ML SELL signal or MAX_HOLD force-close), shown as Bot Sell. Buys and sells are paired per symbol, oldest shares first, by quantity.

**Model Behavior tab** (`dashboard/model_behavior.py`): covers scores since the last BUY threshold change, which marks the current model. A score is a hit if the price rises 1.0% before falling 0.8% within 12 four-hour IEX bars, starting from the first bar to open after the scan. If the BUY model's label changes, update `TARGET_*` in `dashboard/metrics.py`.

### Trade Logging

Every order placed is appended to `paper_trade_log/orders.csv` with:
- Timestamp, symbol, side, quantity, entry price
- Stop loss and take profit levels
- BUY confidence score
- RSI and momentum strength at entry
- Alpaca order ID (for reconciliation)

At the start of each run, `sync_bracket_exits` reconciles positions closed by bracket SL/TP orders between runs. It paginates forward through Alpaca's closed order history (from the earliest outstanding BUY date, up to 20 pages of 500 orders each) to recover fill prices and log them as `SELL` rows. If a position is confirmed closed by Alpaca but the fill price is unrecoverable, a `RECONCILE` row (`order_id=RECONCILE`) is written to zero the net quantity and prevent the phantom position from recurring on future runs. Before writing the RECONCILE row, `get_live_price()` is called to capture the current market price as an approximate exit price in `entry_price`; this allows P&L estimation even when the exact fill is unavailable. If the price fetch fails, `entry_price` is left blank (pre-existing behavior).

Every signal scored (including non-triggers) is appended to `signals.csv` for post-hoc analysis.

---

## 8. Key Design Decisions

**Triple-barrier labeling over fixed-horizon returns.**
A simple "did price go up 1% in 5 days?" label ignores path and creates asymmetric risk. Triple-barrier labels tie directly to actual trade outcomes — a BUY label means the take-profit would have been hit before the stop-loss, so the model learns setups that produce real positive reward:risk, not just directional moves.

**Live TP/SL must match training barriers exactly.**
The BUY model is not predicting "will this stock go up." It is predicting "will the +1.0% take-profit barrier be hit before the -0.8% stop-loss barrier within 12 bars." Deploying with a different TP or SL invalidates the model's calibration entirely — the win rate and confidence scores only hold for the exact barrier setup the model was trained on. When we discovered live exits averaging -11% against a trained SL of -0.8%, the root cause was ATR-based stops (≈-4%) paired with no TP ceiling, meaning the SELL model was the real exit mechanism and bracket stops were being cancelled by `close_position()` before they could trigger. Fixed 2026-06-13.

**Precision-weighted BUY (F-beta β=0.5), F1-first SELL.**
These objectives reflect what matters at each stage. The BUY model must generate signals with a win rate above 50% to be profitable — paper trading at 40% win rate validated that recall-first was insufficient even with a fast SELL detector. F-beta (β=0.5) weights precision 4× more than recall. SELL is balanced between not missing exits and not creating excessive churn (F1).

**Independent champion models with runtime overrides.**
Each model is promoted to production as a `.pkl` file, independent of the other. The runtime `--sell-confidence` flag provides a soft tuning layer between retrains — adjusting sensitivity without touching the model. This decouples operational tuning from the (expensive) search-and-retrain cycle.

**4-hour bars for training, FinViz for candidate selection.**
4h bars strike a balance between intraday noise and the multi-day momentum that FinViz screeners capture. The screener narrows the universe to high-momentum, high-volume candidates at runtime, so the model only needs to make a binary decision on pre-filtered setups rather than scanning the entire market.

**SELL gated by minimum P&L (+0.5%).** *Since 2026-12-28 early selling is off (`EARLY_SELL = False`): the SELL model scores and logs, but only the bracket and the max-hold rule close positions. The gate below applies if it is turned back on.*
The SELL model is intentionally tuned for high sensitivity (recall-first, threshold=0.040), which means it fires readily — including on positions that have moved against entry. The stop-loss bracket handles downside exits; the ML SELL model should only accelerate exits from profitable positions. A `MIN_SELL_PNL_PCT = 0.005` gate in `ml_trader.py` suppresses SELL signals when P&L is below +0.5%, filtering out noise-driven exits without retraining the model. The +0.5% floor is half the take-profit target (+1.0%), confirming real upward movement before an early exit is allowed.

P&L is computed directly as `(current_price − avg_entry_price) / avg_entry_price` using the same live price already fetched for inference and `position.avg_entry_price` from Alpaca. This avoids reliance on `position.unrealized_plpc`, which can diverge from the true mark-to-entry P&L in paper trading accounts due to pricing discrepancies — causing the gate to pass when it should block.

**Two-pass execution (SELL before BUY).**
Running SELL before BUY ensures losing positions are cut before new capital is deployed. It also decouples exit logic from entry logic — the SELL pass operates on Alpaca's actual held positions, not the FinViz watchlist, so a held ticker is never missed even if it drops out of the momentum screener.
