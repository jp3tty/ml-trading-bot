
# ML Trading Model Plan

## Overview

Build separate **binary classification models** for BUY and SELL signal detection, trained on historical stock data from Alpaca. This modular approach allows independent optimization of entry (BUY) and exit (SELL) decisions.

### Strategy: Early-Exit Short-Term Trading
- **Entry**: High-precision BUY signals (minimize false positives)
- **Exit**: Fast SELL signals at first sign of decline
- **Hold**: Default state when neither detector triggers

### Why Separate Detectors?

| Approach | Pros | Cons |
|----------|------|------|
| 3-class (SELL/HOLD/BUY) | Simpler, one model | Can't tune entry/exit independently |
| **Separate BUY/SELL** | Independent optimization, better control | More complex, two models to maintain |

For an early-exit strategy, separate detectors allow:
- **BUY detector**: Tuned for high precision (55%+ win rate)
- **SELL detector**: Tuned for sensitivity (quick exits)

---

## Architecture

```
                    ┌──────────────────┐
                    │  Data Collection │
                    └────────┬─────────┘
                             │
                   ┌─────────▼───────────┐
                   │ Feature Engineering │
                   └─────────┬───────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
     ┌────────▼────────┐     │     ┌────────▼────────┐
     │  BUY Detector   │     │     │  SELL Detector  │
     │  (Binary: 0/1)  │     │     │  (Binary: 0/1)  │
     └────────┬────────┘     │     └────────┬────────┘
              │              │              │
              └──────────────┼──────────────┘
                             │
                    ┌────────▼────────┐
                    │   ML Trader     │
                    │  (Orchestrator) │
                    └─────────────────┘
```

### Signal Flow
1. **No position**: Only BUY detector runs → triggers entry if confident
2. **In position**: Only SELL detector runs → triggers exit if declining
3. **Default**: HOLD (no action)

---

## Step 1: Gather Historical Data at Scale

### Goals
- Fetch historical OHLCV data for **500+ stocks**
- Collect **2-3 years** of daily data minimum
- Store efficiently using **Parquet** format

### Implementation

Create a new module: `data_collection/historical_collector.py`

```python
import pandas as pd
from datetime import datetime, timedelta
from alpaca_trade_api.rest import TimeFrame
import time
import os

class HistoricalDataCollector:
    def __init__(self, alpaca_conn, data_dir="saved_data/historical"):
        self.api = alpaca_conn.api
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def get_all_tradeable_symbols(self, min_price=5, max_price=500):
        """Get all active, tradeable US equities from Alpaca"""
        assets = self.api.list_assets(status='active', asset_class='us_equity')
        symbols = [
            a.symbol for a in assets 
            if a.tradable and a.shortable  # liquid stocks
            and not a.symbol.isdigit()  # filter out weird tickers
            and '.' not in a.symbol  # no preferred shares
        ]
        return symbols
    
    def fetch_and_save_historical(self, symbols, start_date, end_date, 
                                   timeframe=TimeFrame.Day, batch_size=200):
        """
        Fetch historical data for many symbols in batches.
        Alpaca allows up to 200 symbols per multi-bar request.
        """
        all_data = {}
        
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i:i+batch_size]
            print(f"Fetching batch {i//batch_size + 1}/{(len(symbols)-1)//batch_size + 1}")
            
            try:
                # Multi-symbol request (much faster than one-by-one)
                bars = self.api.get_bars(
                    batch,
                    timeframe,
                    start=start_date,
                    end=end_date,
                    feed="iex",
                    adjustment='all'  # Include splits/dividends
                ).df
                
                if not bars.empty:
                    # Group by symbol and save
                    for symbol in bars.index.get_level_values('symbol').unique():
                        symbol_data = bars.xs(symbol, level='symbol')
                        all_data[symbol] = symbol_data
                        
            except Exception as e:
                print(f"Error fetching batch: {e}")
            
            time.sleep(0.5)  # Rate limiting
        
        # Save as parquet (efficient storage)
        for symbol, df in all_data.items():
            df.to_parquet(f"{self.data_dir}/{symbol}.parquet")
        
        print(f"Saved {len(all_data)} symbols to {self.data_dir}")
        return all_data
```

### Usage

```python
from alpaca_trading import AlpacaConnection
from data_collection.historical_collector import HistoricalDataCollector

conn = AlpacaConnection(paper=True)
collector = HistoricalDataCollector(conn)

# Get tradeable symbols
symbols = collector.get_all_tradeable_symbols()
print(f"Found {len(symbols)} tradeable symbols")

# Fetch 2 years of daily data
collector.fetch_and_save_historical(
    symbols[:500],  # Start with top 500
    start_date="2022-01-01",
    end_date="2024-12-01",
    timeframe=TimeFrame.Day
)
```

---

## Step 2: Feature Engineering

### Goals
- Convert raw OHLCV data into ML-ready features
- Leverage existing indicators from `techAnalysis.py`
- Create sliding windows for time series classification

### Features to Include

| Feature | Source | Description |
|---------|--------|-------------|
| `open_norm` | OHLCV | Normalized open price (% change) |
| `high_norm` | OHLCV | Normalized high price |
| `low_norm` | OHLCV | Normalized low price |
| `close_norm` | OHLCV | Normalized close price |
| `rsi` | `TechnicalAnalysis` | Relative Strength Index (14-period) |
| `momentum_strength` | `TechnicalAnalysis` | Price momentum as % |
| `hammer` | `TechnicalAnalysis` | Hammer/Inverted Hammer (0/1) |
| `engulfing` | `TechnicalAnalysis` | Engulfing pattern (0/1/2) |
| `doji_num` | `TechnicalAnalysis` | Doji type (0-4) |

### Implementation

Create: `ml/feature_builder.py`

```python
import numpy as np
import pandas as pd
from techAnalysis import TechnicalAnalysis

class FeatureBuilder:
    def __init__(self, window_size=20, horizon=5):
        """
        window_size: Number of candles to look back (input sequence)
        horizon: Days ahead to determine buy/sell label
        """
        self.window_size = window_size
        self.horizon = horizon
        self.ta = TechnicalAnalysis()
    
    def build_features(self, df):
        """
        Build feature matrix from OHLCV data.
        Returns: X (n_samples, n_channels, window_size), y (n_samples,)
        """
        df = df.copy()
        df.columns = df.columns.str.lower()
        
        # Add technical indicators
        df = self.ta.momentum_trend(df)
        df['hammer'] = self.ta.hammer_signal(df).astype(int)
        df['engulfing'] = self.ta.engulfing_signal(df)
        
        # Doji as numeric (0=none, 1=standard, 2=dragonfly, 3=gravestone, 4=long_legged)
        doji_map = {'standard': 1, 'dragonfly': 2, 'gravestone': 3, 'long_legged': 4}
        df['doji_num'] = self.ta.doji_signal(df).map(doji_map).fillna(0)
        
        # Normalize OHLCV (percent change from window start)
        for col in ['open', 'high', 'low', 'close']:
            df[f'{col}_norm'] = df[col].pct_change(self.window_size)
        
        # Feature columns for model
        feature_cols = [
            'open_norm', 'high_norm', 'low_norm', 'close_norm',
            'rsi', 'momentum_strength', 'hammer', 'engulfing', 'doji_num'
        ]
        
        # Create labels: future return classification
        df['future_return'] = df['close'].shift(-self.horizon) / df['close'] - 1
        df['label'] = pd.cut(
            df['future_return'], 
            bins=[-np.inf, -0.02, 0.02, np.inf],
            labels=[0, 1, 2]  # 0=Sell, 1=Hold, 2=Buy
        )
        
        # Build sliding windows
        X, y = [], []
        valid_idx = df.dropna(subset=feature_cols + ['label']).index
        
        for i in range(len(valid_idx) - self.window_size):
            window = df.loc[valid_idx[i:i+self.window_size], feature_cols].values
            label = df.loc[valid_idx[i+self.window_size-1], 'label']
            
            if not np.isnan(window).any():
                X.append(window.T)  # Shape: (n_channels, window_size)
                y.append(int(label))
        
        return np.array(X), np.array(y)
```

---

## Step 3: Labeling Strategy

### Triple-Barrier Method (Current)

BUY labels use the **triple-barrier method** (Lopez de Prado) instead of a fixed-horizon return check. For each candle, the subsequent `horizon` candles are scanned using their high/low prices:

- **Label 1 (BUY):** `high >= entry * (1 + take_profit)` before `low <= entry * (1 - stop_loss)`
- **Label 0 (NOT BUY):** stop-loss hit first, both barriers on the same candle (tie → stop-loss wins), or neither hit within `horizon` candles (time barrier)

This is strictly better than the fixed-horizon approach because:
- It defines success by actual risk/reward, not just direction at a fixed future point
- Labels are path-aware — a price that spikes then crashes is correctly labeled 1 only if the spike comes first
- Positive-class balance is naturally higher and more meaningful

#### SELL Detector Labels
```
Label 1 (SELL):     future_return < sell_threshold (e.g., -0.5%)
Label 0 (NOT_SELL): Everything else
```
SELL labels remain fixed-horizon for now. Triple-barrier could be applied here too if the SELL detector underperforms.

### Key Parameters

| Parameter | Description | Search Range |
|-----------|-------------|--------------|
| `window_size` | Candles of history for features | 15–30 |
| `horizon` | Max candles to wait for a barrier to be hit | 6–9 |
| `take_profit` | Upper barrier — % gain to label as BUY | 0.005–0.015 |
| `stop_loss` | Lower barrier — % loss that cancels the BUY label | 0.003–0.008 |
| `min_precision` | Minimum precision floor for threshold optimizer | 0.48–0.52 |
| `min_recall` | Minimum recall floor for threshold optimizer | 0.05–0.10 |

Combinations where `stop_loss >= take_profit` are filtered out (must have positive reward:risk).

### Metric Targets — Architectural Decision (2026-06-05, current)

The BUY detector is now optimized for **precision over recall** using **F-beta (β=0.5)**. Key reasoning:

- 3 weeks of paper trading (80 closed trades) produced a 40% win rate and -$401.93 net P&L
- The SELL detector did not compensate for weak entry quality — it fired prematurely on some positions while not compensating for the volume of bad BUY entries
- A 40% win rate with near-equal win/loss sizes cannot be profitable regardless of SELL behavior
- 50%+ precision is the minimum viable threshold for profitability before spreads and slippage

| Metric | Target | Why |
|--------|--------|-----|
| **Precision** | ≥ 50–55% floor | Must exceed break-even win rate after costs |
| **F-beta (β=0.5)** | Maximize | Weights precision 4× more than recall — primary ranking metric |
| **Recall** | Accept lower | Fewer trades, each higher quality |

Champion selection ranks by **F-beta (β=0.5)** among models that meet the precision floor.
Threshold optimization picks the threshold that maximizes F-beta (β=0.5) subject to the precision floor.

#### Previous Decision (2026-05-06, reversed)

The BUY detector was optimized for recall over precision on the assumption that the SELL detector would manage bad entries. The precision floor was set to 35–40%. Paper trading invalidated this assumption. See [`reports/2026-06-05_performance_report.md`](reports/2026-06-05_performance_report.md) for the full analysis.

---

## Step 4: Model Training (Binary Detectors)

### Recommended Models for Binary Classification

| Model | Pros | Cons | Best For |
|-------|------|------|----------|
| **RandomForest** | Fast, handles imbalance well | Less pattern recognition | Quick iterations |
| **XGBoost** | Excellent performance, handles imbalance | Requires tuning | Production |
| **catch22 + RF** | Time series features + fast training | Feature extraction overhead | Current approach |

### Feature Modes

| Mode | Features | Speed | Accuracy |
|------|----------|-------|----------|
| `indicators` | Technical indicators (RSI, momentum, patterns) | Fast | Good |
| `catch22` | 22 time series statistics on price + volume | Medium | Better |
| `combined` | Both indicator and catch22 features | Slow | Best |

### Implementation

Implemented in: `ml/binary_search.py` and `ml/binary_feature_builder.py`

```python
from ml.binary_feature_builder import BinaryFeatureBuilder
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Build features with triple-barrier labels
feature_builder = BinaryFeatureBuilder(
    window_size=15,
    horizon=6,
    take_profit=0.010,   # +1% take-profit barrier
    stop_loss=0.005,     # -0.5% stop-loss barrier (2:1 reward:risk)
    feature_mode='combined'
)

X, y = feature_builder.build_features(df)

# Scale features (required for sklearn models)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train with class balancing
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)
```

### Hyperparameter Search

Use `ml/binary_search.py` for grid search:

```python
from ml.binary_search import BinaryHyperparameterSearch

search = BinaryHyperparameterSearch(
    data_dir="saved_data/historical_4h",
    results_dir="models/binary_search_results"
)

# Run search
champion = search.run_search(quick=True)

# Champion saved to:
# - models/binary_search_results/champion_binary_{timestamp}.pkl
# - models/binary_search_results/champion_params_{timestamp}.json
```

### Champion Selection Criteria

Champions are selected by **highest F-beta (β=0.5)** subject to a minimum precision floor (0.50–0.55). The decision threshold is chosen by `find_optimal_threshold()`, which picks the threshold that maximizes F-beta (β=0.5) among thresholds meeting the precision floor:

```python
# Precision floor enforced during threshold selection:
valid_idx = precisions >= min_precision
# F-beta (β=0.5) computed for each valid threshold — best one wins
beta2 = 0.25  # β=0.5 → β²=0.25
fbeta_scores = (1 + beta2) * p * r / (beta2 * p + r)
# Champion requires: precision >= min_precision, ranked by F-beta
```

Search space for the floor: `min_precision ∈ [0.50, 0.55]`.

---

## Step 5: Live Inference / Backtesting

### Binary Predictor

Create: `ml/binary_predictor.py`

```python
import numpy as np
import joblib
import glob
import os

from ml.binary_feature_builder import BinaryFeatureBuilder

class BinaryBuyPredictor:
    """
    Loads a trained binary BUY detector and makes predictions.
    """
    
    def __init__(self, model_path=None):
        """
        Args:
            model_path: Path to champion .pkl file. If None, loads latest.
        """
        if model_path is None:
            model_path = self._find_latest_champion()
        
        self.model_data = joblib.load(model_path)
        self.model = self.model_data['model']
        self.scaler = self.model_data['scaler']
        self.threshold = self.model_data['threshold']
        self.params = self.model_data['params']
        
        # Create feature builder with same params used in training
        self.feature_builder = BinaryFeatureBuilder(
            window_size=self.params['window_size'],
            horizon=self.params.get('horizon', 6),
            buy_threshold=self.params.get('buy_threshold', 0.02),
            feature_mode='catch22'
        )
    
    def _find_latest_champion(self):
        """Find most recent champion model"""
        pattern = "models/binary_search_results/champion_binary_*.pkl"
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No champion models found")
        return files[-1]
    
    def predict(self, df):
        """
        Predict BUY/NOT_BUY for most recent data point.
        
        Returns:
            dict with 'signal', 'probability', 'threshold', 'is_buy'
        """
        X, _ = self.feature_builder.build_features(df)
        
        if len(X) == 0:
            return None
        
        # Use most recent window, flatten if needed
        latest = X[-1:].reshape(1, -1) if len(X[-1:].shape) > 2 else X[-1:]
        
        # Scale and predict
        latest_scaled = self.scaler.transform(latest)
        proba = self.model.predict_proba(latest_scaled)[0, 1]
        
        return {
            'signal': 'BUY' if proba >= self.threshold else 'NOT_BUY',
            'probability': float(proba),
            'threshold': self.threshold,
            'is_buy': proba >= self.threshold
        }
    
    def get_model_info(self):
        """Return model metadata"""
        return {
            'params': self.params,
            'threshold': self.threshold,
            'precision': self.model_data.get('precision'),
            'recall': self.model_data.get('recall'),
            'f1': self.model_data.get('f1'),
            'win_rate': self.model_data.get('win_rate')
        }
```

### Integration with ML Trader

```python
class MLTrader:
    def __init__(self, paper=True):
        self.conn = AlpacaConnection(paper=paper)
        
        # Load binary detectors
        self.buy_detector = BinaryBuyPredictor()  # Loads latest champion
        # self.sell_detector = BinarySellPredictor()  # Future
    
    def should_buy(self, df):
        """Check if BUY detector triggers"""
        prediction = self.buy_detector.predict(df)
        if prediction and prediction['is_buy']:
            return True, prediction['probability']
        return False, 0.0
    
    def should_sell(self, df):
        """Check if SELL detector triggers (placeholder)"""
        # TODO: Implement SELL detector
        # For now, use simple stop-loss / take-profit
        return False, 0.0
    
    def run(self, symbols):
        for symbol in symbols:
            df = self.fetch_recent_data(symbol)
            
            if not self.check_existing_position(symbol):
                # No position - check BUY
                should_buy, confidence = self.should_buy(df)
                if should_buy:
                    self.execute_trade(symbol, 'BUY', confidence)
            else:
                # In position - check SELL
                should_sell, confidence = self.should_sell(df)
                if should_sell:
                    self.execute_trade(symbol, 'SELL', confidence)
```

---

## Project Structure

```
ml-trading-bot/
├── data_collection/
│   ├── __init__.py
│   └── historical_collector.py       # Bulk data fetching
├── ml/
│   ├── __init__.py
│   ├── feature_builder.py            # Original 3-class features (legacy)
│   ├── binary_feature_builder.py     # Binary classification features
│   ├── binary_search.py              # Hyperparameter grid search
│   ├── binary_predictor.py           # BUY detector inference
│   ├── trainer.py                    # Original trainer (legacy)
│   └── predictor.py                  # Original predictor (legacy)
├── saved_data/
│   ├── historical/                   # Daily parquet files
│   ├── historical_4h/                # 4-hour parquet files
│   └── scan_results.csv
├── models/
│   ├── binary_search_results/        # Grid search outputs
│   │   ├── champion_binary_*.pkl     # Best model + scaler + params
│   │   ├── champion_params_*.json    # Human-readable params
│   │   └── binary_search_*.csv       # All search results
│   └── rocket_trading_model.pkl      # Legacy 3-class model
├── stock_picker/
│   └── stock_screener.py
├── techAnalysis.py                   # Technical indicators
├── alpaca_trading.py                 # Alpaca REST (ML + collectors)
├── Streaming_Method/                 # Pattern scanner, streaming, legacy IBKR
├── ml_trader.py                      # Main trading orchestrator
├── ML_TRADING_PLAN.md                # This document
├── pyproject.toml
└── README.md
```

---

## Dependencies

### Required for Binary Detectors

```toml
[tool.poetry.dependencies]
scikit-learn = "^1.3.0"    # RandomForest, StandardScaler
xgboost = "^2.0.0"         # XGBoost classifier
pycatch22 = "^0.4.0"       # Time series features
pyarrow = "^14.0.0"        # Parquet support
joblib = "^1.3.0"          # Model serialization
pandas = "^2.0.0"
numpy = "^1.24.0"
```

### Optional (for alternative approaches)

```toml
aeon = "^0.7.0"            # Time series ML (RocketClassifier, etc.)
```

### Install via pip:

```bash
pip install scikit-learn xgboost pycatch22 pyarrow joblib pandas numpy
```

---

## Implementation Checklist

### Phase 1: Data Collection ✅
- [x] Create `data_collection/historical_collector.py`
- [x] Fetch symbols list from Alpaca
- [x] Download historical data (daily and 4-hour)
- [x] Save to parquet files

### Phase 2: Feature Engineering ✅
- [x] Create `ml/binary_feature_builder.py`
- [x] Implement indicator mode (technical indicators)
- [x] Implement catch22 mode (time series features)
- [x] Implement combined mode

### Phase 3: BUY Detector Training ✅
- [x] Create `ml/binary_search.py` (hyperparameter grid search)
- [x] Implement precision/recall optimization
- [x] Champion selection by F1 with precision/recall floors
- [x] Save champion model with scaler and threshold
- [x] Incremental CSV + JSON saving after every combination (crash-safe)
- [x] Switch labeling to triple-barrier method (`take_profit` + `stop_loss` barriers)
- [x] Switch default feature mode to `combined` (indicators + catch22)
- [x] Add MACD, Bollinger Bands, and multi-timeframe features to feature builder
- [x] **2026-05-06: Reframe BUY optimization target from precision → recall**
  - Threshold optimizer now maximizes recall subject to a minimum precision floor (0.35–0.40)
  - Champion selection now ranks by recall, not F1
  - `min_recall` removed from search space (redundant — optimizer directly maximizes it)
  - Precision floor lowered from 0.48 → 0.35–0.40 (enough to avoid commission drag)
- [x] Run search with recall-optimized objective — champion: Random Forest, window=21, horizon=9, take_profit=0.8%, stop_loss=0.5%, threshold=0.005, precision=37.1%, recall=100%, F1=0.541
- [x] **Re-run search on fresh 2023–2026 dataset (2026-05-29)** — retrained with `--quick --max-files 200` on 481 symbols covering 2023-01-01 to 2026-05-28. Champion unchanged architecturally (window=21, horizon=6, RF) but retrained on current market conditions. New: threshold=0.004, precision=38.2%, recall=100%, F1=0.553
- [x] **Re-run search with precision-weighted objective (2026-06-07, complete)** — switched from recall-first to F-beta (β=0.5), precision floor 50–55%. Ran `--quick` on all 1,312 files (240 combinations, ~45 hrs). New champion: XGBoost, window=30, horizon=12, take_profit=1.0%, stop_loss=0.8%, threshold=0.777, precision=50.0%, recall=49.2%, F1=0.496.
- [x] **Tightened quick search take_profit thresholds (2026-07-09)** — raised `take_profit` from `[0.008, 0.010, 0.015]` to `[0.020, 0.030, 0.040]` and `stop_loss` from `[0.005, 0.008]` to `[0.010, 0.015]`, intending to cut the BUY label rate from ~25% to ~5–10%. Ran `--quick` on the Windows PC. New champion: XGBoost, window=30, horizon=12, take_profit=2.0%, stop_loss=1.5%, threshold=0.820, precision=50.0%, recall=15.6%, F1=0.237, win_rate=50.0%.
- [x] **Diagnosed the 2026-07-09 champion as weak (2026-07-11/12)** — investigated why the result "felt like a coin toss":
  - **ROC-AUC = 0.574** (PR-AUC = 0.467 vs. a 40.4% base rate) — barely better than random. Across the full 288-combo grid, the best ROC-AUC anywhere is only ~0.687, and that combo's usable recall is in the single digits (TP counts of 1–3 — overfitting noise, not signal).
  - **Champion selection mechanically converges to precision ≈ `min_precision` floor**, independent of true model quality. `find_optimal_threshold()` maximizes F-beta(β=0.5) subject to a precision floor, and since F-beta only rewards more recall once the floor is cleared, the optimizer always lands at the lowest threshold that just barely clears the floor. The 2026-06-07 champion (precision 50.02%) and the 2026-07-09 champion (precision 50.00%) hit the same number from two unrelated searches — confirming this is a floor artifact, not a coincidence.
  - **The label-rate goal didn't land**: actual `buy_pct` at the champion's params is 40.4%, not the targeted 5–10%. `take_profit=2–4%` over a 12×4h-bar horizon is apparently still common on this instrument's volatility — need a larger `take_profit` or shorter `horizon` to hit the intended rarity.
  - **"Win rate" is not an independent check** — in this codebase `win_rate = TP/(TP+FP)`, the same formula as `precision`. Seeing them match is not cross-validation.
- [x] **Added diagnostics to `ml/binary_search.py` (2026-07-11)** — ROC-AUC, PR-AUC, and TP/FP counts are now logged per-combination, saved to `champion_params_*.json`, and shown in the console summary; the summary also flags that win_rate duplicates precision and warns when TP+FP < 30 (statistically noisy — several rows in the 2026-07-09 grid hit "precision=1.0" on just 1–3 samples).
- [x] **Full (non-quick) grid search on Windows PC (started 2026-07-12, complete 2026-07-18, pulled 2026-07-25)** — broader search space (`define_search_space()`, 2,016 combos) to get a more reliable read on whether any parameter combination has genuine separability. Result: no combination clears meaningfully-above-random ROC-AUC (min 0.545, mean 0.570, max 0.614 across the full grid; max 0.611 restricted to statistically robust rows with TP+FP≥30), and zero robust combos land the 5–10% target BUY label rate. Confirms the 2026-07-11/12 diagnosis was not a quick-search artifact — see 2026-07-25 update below.

### Phase 4: BUY Detector Integration ✅
- [x] Create `ml/binary_predictor.py`
- [x] Update `ml_trader.py` to use binary predictor
- [x] Paper trade for validation (`paper_trade_validator.py`)

### Phase 5: SELL Detector ✅
- [x] Create `ml/binary_sell_feature_builder.py`
- [x] Create `ml/binary_sell_search.py`
  - Fixed import fallback (`try ml.binary_sell_feature_builder / except binary_sell_feature_builder`)
  - Added `--max-files` CLI flag to limit parquet files per combination
  - Refactored `run_search()` to cache feature builds per data config — reduced 6-hour run to ~15 min
- [x] Train SELL detector — champion: XGBoost, window=20, horizon=5, sell_thresh=0.5%, precision=40.1%, recall=100%, F1=0.573
- [x] Create `ml/binary_sell_predictor.py`
- [x] Integrate with ml_trader.py
- [x] **Re-run SELL search on fresh 2023–2026 dataset (2026-05-30)** — identified that `sell_threshold=0.005` had been dropped from the quick search space, capping precision at ~34–35%. Restored 0.005 to `define_quick_search_space()` and re-ran with `--quick --max-files 200`. New champion: Random Forest, window=20, horizon=5, sell_thresh=0.5%, precision=41.3%, recall=99.9%, F1=0.585, threshold=0.597
- [x] **Retuned search space to fix always-fires SELL model (2026-06-25)** — the 2026-05-30 champion's 99.9% recall / 41% precision meant it fired on nearly every position regardless of conditions. Retuned `binary_sell_search.py`: `sell_threshold` 0.5%→1.5–3% (meaningful declines only), `horizon` 5→6/9/12 bars (matching BUY model), balanced class weights instead of 3:1 SELL weighting, and champion selection flipped from recall-floor to precision-floor (≥45–50% precision AND ≥20% recall, ranked by F1). Live brackets widened to SL=-2.0%/TP=+2.5% in the same commit to survive intraday noise. The retuned search space was not actually re-run at the time — see the full-search result below.
- [x] **Full (non-quick) grid search on this Mac under `caffeinate` (2026-07-25 → 2026-07-26)** — finally executed the retuned search space (1,152 combinations, full 1,312-file dataset, ~29 hours). Fixed a latent bug first: `define_search_space()` had `max_depth: [5, 10, None]`, the same unbounded-tree pattern that produced BUY's 732MB pickle; capped to `[5, 10, 15]` before running. **Result: zero combinations qualified as champion** (precision≥0.5 AND recall≥0.2 never cleared together) — `self.champion` stayed `None`, so the live SELL model is unchanged, still the weak 2026-05-30 champion (ROC-AUC≈0.53). ROC-AUC across the full grid: min 0.521, max 0.566, mean 0.545 — flat and, if anything, lower-ceilinged than the BUY grid (0.545–0.614, mean 0.570). The precision/recall trade-off is sharply bimodal, not a gradient: 865/1,152 combos cleared the precision floor only by predicting almost nothing (near-zero recall), while high-recall combos (up to ~99%) crash to 19–34% precision — nothing lands in between at any window/horizon/threshold/classifier/depth combination. This is the same weak-separability conclusion as the BUY full search, now confirmed for SELL with equal rigor: the current feature set doesn't carry a usable SELL signal at any labeling choice tried. Results: `models/sell_search_results/sell_search_20260726_172445.csv`.

### Phase 6: Full Integration ✅ / 🔄 Active
- [x] Combine BUY and SELL detectors in ml_trader.py
- [x] Implement position management logic
  - [x] `get_held_positions()` — fetch all open Alpaca positions once per run as `{symbol: position}`
  - [x] Two-pass run loop: SELL pass over held positions first, then BUY pass over watchlist
  - [x] BUY pass skips any symbol already held; SELL pass is independent of the watchlist
  - [x] `paper_trade_validator.py` mirrors the same two-pass logic with per-side signal logging
- [x] Dry run confirmed — both detectors load and scan without errors (2026-04-15)
- [x] BUY threshold fixed — lowered `--confidence` to 0.45 in CI workflow to match model's actual probability range (2026-05-08)
- [x] Paper trading active — full BUY + SELL system running via GitHub Actions (2026-05-08)
- [x] Trade logging enhanced — `ml_trader.py` writes RSI, momentum, and order ID to `orders.csv` at BUY/SELL time (2026-05-09)
- [x] Streamlit dashboard built — `dashboard/app.py` shows account value, active positions, trade history with entry/exit indicators, and signal log (2026-05-09)
- [x] CI auto-commits trade logs — workflow commits updated `orders.csv` and `signals.csv` after each run so dashboard data stays current (2026-05-09)
- [x] Switched dashboard to `alpaca-py` SDK — resolved persistent auth errors on Streamlit Cloud caused by the older `alpaca-trade-api` library (2026-05-11)
- [x] Dashboard deployed to Streamlit Community Cloud — live and accessible (2026-05-11)
- [x] Added runtime SELL confidence floor — `--sell-confidence 0.3` overrides the model's hairpin 0.040 threshold without retraining; SELL only fires when `probability ≥ 0.30` (2026-05-13)
- [x] Replaced fixed 1% stop loss with ATR-based safety net — stop set at `entry − 2.0 × ATR(14)`, giving each position room proportional to its actual volatility; take profit widened to 20% ceiling so the ML sell model handles normal exits; falls back to 3% if ATR is unavailable (2026-05-14)
- [x] Disabled take-profit ceiling exit — `USE_TAKE_PROFIT = False` in `ml_trader.py`; orders now use `oto` (stop-loss only) so all exits go via ML SELL signal or ATR stop; TP can be re-enabled by flipping the flag (2026-05-19)
- [x] Fixed stale-price stop-loss trigger — BUY orders previously anchored limit price and ATR stop to prior day's close; bot now fetches live ask via `get_live_price()` (quote → last trade → close fallback) immediately before each order so the stop is correctly placed relative to the actual fill price (2026-05-19)
- [x] Fixed duplicate buys and unlogged bracket exits — deduplication guard added so the same ticker isn't bought twice in a single run; bracket exit orders are now logged correctly to `orders.csv` (2026-05-26)
- [x] Fixed sync_bracket_exits() re-logging same exits every run — now checks existing order IDs in orders.csv before writing; also logs all unrecorded fills per symbol (not just the most recent), handling cases where a symbol had multiple buys with separate bracket orders (2026-05-27)
- [x] Fixed timeframe mismatch — live inference was fetching daily bars (TimeFrame.Day) but the models were trained on 4-hour bars; changed fetch_recent_data() to TimeFrame(4h), lookback reduced to 60 days (~300 4h bars, well above minimum) (2026-05-27)
- [x] Fixed paper_trade_validator.py bracket order parameters — was using hardcoded 1% SL / 2% TP; now uses ATR-based stop (2×ATR, 3% fallback) and TP disabled, matching ml_trader.py intent (2026-05-27)
- [x] Cleaned orders.csv — removed 24 duplicate SELL rows created by the old sync function (2026-05-27)
- [x] Monitor paper trade results and P&L via dashboard — 3-week analysis complete (2026-06-05); see `reports/2026-06-05_performance_report.md`
- [x] Aligned live TP/SL to BUY model training parameters (2026-06-13) — three bugs caused exits to average -11% against a trained SL of -0.8%: (1) `time_in_force="day"` let bracket stops expire at close leaving overnight positions unprotected; (2) ATR-based stops (~4–5%) were 5× wider than the trained SL barrier (0.8%); (3) no take-profit ceiling vs trained TP of +1.0%. Fixed: GTC bracket orders with fixed SL=-0.8% and TP=+1.0%, matching training exactly.
- [x] Added exit price logging to RECONCILE rows (2026-06-18) — RECONCILE exits previously left `entry_price` blank, making P&L calculation impossible for end-of-session closes. `sync_bracket_exits` now calls `get_live_price()` before writing a RECONCILE row and stores the current market price as an approximate exit price; falls back to blank if the fetch fails.
- [x] Added minimum P&L gate to SELL pass (2026-06-22) — SELL model is recall-tuned and was firing on losing positions, producing exits at -11% to -14% that bypassed the bracket stop-loss. Added `MIN_SELL_PNL_PCT = 0.005` constant; SELL signal is suppressed if unrealized P&L < +0.5%. The bracket SL (-0.8%) handles downside; the ML SELL is now restricted to accelerating exits from profitable positions only.
- [ ] Build backtesting framework
- [ ] Implement one-lot-per-symbol rule (prevent pyramid buying across sessions)
- [ ] Add time-of-day guard (no BUY orders after 3:45 PM ET)
- [x] **Add max hold period (2026-07-25)** — no code enforced the BUY model's implicit vertical (time) barrier; a position that never hit TP/SL could sit open indefinitely, past the 12-bar window the model's precision/recall are actually validated against. Added `self.max_hold_bars` (read from the live BUY champion's `horizon` param, currently 12) and `_get_position_entry_time()` (replays `orders.csv` FIFO, since Alpaca's position object has no entry timestamp). SELL pass force-closes once `bars_held >= max_hold_bars`, but **only if P&L ≤ 0** — a winner past the horizon still rides to the TP bracket rather than getting cut. Mirrored in `paper_trade_validator.py`. Checked historical trade data at the time: 15.5% of all-time trades ran past 12 bars, but all of those were pre-existing sync-bug artifacts (RECONCILE sweeps with blank `confidence`); in the clean post-2026-06-22 operating window, max observed hold was 6 bars — so this was a real architectural gap that hadn't yet caused visible harm.
- [x] **Replace FinViz scraper with Alpaca's native screener API (2026-07-27)** — the paper-trading bot appeared to go silent for ~10 days (last commit 2026-07-17) with no errors anywhere. Root cause: FinViz began serving deliberately corrupted ticker data (e.g. `OOTLY` instead of `OTLY`, `RRNG` instead of `RNG`) to the scraper's non-browser HTTP requests — almost certainly an anti-scraping defense (confirmed live: a bare request gets a structurally valid table with poisoned values; adding a real browser session/cookies instead returns no results table at all, implying the real data is JS/AJAX-loaded). Every scraped "ticker" failed Alpaca's data lookup, so zero candidates were ever scored, zero signals got logged, and the log files never changed — so the CI's `git diff --staged --quiet || git commit` found nothing to commit. The workflow was "succeeding" the entire time. Rather than continue working around FinViz's anti-bot measures (likely a ToS violation), replaced the watchlist source entirely: `AlpacaConnection.get_most_active_symbols()` (`alpaca_trading.py`) calls Alpaca's `/v1beta1/screener/stocks/most-actives` endpoint directly (not wrapped by the legacy `alpaca-trade-api` SDK, called via `requests` with the same first-party credentials), filters out share classes/warrants (symbols containing `.`) and sub-`$5` names via a batched `get_snapshots()` price lookup. `ml_trader.py`'s and `paper_trade_validator.py`'s `get_watchlist()` now call this instead of `stock_picker.stock_screener.get_tickers()`. Also added `AlpacaConnection.get_tradable_symbols()` + `MLTrader._validate_watchlist()` as a standing guard — logs a loud `ERROR` if ≥50% of any future watchlist source's tickers aren't real Alpaca symbols, so a failure like this is caught in the next run's log instead of silently persisting for 10 days. Note: `stock_picker/stock_screener.py` (FinViz scraping) is unchanged and still used by the separate `Streaming_Method/scanner.py` subsystem, which wasn't part of this fix.
- [x] **Filtered the BUY watchlist — ETFs, pennies, thin names (2026-09-01, commit 5e86326)** — exit-analysis session found that the current-config loss (−$1,264 over 62 round-trips since the 2026-06-25 bracket change) was almost entirely 12 gap-through stop-losses filling at −6% to −17.6% on thin sub-$5 names; the rest of the book was ~breakeven. `AlpacaConnection.get_most_active_symbols()` now (1) excludes ETFs/ETNs by asset-name match (`_FUND_NAME_RE` — leveraged/inverse funds like SOXL/SQQQ/TQQQ/QID that were routinely in the watchlist, bond ETFs, crypto trusts; swept against the full active-equity list with zero operating-company false positives), (2) raises the price floor $5 → $10, (3) adds a `price × consolidated daily volume ≥ $100M` liquidity floor. Shrinks the raw 50-name screener output to ~15–20 clean individual equities; logs every drop with its reason; warns if the filtered list falls below 5. The microcap-gap problem was already largely fixed by the 2026-07-27 Alpaca-screener switch (worst stop since then −2.76% over 35 trades) — this hardens it and removes the leveraged-ETF churn.
- [x] **Added a re-entry cooldown to the BUY pass (2026-09-01, commit 1fce099)** — the BUY detector has no memory of a just-closed trade, so it re-bought the same ticker hours-to-days after an exit (NVDA re-bought the same afternoon it stopped out; BITO −$54 over 3 consecutive stop-outs of the same name in two weeks). `MLTrader._symbols_in_cooldown()` replays `orders.csv` for the most recent exit per symbol; anything sold within `REENTRY_COOLDOWN_DAYS` (7 calendar days ≈ the BUY model's 12-bar/4h horizon) is dropped from the BUY candidate list in both `ml_trader.py` and `paper_trade_validator.py`, alongside held positions. Applies after any exit type. Tunable constant; 0 disables. Logs the cooldown roster each run.
- [x] **Backtested the SELL trigger — no change (2026-09-01)** — see the Phase 7 "Replace SELL ML model with a trailing stop" item, RESOLVED section. Bar-level backtest of every proposed change (raise `MIN_SELL_PNL_PCT`, native trailing stop at several widths, remove ML SELL entirely) shows all of them lose money vs the current gated ML SELL. Code left untouched. The loss driver is the ~60% stop-out rate (entry quality), not the exit logic.

### Phase 7: BUY Model Improvement 🔄 Active (started 2026-09-28)
Losses trace to entry quality, not exits (see 2026-09-01 backtest), so Phase 7 targets the BUY model. Order of work and status:
- [x] **Step 1 — Walk-forward validation (2026-10-12).** `ml/walk_forward.py` splits by date with purging. Legacy split overstated ROC-AUC by ~0.05. See "Phase 7 progress" under Next Steps.
- [~] **Step 2 — Score models on simulated live-rules P&L** (−2%/+2.5% brackets, 12-bar max hold, top-5 per run) instead of precision at a floor. Break-even win rate ≈ 44%. *Partly done 2026-10-12:* `walk_forward.py` now reports the live-rules return of the top-5 picks per bar vs all names (the "return edge"). Still missing: slots, cooldown, and per-run (not per-bar) selection.
- [~] **Step 3 — Align training labels with live exits.** *First attempt 2026-10-12 (TP 2.5% / SL 2.0% / 12 bars): rejected.* AUC rose but the return edge didn't. See "Phase 7 progress". Still to evaluate:
  - [x] **3a — Train on the live-rules return directly — rejected (2026-11-23).** XGBoost regressor, rank by predicted return. Top-5 return edge −0.036 pts, positive in 1/8 folds (only the 18-day stub); a depth-4 rerun gave −0.075 pts (2/8). See "Phase 7 progress".
  - [ ] *Deprioritized (2026-11-23) — another label variant on the same features; 3a indicates the label isn't the bottleneck.* **3b — Volatility-scaled barriers** (TP/SL as multiples of ATR) so the label can't be won by picking volatile names.
  - [ ] *Deprioritized (2026-11-23) — same reason as 3b.* **3c — Label = TP-first vs SL-first only**, dropping time-exit rows, so the target is direction rather than "moved at all".
  - [ ] Volatility control for any candidate: compare its return edge against a volatility-only ranking, which has a negative edge (−0.30 pts).
- [x] **Step 4 — Refresh data (2026-11-23).** `data_collection/refresh_data.py`: SIP feed, 2022-01-03 → 2026-11-23, 1,079 stocks (233 funds excluded with the live watchlist's `_FUND_NAME_RE`) in `saved_data/historical_4h_2026/`, plus SPY, QQQ, IWM, DIA, 11 sector SPDRs and VIXY (4h + daily) in `saved_data/market_context/`. Regular-hours filter applied on load. New baseline: top-5 return edge +0.076 pts, 12/15 full folds. See "Phase 7 progress".
- [ ] **Step 5 — Market-context features, added in groups and ablated under walk-forward**: (a) SPY trend/volatility, (b) relative strength vs SPY and sector, (c) relative volume, gap, time of day. Hyperparameters fixed at champion values — no full grid. *Baseline to beat (2026-11-24): top-5 return edge +0.076 pts, 12/15 full folds, on `historical_4h_2026`.* *Bar raised (2026-12-02): also beat the low-volatility rule — top-5 by lowest trailing 30-bar vol, edge +0.153 pts, 12/15 full folds (see "Volatility controls"). First feature group: trailing vol and per-bar vol rank.*
  - *Reference updated (2026-12-28), data to 2026-12-24, funds excluded: model +0.081 pts (12/15 full folds), low-vol rule +0.141 (13/15). See "Step 5 — refreshed baseline and first features".*
  - [x] **Per-bar vol rank and vol vs. median — rejected (2026-12-28).** +0.069 pts, below the reference and below a random-noise placebo (+0.117).
  - [x] **SPY trend/volatility and VIXY change (group a) — rejected (2026-12-28).** Average of five models' edges +0.079 pts vs +0.076 reference; seed error ~0.012.
- [x] **Step 6 — Cheap regime-filter test on live trades (2026-10-12).** Rejected — no filter helped. See "Phase 7 progress".
- [ ] **Step 7 — Decide against criteria set in advance**: deploy only if the walk-forward **top-5 return edge is positive in most folds and large enough to matter** (target ≥ +0.10 pts/trade), with simulated live-rules P&L positive in most folds. ROC-AUC is secondary: step 3 showed it can rise with no return edge (revised 2026-10-28; was "ROC-AUC ≥ 0.62"). Otherwise consider a rules-based entry instead of more ML tuning.
- [ ] Ensemble multiple models (deferred until a single model clears step 7)
- [ ] Live trading (with small position sizes)

---

## Tips & Considerations

1. **Class Imbalance**: BUY signals are rare. Use `class_weight='balanced'` or `scale_pos_weight`.

2. **Data Leakage**: Never shuffle time series data. Always use temporal splits (`shuffle=False`).

3. **Transaction Costs**: A 50% win rate is break-even before fees. Target 55%+ precision.

4. **Overfitting**: Financial data is noisy. Watch for high recall with near-zero precision.

5. **Vacuously True Results**: 100% precision with <1% recall = model barely fires. Useless.

6. **Threshold Optimization**: The optimal threshold from training is saved with the model. Use it!

---

## Precision vs Recall Trade-off

For early-exit trading strategy:

| Precision | Recall | Trades/Month | Profitability |
|-----------|--------|--------------|---------------|
| 100% | 0.01% | ~1 | ❌ Statistically meaningless |
| 60% | 20% | Many | ✅ Sweet spot |
| 55% | 35% | Very many | ✅ Good if fees are low |
| 50% | 50% | Too many | ❌ Break-even before fees |
| **37%** | **100%** | **Very many** | **❌ Previous — produced 40% win rate in paper trading** |
| **55%** | **~50%** | **Moderate** | **🎯 Target — precision-weighted retrain in progress** |

**Current approach (2026-06-05):** Maximize F-beta (β=0.5) subject to a 50–55% precision floor. Paper trading (May 12 – June 1, 2026) showed the recall-first approach produced a 40% live win rate — insufficient for profitability regardless of SELL model behavior.

---

## Improving the BUY Detector

After initial training, you may find precision is acceptable but recall is low (model is too selective). Here are strategies to improve performance:

---

### 1. Lower the Decision Threshold (Quick Win)

Your model outputs probabilities. Trade precision for recall by lowering the threshold:

```python
# Current: threshold ~0.5 or optimized for precision
y_pred = (y_proba >= 0.5).astype(int)

# Try lower threshold for more signals:
y_pred = (y_proba >= 0.35).astype(int)  # More BUYs, lower precision
```

Control this in `find_optimal_threshold()` via the `min_precision` parameter.

---

### 2. Use All Available Data

The default `max_files=200` limits training data. Change to use all parquet files:

```python
# In load_data(), change:
def load_data(self, window_size, horizon, buy_threshold, max_files=None):  # Use all

# Or set explicitly:
files = glob.glob(f"{self.data_dir}/*.parquet")  # No slicing
```

More data → better generalization → potentially better recall.

---

### 3. Relax the Buy Threshold

Lower `buy_threshold` creates more BUY labels in training:

```python
# Current search space
'buy_threshold': [0.01, 0.015, 0.02, 0.025]  # 1-2.5% gains

# More relaxed (try these)
'buy_threshold': [0.005, 0.008, 0.01, 0.012]  # 0.5-1.2% gains
```

With 4h candles and `horizon=6`, that's targeting 0.5-1.2% gains over 24 hours.

---

### 4. Add More Technical Indicators

Expand beyond the current feature set:

| Indicator | Description | Implementation |
|-----------|-------------|----------------|
| **MACD** | Momentum/trend crossovers | `ta-lib` or custom |
| **Bollinger Bands** | Volatility breakouts | Rolling mean ± 2*std |
| **ATR** | Average True Range (volatility) | `ta-lib` or custom |
| **OBV** | On-Balance Volume | Cumulative volume direction |
| **Stochastic** | Overbought/oversold | %K and %D lines |
| **ADX** | Trend strength | Directional movement index |

Example implementation:

```python
# Bollinger Bands
df['bb_middle'] = df['close'].rolling(20).mean()
df['bb_upper'] = df['bb_middle'] + 2 * df['close'].rolling(20).std()
df['bb_lower'] = df['bb_middle'] - 2 * df['close'].rolling(20).std()
df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

# MACD
ema12 = df['close'].ewm(span=12).mean()
ema26 = df['close'].ewm(span=26).mean()
df['macd'] = ema12 - ema26
df['macd_signal'] = df['macd'].ewm(span=9).mean()
df['macd_hist'] = df['macd'] - df['macd_signal']
```

---

### 5. Multi-Timeframe Features

Add longer-term context to short-term signals:

```python
# For 4-hour data
df['daily_trend'] = df['close'].rolling(6).mean() > df['close'].rolling(24).mean()
df['weekly_momentum'] = df['close'].pct_change(42)  # ~1 week of 4h bars
df['monthly_trend'] = df['close'].rolling(180).mean().pct_change(42)
```

---

### 6. Filter for Quality Stocks

Exclude low-volume or penny stocks that are harder to predict:

```python
# In data loading or feature building
if df['volume'].mean() < 500000:  # Skip illiquid
    continue
if df['close'].mean() < 5:  # Skip penny stocks
    continue
```

---

### 7. Class Weights Tuning

Adjust class weights to prioritize catching BUY signals:

```python
# RandomForestClassifier
RandomForestClassifier(
    class_weight={0: 1, 1: 3},  # 3x importance on BUY
    ...
)

# XGBoost
XGBClassifier(
    scale_pos_weight=10,  # Higher = more weight on minority class
    ...
)
```

---

### 8. Ensemble Multiple Models

Combine predictions from different configurations:

```python
# Train multiple models with different settings
model_rf = RandomForestClassifier(...)
model_xgb = XGBClassifier(...)
model_catch22 = RandomForestClassifier(...)  # Trained on catch22 features

# Ensemble predictions
pred1 = model_rf.predict_proba(X)[:, 1]
pred2 = model_xgb.predict_proba(X)[:, 1]
pred3 = model_catch22.predict_proba(X)[:, 1]

ensemble_proba = (pred1 + pred2 + pred3) / 3
buy_signal = ensemble_proba > 0.4
```

---

### 9. Add Market Context Features

Include broader market conditions:

```python
# Fetch SPY or sector ETF data
spy_df = fetch_spy_data()

# Add market momentum
df['market_trend'] = spy_df['close'].pct_change(10)
df['market_above_sma'] = (spy_df['close'] > spy_df['close'].rolling(50).mean()).astype(int)

# Sector relative strength
df['rel_strength'] = df['close'].pct_change(20) - spy_df['close'].pct_change(20)
```

---

### Improvement Priority Order

1. ~~**Use all data files**~~ — `--max-files 200` is the recommended balance (~6 hrs on 1,312-file dataset); full dataset for final validation
2. ~~**Lower `buy_threshold`**~~ — Superseded by triple-barrier labeling
3. ~~**Adjust `min_precision`**~~ — Done (0.35–0.40 recall-first approach)
4. ~~**Triple-barrier labeling**~~ — Done; replaces fixed-horizon approach
5. ~~**Retrain BUY + SELL models**~~ — Done 2026-05-29/30; both champions updated on fresh 2023–2026 data
6. **Add MACD and Bollinger Bands** — after retraining validates the corrected inference
7. **Ensemble models** — combine multiple approaches

---

## Next Steps

### Phase 7 progress (2026-10-12)

**Step 1 — Walk-forward validation: done.** `binary_search.py`'s `load_data()` concatenates per-symbol files, then calls `train_test_split(shuffle=False)`. Its test set is therefore the last ~20% of *symbols* over the same dates as training, so market-wide moves leak across the split. This would make date-level features like SPY trend look spuriously predictive. `ml/walk_forward.py` fixes this: expanding-window folds with 3-month test windows. Any training row whose label window reaches into the test window is purged. It also reruns the legacy split on the same data for comparison. `BinaryFeatureBuilder` now records each sample's timestamp in `self.sample_times`.

Results with the live champion params (`champion_params_20260718_155350.json`), 395 random symbols, Mac data 2022-02 → 2024-11, 542k samples:

| Split | ROC-AUC | Precision at frozen 0.814 threshold | Top-5-per-bar hit rate − base rate |
|---|---|---|---|
| Legacy (symbol-ordered) | 0.591 | 52.5% | +7.2 pts |
| Walk-forward, 8 folds | **0.538** (0.520–0.557) | 41–50% | **+3.6 pts**, positive in 8/8 folds |

The leak inflated ROC-AUC by ~0.05, and the "50% precision" doesn't hold on later dates. A small but consistent ranking edge remains. **New baseline for every Phase 7 change: walk-forward ROC-AUC 0.538 / top-5 lift +3.6 pts.** Still to do: rerun on the training PC over 2023–2026 with `--max-files 0`. Results: `models/walk_forward_results/walk_forward_20261012_102224.{csv,json}`.

**Step 6 — Regime filter on live trades: rejected.** 114 round-trips since 2026-06-26 (net −$1,367), regime measured at the prior daily close (no lookahead). Significance via permutation test against random subsets of the same size:

| Buy only when… | Kept | Avg ret kept | Avg ret skipped | p (random ≥ kept) |
|---|---|---|---|---|
| SPY > 20-day SMA | 79 | −1.37% | −0.93% | 0.66 |
| SPY > 50-day SMA | 97 | −1.38% | −0.39% | 0.79 |
| SPY 5-day return > 0 | 59 | −1.93% | −0.49% | 0.96 |
| QQQ > 20-day SMA | 64 | −1.71% | −0.62% | 0.90 |
| Stock 20d return > SPY's | 53 | −2.28% | −0.32% | 0.99 |

Every filter kept *worse* trades than it skipped. The same held on names ≥ $10 only. In the live trades, losses concentrate in extended entries: by RSI-at-entry quartile, average returns were +0.1% / −1.0% / −1.7% / −2.4%. 447k historical 4h bars (≥ $10, live brackets) show the same direction but only ~0.15 pts (RSI < 30 → +0.16%, RSI > 80 → +0.02%). So no RSI cap either. Since the 2026-09-01 watchlist filter: 26 trades, +$18, 50% win (small sample).

**Step 3 — Live-aligned labels: higher AUC, no return edge (2026-10-12).** `walk_forward.py` gained `--take-profit/--stop-loss/--horizon/--min-price`. It also reports a label-independent yardstick: the live-rules return of the top-5 picks per bar vs all names. Same 395 symbols, bars ≥ $10, 8 folds:

| | A: current labels (+1.0% / −0.8%) | B: live labels (+2.5% / −2.0%) |
|---|---|---|
| Walk-forward ROC-AUC | 0.539 (0.521–0.552) | 0.593 (0.574–0.611) |
| Top-5 hit-rate lift | +4.0 pts, 7/8 folds | +7.1 pts, 8/8 folds |
| Top-5 live-rules return | +0.171%/trade | +0.156%/trade |
| **Top-5 return edge vs all names** | **+0.016 pts** (5/8 folds) | **+0.001 pts** (3/8 folds) |

Why B scores better without earning more: "hit +2.5% before −2.0%" is cheapest to predict by picking stocks that move a lot in either direction. Ranking by trailing volatility alone reproduces about half of B's hit-rate lift (+3.2 pts). Its picks hit the stop 59% of the time vs 43% for all names, and return −0.16% vs +0.14%/trade. **Lesson: judge models by the return edge, not AUC or precision.** Neither model picks stocks that beat the average stock under the live brackets, consistent with the ~breakeven live book since 2026-09-01. Candidates 3a–3c are listed in the Phase 7 checklist. If none shows a consistent positive return edge, that is the trigger for the step 7 rules-based fallback. Results: `models/walk_forward_results/walk_forward_20261012_154920.*` (A) and `walk_forward_20261012_172832.*` (B).

**Step 3a — Regress on live-rules return: no edge (2026-11-23).** `ml/walk_forward_regression.py` fits an XGBoost regressor on each bar's live-rules return (same cache, folds, purging and top-5 yardstick as `walk_forward.py`) and adds two controls: per-bar Spearman IC, and a volatility-only ranking. Same 357 symbols ≥ $10, 428,985 samples, 8 folds:

| | A: classifier (+1.0% / −0.8%) | 3a: regressor, depth 10 | 3a: regressor, depth 4 |
|---|---|---|---|
| Top-5 return edge vs all names | +0.016 pts (5/8) | **−0.036 pts (1/8)** | **−0.075 pts (2/8)** |
| Per-bar IC | — | −0.001 (−0.023 to +0.027) | +0.000 (−0.029 to +0.044) |
| Volatility-only control | −0.30 pts | −0.265 pts | −0.265 pts |

The regressor avoids the volatility trap that sank the live-label classifier but its picks still trail the average name in all 7 full-length folds at depth 10 (−0.03 to −0.11 pts); the only positive fold is the 18-day Nov 2024 stub. The depth-4 rerun (400 trees) rules out overfitting as the cause: 2/8 positive folds, IC ≈ 0. **Three different targets (A, B, 3a) all give ≈ zero return edge on the same 622 per-symbol features, so the bottleneck is the features, not the label.** 3b/3c (more label variants) deprioritized; next is Step 4 (data refresh) → Step 5 (market-context features). Note: the summary's fold mean weights the 18-day stub equally with full folds. Results: `models/walk_forward_results/walk_forward_reg_20261123_092753.*` (depth 10) and `walk_forward_reg_20261123_094555.*` (depth 4).

**Step 4 — Data refresh and new baseline (2026-11-23/24).** `data_collection/refresh_data.py` re-downloaded full history (not appended — `adjustment='all'` re-adjusts old bars for every split/dividend since 2024-11) into new folders so the Nov-2024 IEX snapshot stays reproducible. SIP was available on the account, so volume is full consolidated volume. All 1,079 stocks and 16 market-context tickers saved, 0 failures, 39 stale >30 days (delisted/acquired — kept to avoid survivorship bias). Run record: `saved_data/historical_4h_2026/_manifest.json`.

Differences from the old data, and how they're handled:
- **Extended hours.** SIP fills pre-market (08:00 UTC) and after-hours bars that IEX rarely did (~4.3 vs ~2.3 bars/day), which would shrink the 12-bar horizon from ~5 to ~3 trading days. `data_collection/bar_filters.regular_hours_only()` keeps only bars overlapping 9:30–16:00 ET (12:00, 16:00, and 20:00 UTC in winter) — the old schedule. Applied automatically to every data folder except `historical_4h/`, which is read exactly as before (verified: rebuilt features match the existing cache).
- **Volume** is ~34× IEX's (AA median). Prices differ ~0.6% from dividend re-adjustment (a constant scale per symbol; returns unaffected).
- **Feature cache** is now keyed by data folder: new data caches to `..._combined_historical_4h_2026_rth`.

New baseline — current champion (+1.0% / −0.8% labels, frozen params), 300 random symbols, bars ≥ $10, 592,940 samples, 2022-02 → 2026-11:

| | Old data (IEX, → 2024-11) | New data (SIP, → 2026-11) |
|---|---|---|
| Walk-forward ROC-AUC | 0.539 (8 folds) | 0.541 (16 folds) |
| Top-5 hit-rate lift | +4.0 pts (7/8) | +4.3 pts (15/16) |
| Top-5 return edge vs all names | +0.016 pts (5/8) | **+0.076 pts (12/15 full folds)**; +0.082 incl. the 13-day stub |

By period: 2023–24 folds +0.046 pts; 2025–26 folds ≈ +0.10 pts (7/8 positive). **New baseline for every Step 5 change: top-5 return edge +0.076 pts over 15 full folds.** Caveats: the edge is relative — absolute top-5 return is only +0.072%/trade, and negative in the Aug–Nov 2026 selloff (−0.06% vs −0.10% all names); the simulation fills stops exactly at −2% (no gap-through) and picks top-5 per bar rather than per run; no volatility-only control on this data yet; symbol set differs from the old 395. Results: `models/walk_forward_results/walk_forward_20261124_190714.*`.

Open items before anything trained on this data goes live: (1) live bars come from IEX (`alpaca_trading.py` `get_historical_data`, `feed="iex"`) — volume features would see ~1/30th of training volume; (2) apply `regular_hours_only()` in live inference too. Keep `pycatch22` at 0.4.x: 1.0 returns the 22 features in a different order.

**Live data alignment (2026-12-01).** Resolves both open items above. `ml_trader.fetch_recent_data` now picks the feed from the BUY model's `data_dir` (saved by `binary_search.py` / `binary_trainer.py`): models without one, or trained on `historical_4h`, get IEX bars, unfiltered, unchanged from before; models trained on any newer folder get SIP bars passed through `regular_hours_only()`. SIP requests end 16 min ago (free-plan limit). All live bars are now `adjustment="all"`, matching both training sets (live was raw before). The training scripts also apply the regular-hours filter to non-legacy folders, matching `walk_forward.py`. Verified: current champion → IEX; live SIP fetch works (SPY 20:00 bar ~51× IEX volume; 00:00 after-hours bar removed by the filter). **Before a new-data BUY model goes live:** retrain the SELL model on the same data; it scores the same bars.

**Volatility controls (2026-12-02).** `walk_forward.py` now reports three controls on the same bars as the model's top-5, each measured as edge vs all names: (1) **vol-only**, top-5 by highest trailing 30-bar realized volatility; (2) **low-vol**, top-5 by lowest; (3) **model within calmer half**, the model's top-5 drawn only from names at or below that bar's median volatility. Volatility comes from `trailing_vol()` (moved here from `walk_forward_regression.py`; regular-hours filtered on new data; uses bars up to the decision bar only). Same settings as the Step 4 baseline; model numbers reproduced exactly. Resolves the "no volatility-only control on this data yet" caveat above.

| Top-5 picked by (15 full folds) | Mean edge | Folds 0–9 (2023-02 → 2025-08) | Folds 10–14 (2025-08 → 2026-11) | Positive folds |
|---|---|---|---|---|
| Model | +0.076 pts | +0.050 | +0.127 | 12/15 |
| Highest vol | −0.43 pts | | | 0/15 |
| Lowest vol | **+0.153 pts** | +0.216 | +0.027 | 12/15 |
| Model within calmer half | +0.094 pts | +0.084 | +0.112 | 13/15 |

Findings: under the live bracket the most volatile names are the worst picks, so the model's edge is not a volatility tilt (it beats vol-only in 16/16 folds). But simply buying the calmest names beats the model on average (model wins only 5/16 folds, all from 2025-08 on), and restricting the model to the calmer half lands in between — steadier, but below the low-vol rule. The two signals trade places over time (low-vol dominant 2023–25, the model recently; only five recent folds, so not established), which a fixed filter can't capture. Simulation still assumes stops fill at −2% exactly; calm names gap less, so live would likely favour low-vol further. **Consequences for Step 5:** changes must beat the low-vol rule (+0.153), not only +0.076; the first feature group is trailing volatility and per-bar volatility rank, so the model can learn how much weight calmness deserves; market-context features then target *when* calm names vs the model's picks work. Results: `models/walk_forward_results/walk_forward_20261202_131700.*` (vol-only), `_140538.*` (+ low-vol), `_152842.*` (+ calmer half).

**Step 5 — refreshed baseline and first features (2026-12-28).** Data re-downloaded through 2026-12-24 into `saved_data/historical_4h_202612/` (1,079 stocks) and `saved_data/market_context_202612/`; `regular_hours_only()` drops the overnight bars that began 2026-12-06. The "stocks" still held 57 funds and 2 preferreds/notes that the name filter misses (e.g. AGGY, VBF, EMLP), about 60% of the low-vol rule's picks. They are listed in `data_collection/non_stocks.py`, and `walk_forward.py --exclude-funds` drops them after sampling (300 → 287 symbols).

`walk_forward.py --features vol-rank` adds two columns: each name's trailing-vol percentile on the bar, and log(vol / bar median). The stock's own 30-bar volatility was already a feature. `--features noise` adds two random columns instead, as a placebo.

| 15 full folds, top-5 edge | Mean | Folds 0–9 | Folds 10–14 | Positive folds |
|---|---|---|---|---|
| Model, funds included | +0.099 pts | +0.095 | +0.107 | 13/15 |
| **Model, funds excluded (reference)** | **+0.081 pts** | +0.072 | +0.101 | 12/15 |
| + vol rank | +0.069 pts | +0.068 | +0.070 | 15/15 |
| + noise (placebo) | +0.117 pts | +0.109 | +0.133 | 15/15 |
| Low-vol rule, funds excluded | +0.141 pts | +0.162 | +0.100 | 13/15 |

Findings: vol rank adds nothing measurable (−0.013 vs reference, std error 0.026). Random columns "gained" +0.036 (std error 0.025), so **a single run can't tell a gain of a few hundredths of a point from luck**, and earlier comparisons of that size (e.g. +0.076 → +0.099 after the refresh) shouldn't be read as progress. Every version still beats the average name; none beats the low-vol rule. Results: `models/walk_forward_results/walk_forward_20261227_233520.*` (funds included), `walk_forward_20261228_000629.*` (reference), `_091456.*` (vol rank), `_093158.*` (noise).

**Steadier yardstick (2026-12-28).** `walk_forward.py --ensemble 5` trains five models per fold (different seeds, random 80% of rows and columns per tree). Two ways to read it, over 15 full folds:

| | Reference | + noise (placebo) | Gap |
|---|---|---|---|
| Top-5 edge of the averaged scores | +0.073 pts | +0.094 pts | +0.022 |
| **Average of the five models' own edges** | **+0.076 pts** | **+0.075 pts** | **−0.001** |

Picking from the averaged scores still moves by ~0.02 on noise. The average of the five separate edges barely moves, since it rests on five sets of picks instead of one. **Compare Step 5 features on the average of the five edges; reference +0.076 pts.** The models vary by ~0.019 each, so a gap needs to be about 0.03 to be more than seed luck. (This measure was chosen after seeing both runs; future placebos should keep checking it.) Neither version beats the low-vol rule (+0.141). Results: `walk_forward_20261228_125301.*` (reference), `_141526.*` (noise).

**Market features: no gain (2026-12-28).** `--features market` adds SPY 30-bar vol, SPY 30-bar return, SPY vs its 130-bar average and VIXY 10-bar return. Over 15 full folds the average of the five models' edges is +0.079 pts (14/15 folds) vs +0.076 reference and +0.075 noise. Results: `walk_forward_20261228_153141.*`.

**Portfolio simulation of the calm rule (2026-12-28).** `ml/portfolio_sim.py` replays one $20,000 account under the live limits (two scans a day, 5 buys per scan, 20 slots of $1,000, 7-day cooldown, −2%/+2.5% bracket, 12-bar max hold, gap-through stops). 2023-02 → 2026-12-24, 3 bps cost per side, names ≥ $10 and ≥ $100M/day (~207 per scan):

| | Per year on $20,000 (not compounded) |
|---|---|
| SPY, bought once and held | +23% |
| 5 calmest per scan | +5.8% |
| Random picks (8 runs) | +2.6% (−1.3 to +5.0) |
| 5 calmest, selling at any scan showing +0.5% (what the live SELL model does in practice) | −2.6% |
| 5 calmest at 10 bps per side | −2.1% |
| 5 calmest from the 12 most-traded names (the size of the live list) | −1.1% |

Findings: the per-bar edge does not survive as a strategy. After allowing for its market exposure (beta 0.27), the calm rule earns ~1%/yr, not distinguishable from zero. The live list is only ~12 names per scan after the price/liquidity/fund filters (Sept–Dec 2026), and about 28% of its entries are in the training data, so walk-forward top-5-of-287 results don't describe live picking. Limits: bars include some extended-hours trading; the universe is the training list, not the live screener.

**Portfolio simulation of the model (2026-12-28).** Three seeds trained on the 433 names that were liquid on 20+ days (`walk_forward_20261228_172857.*`; that eligibility uses the whole period, but daily tradability uses only the prior day). Same account and limits as above, to 2026-12-18, 3 bps per side, average per year on $20,000, not compounded:

| Exit rules | Model (2–3 runs) | Calm | Random (3–12 runs) |
|---|---|---|---|
| Live bracket −2% / +2.5% | +3.9% (+1.9 to +5.9) | +5.3% | +2.6% (−0.2 to +7.1) |
| Live bracket, plus selling at +0.5% as the live SELL model does | −1.6% | −2.6%* | about −4%* |
| Wider bracket −5% / +6.25% | +9.3% | +7.1% | +10.2% |
| No bracket, sell after 12 bars (~1 week) | +7.2% | +6.1% | +13.4% |

*From the earlier runs through 2026-12-24.

Findings: (1) the model's result sits inside the range of random picks, so it doesn't meet Step 7. (2) Selling at +0.5% hurts all three pickers. (3) The tight bracket holds back random picks most; wider exits earn more, mainly by staying in a rising market. After market exposure, no combination has a return distinguishable from zero, and SPY held earned about +23%. The exit comparison is exploratory: few runs, one market period.

### Completed — Full Search Evaluation (2026-07-12 → 2026-07-25)

The 2026-07-09 quick-search retrain (tighter take_profit, targeting a rarer BUY label) produced a champion that looked like a coin toss: precision pinned at exactly the 50% floor, recall down to 15.6%, and — once ROC-AUC/PR-AUC were checked — an ROC-AUC of only 0.574. Diagnosis (above) shows this is partly a search-methodology artifact (champion selection always parks at the precision floor) and partly a real finding (weak separability at this label rarity/timeframe with the current feature set; the intended 5–10% label rate wasn't hit either).

Before making any changes to labeling, features, or the live model, a **full (non-quick) grid search** is running on the Windows PC to get a broader, more reliable picture:
1. Confirm whether *any* combination in the wider search space clears a meaningfully-above-random ROC-AUC (not just the floor-chasing precision number).
2. Check whether label rates across the grid ever land in the intended 5–10% range, and if so, whether recall/ROC-AUC hold up there.
3. Use the TP/FP counts (now logged) to discard any "champion" resting on a handful of samples.

**Decision pending these results.** Likely branches depending on outcome:
- If ROC-AUC stays near 0.5 everywhere → the current technical-indicator/catch22 feature set may not carry enough signal for this labeling task; consider market-context features (Phase 7) or reconsidering the take_profit/horizon target before more grid searches.
- If some combination shows real separability → retrain the live champion on that combination and paper-trade to validate, same as prior cycles.

**2026-07-18 update:** The first full-search run on the Windows PC landed a random_forest champion whose pickle was ~732MB — roughly 300x the size of every prior committed champion (all under 25MB) — because `define_search_space()` included `max_depth: None` (unbounded) and the full search runs on far more data than the quick search's `--max-files 200` cap. Unbounded trees on that much data produce an explosion of leaf nodes, both bloating the pickle and very likely overfitting (consistent with the overfitting concern already raised above). Fixed by capping `max_depth` to `[5, 10, 15]` in `define_search_space()` (`ml/binary_search.py`). The oversized pickle is discarded; re-running the full search on the PC with the bounded space is the next step.

**2026-07-25 update — decision reached:** The bounded-`max_depth` full search (2,016 combos, `binary_search_20260718_155350.csv`) resolves the pending question from 2026-07-12:
- **No combination shows real separability.** ROC-AUC ranges from 0.545 to 0.614 across the entire grid (mean 0.570); restricting to statistically robust rows (TP+FP ≥ 30, 1,523 of 2,016 combos) the ceiling is 0.611. This is essentially flat — the earlier 0.574 "coin toss" result was not a quick-search fluke.
- **The 5–10% target label rate is never hit with a reliable sample.** Zero robust-sample combos land in that range; the highest-AUC robust combos sit at 21–29% `buy_pct`.
- **New champion** (deployed to `champion_buy.pkl`): XGBoost, window=30, horizon=12, take_profit=1.0%, stop_loss=0.8%, max_depth=10, threshold=0.814, precision=50.0% (pinned to the floor, as expected), recall=22.1%, ROC-AUC=0.567, on a large reliable sample (TP=11,523, FP=11,519).
- **Per the branch defined above, this triggers path 1**: the current technical-indicator/catch22 feature set does not carry enough signal for this labeling task at any take_profit/horizon/stop_loss combination tried. Next step is Phase 7 (market-context features) or reconsidering the take_profit/horizon target — not further grid searches over the same feature set.

### Completed — BUY Model Precision Retraining (2026-06-07)

Triggered by 3-week paper trade analysis (May 12 – June 1, 2026): 80 closed trades, 40% win rate, -$401.93 net P&L, profit factor 0.70. Full report: `reports/2026-06-05_performance_report.md`.

Changes made to `ml/binary_search.py`:
- `find_optimal_threshold()` now maximizes F-beta (β=0.5) instead of recall
- Champion ranking changed from `score = recall` to `score = F-beta(β=0.5)`
- `min_precision` floor raised from `[0.35, 0.40]` to `[0.50, 0.55]`
- Print summary updated to sort by F-beta (β=0.5) as primary objective

**New champion:** XGBoost, window=30, horizon=12, take_profit=1.0%, stop_loss=0.8%, threshold=0.777, precision=50.0%, recall=49.2%, F1=0.496. Deployed to `models/binary_search_results/champion_buy.pkl` — live from Monday 2026-06-09.

### Completed — Retrain Models on Fresh Data (2026-05-29/30)
Both models retrained on 481 symbols covering 2023-01-01 to 2026-05-28 using `--quick --max-files 200`.

**BUY champion (2026-05-29, superseded):** RF, window=21, horizon=6, TP=0.8%, SL=0.5%, threshold=0.004, precision=38.2%, recall=100%, F1=0.553
**SELL champion (2026-05-30):** RF, window=20, horizon=5, sell_thresh=0.5%, threshold=0.597, precision=41.3%, recall=99.9%, F1=0.585

### Short-term — Phase 6 Completion
1. Deploy new precision-weighted BUY champion when retraining completes
2. Paper trade with new model to validate improved win rate
3. Implement one-lot-per-symbol guard (max hold period done 2026-07-25 — see checklist)
4. Build a simple backtesting framework against existing parquet files

### Medium-term — Phase 7 Refinement
1. Add market context features (SPY trend, VIX level, sector ETF performance)
2. Implement walk-forward validation to check for overfitting over time
3. Ensemble multiple BUY champion models
4. Add MACD and Bollinger Bands to the feature set
5. **Replace SELL ML model with a trailing stop** (simpler, no retraining needed) — was a suspicion, now evidence-backed: the 2026-07-25/26 full SELL grid search (1,152 combos) found zero combinations with genuine separability (ROC-AUC 0.521–0.566, mean 0.545), matching the BUY full search's weak-separability conclusion. The current feature set doesn't support a usable ML SELL signal.

   **Design decided (2026-07-27), implementation deferred — review at a later date:**
   - **Keep the fixed +2.5% TP ceiling as-is.** The trailing stop replaces the ML SELL signal only; it isn't a bigger overhaul of the exit shape.
   - **Activation:** fixed SL (-2.0%) continues to protect from entry to breakeven, same as today. Once unrealized P&L crosses `MIN_SELL_PNL_PCT` (+0.5%), switch from the fixed SL to a trailing stop instead of consulting the ML SELL model. Reuses the existing gate constant — no new activation logic needed.
   - **Order mechanism: native Alpaca `trailing_stop` order** (`trail_percent`), not app-level polling logic. Rationale: the current SELL pass only evaluates held positions when the bot runs (twice/day at best — see the "are held stocks evaluated every cycle" discussion, 2026-07-25); a native trailing stop runs exchange-side continuously, closing that gap. This was the part flagged as least certain and needs verification before implementing:
     - Alpaca's `submit_order` takes `trail_price`/`trail_percent` as a **standalone order type**, not a bracket leg alongside `take_profit`/`stop_loss` dicts (which is what `place_bracket_order()` in `alpaca_trading.py` uses today). Need to work out the correct order structure to keep the TP ceiling *and* a native trailing stop live simultaneously (e.g., a bracket at entry that later gets replaced/re-submitted once the +0.5% activation threshold is crossed, vs. some other Alpaca-supported combination) before writing code.
   - **Trail distance: ~1.0–1.5%** (tighter than the 2.0% SL since it's protecting an already-banked gain, not absorbing entry risk; wide enough to survive normal 4h-bar noise, per the same reasoning that widened SL/TP 2026-06-25). Not yet validated against historical 4h bar data — do that before committing to a number, the same way the grid search runtime was timed before launching.
   - **ML SELL model: stays loaded, kept out of the trading decision.** `BinarySellPredictor` continues running and its predictions keep getting logged to `signals.csv` (useful as a baseline for comparison if a future feature set — e.g., Phase 7 market-context features — is tried), but `should_sell()` no longer drives `execute_trade()`.

   **RESOLVED 2026-09-01 — do not implement. The gated ML SELL stays as-is.** Bar-level backtest of all 87 BUYs since 2026-06-26 (4h bars fetched from Alpaca, exit policies replayed forward from each entry; baseline sim −$1,390 vs −$1,403 actual on the 77 closed trades, ~1% fidelity):

   | Policy | Net (77 trades) | Win % | vs current |
   |---|---|---|---|
   | **Current (gated ML SELL @ +0.5%)** | **−$1,390** | 39% | — |
   | Gate → +1.0% / +1.5% | −$1,386 / −$1,429 | 35% / 32% | wash / −$39 |
   | Remove ML SELL entirely | −$1,441 | 29% | −$51 |
   | Native trailing stop, 1.0%–2.5% off HWM | −$1,537 to −$1,593 | 14–30% | **−$147 to −$203** |
   | Trailing stop + keep ML SELL | −$1,563 | 23% | −$173 |

   Every alternative loses money vs the status quo. The trailing stop does cut the stop-loss column (−$1,985 → −$1,701) but **destroys the take-profit contribution** (13 TP hits / +$413 collapse to 1–5 / +$26–170): once the trail activates at +0.5%, a 1–2.5% pullback stops the trade out well before the +2.5% TP. Lost TP upside > stop savings, at every trail width. Raising `MIN_SELL_PNL_PCT` just trades small ML winners for a near-equal mix of bigger TP wins and more stop-outs. TP-ceiling sweep (2.0%–5.0%) is flat within ~$75. The gated ML SELL is quietly net-positive (~+$51 over removing it) and is the best exit policy tested. Full backtest results in the 2026-09-01 memory entry; the ~60% stop-out rate that drives the loss is an entry-quality problem (Phase 7 market-context features), not an exit problem.

### Long-term — Production
1. Paper trade for 1+ months with consistent positive P&L before going live
2. Switch to live trading with small position sizes
3. Schedule model retraining monthly as new data accumulates

