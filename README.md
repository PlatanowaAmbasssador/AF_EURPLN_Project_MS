# Logistic Regression Trading Strategy for EUR/PLN

A machine learning-based algorithmic trading strategy that uses Logistic Regression to predict short-term price movements in EUR/PLN currency pair, leveraging cross-currency signals from EUR/USD.

## Strategy Description

### Approach

The strategy employs a **3-class Logistic Regression classifier** to generate trading signals:
- **Long (+1)**: Predicted upward movement exceeds threshold
- **Flat (0)**: No significant predicted movement
- **Short (-1)**: Predicted downward movement exceeds threshold

### Feature Engineering

Features are derived from both EUR/PLN and EUR/USD price data:

| Category | Features |
|----------|----------|
| Returns | Log returns (1, 3, 5 periods) |
| Volatility | Rolling standard deviation |
| Momentum | RSI (7, 14, 21 periods) with diffs and ratios |
| Trend | SMA differentials |
| Cross-Currency | Beta, residual, residual z-score from EUR/USD regression |
| Volatility | ATR (Average True Range) |

### Walk-Forward Optimization

The strategy uses rolling walk-forward optimization to avoid look-ahead bias:

```
[======= Train (300 bars) =======][=== Val (150 bars) ===][= Test (75 bars) =]
                                  [======= Train =======][=== Val ===][= Test =]
                                                         [=== Train ===][= Val =][= Test =]
```

- **Training Window**: 300 bars (75 hours)
- **Validation Window**: 150 bars (37.5 hours)  
- **Testing Window**: 75 bars (18.75 hours)
- **Step Size**: 75 bars

### Hyperparameter Search

The optimization explores:

**Feature Subsets** (5 progressive, domain-driven groups):
| Subset | Features |
|--------|----------|
| A_returns_only | usd_ret_1, usd_ret_3, usd_ret_5, pln_ret_1 |
| B_returns_volatility | A + usd_vol, pln_vol |
| C_returns_vol_spread | B + beta, residual, residual_zscore |
| D_returns_vol_spread_sma | C + usd_sma_diff, pln_sma_diff, pln_atr |
| E_all_with_rsi | D + usd_rsi_14, pln_rsi_14 |

**Other Parameters:**
- **Target Thresholds**: 0.00005, 0.0001, 0.0002
- **Regularization**: L1, L2, ElasticNet
- **C Values**: 0.01, 0.1, 1.0, 10.0
- **L1 Ratios** (ElasticNet): 0.3, 0.5, 0.7

Total: **300 combinations per fold**

### Trading Constraints

- Trading only during allowed market hours
- Forced position close at end of trading sessions
- Transaction costs: **0.008%** per trade

---

## Out-of-Sample Performance Results

### In-Sample/Out-of-Sample (IS/OOS) Test Period

| Metric | Strategy | Buy & Hold |
|--------|----------|------------|
| **Initial Capital** | $100,000 | $100,000 |
| **Total Return (Net)** | -0.79% | +0.35% |
| **Sharpe Ratio** | -16.29 | 5.65 |
| **Win Rate** | 46.38% | - |
| **Total Trades** | 69 | 1 |

### Out-of-Time (OOT) Test Period

| Metric | Strategy | Buy & Hold |
|--------|----------|------------|
| **Initial Capital** | $100,000 | $100,000 |
| **Total Return (Net)** | -0.69% | -0.21% |
| **Sharpe Ratio** | -14.21 | -4.15 |
| **Win Rate** | 39.06% | - |
| **Total Trades** | 64 | 1 |

---

## Project Structure

```
Project/
├── 01_Get_Data.ipynb          # Data collection notebook
├── 02_Main_Strategy_KKK.ipynb # Main strategy notebook
├── Functions.py               # Helper functions and strategy logic
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── Inputs/
    ├── eurpln_prices.csv      # EUR/PLN price data
    └── eurusd_prices.csv      # EUR/USD price data
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the notebooks in order:
   - `01_Get_Data.ipynb` - Fetch and prepare data
   - `02_Main_Strategy_KKK.ipynb` - Run the strategy

## Key Functions

### `Functions.py`

| Function | Description |
|----------|-------------|
| `build_features(df)` | Create technical indicators from price data |
| `build_target(df, threshold)` | Generate 3-class target variable |
| `walk_forward_split(...)` | Generate train/val/test splits |
| `train_and_evaluate_model(...)` | Train and evaluate a single hyperparameter combination |
| `run_walk_forward_optimization(...)` | Run complete walk-forward optimization |
| `plot_strategy_performance(...)` | Visualize equity curves and metrics |

## Configuration

Key parameters can be adjusted in the notebook:

```python
# Walk-forward windows
TRAINING_BARS = 300
VALIDATION_BARS = 150
TESTING_BARS = 75
STEP_SIZE = 75

# Transaction costs
TRANSACTION_COST = 0.00008  # 0.008%

# Feature subsets (5 predefined groups)
FEATURE_SUBSETS = {
    'A_returns_only': [...],
    'B_returns_volatility': [...],
    ...
}
```

## Dependencies

- Python 3.9+
- pandas, numpy, scipy
- scikit-learn
- vectorbt
- plotly

## Author

Kamil Kashif - Masters in Data Science in Business Analytics  
Applied Finance - Algorithmic Trading Project

## License

This project is for academic purposes.
The coding was mostly done with AI, however, all the idea was mine solely.

