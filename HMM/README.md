# Regime-Based BTC Trading Bot

A professional algorithmic trading dashboard for BTC-USD built with Streamlit, Plotly, and a Hidden Markov Model regime engine.

---

## Overview

The bot detects market regimes using an unsupervised HMM and only enters long trades when the regime is bullish **and** at least 7 out of 8 technical conditions are satisfied. A hard 48-hour cooldown after every exit prevents over-trading in choppy markets.

---

## Features

- **HMM Regime Detection** — GaussianHMM with 7 latent states trained on returns, bar range, and volume volatility
- **8-Factor Voting System** — RSI, Momentum, Volatility, Volume, ADX, EMA 50, EMA 200, MACD
- **Risk Management** — 48-hour post-exit cooldown, immediate exit on Bear/Crash regime, 2.5× simulated leverage
- **Interactive Dashboard** — Candlestick chart with regime-coloured background, portfolio curve vs buy-and-hold, trade log, regime distribution pie

---

## Project Structure

```
.
├── app.py              # Streamlit dashboard (entry point)
├── backtester.py       # HMM detector, indicators, backtest engine
├── data_loader.py      # yfinance data fetch + HMM feature engineering
├── requirements.txt
└── .streamlit/
    └── config.toml     # Dark theme + server settings
```

---

## Setup

### 1. Clone / download the project

```bash
git clone <repo-url>
cd regime-trading-bot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The dashboard opens automatically at `http://localhost:8501`.

---

## Strategy Rules

| Parameter | Value |
|---|---|
| Asset | BTC-USD |
| Data interval | 1 hour |
| History | 730 days |
| HMM states | 7 |
| Entry condition | Bull Run regime + ≥ 7 / 8 signal votes |
| Exit condition | Regime flips to Bear Crash |
| Cooldown | 48 hours after any exit |
| Leverage (simulated) | 2.5× |
| Starting capital | $10,000 |

### 8 Voting Conditions

| # | Condition | Threshold |
|---|---|---|
| 1 | RSI | < 90 |
| 2 | Momentum (14-bar) | > 1% |
| 3 | Daily Volatility | < 6% |
| 4 | Volume | > 20-period SMA |
| 5 | ADX | > 25 |
| 6 | Price vs EMA 50 | Price above |
| 7 | Price vs EMA 200 | Price above |
| 8 | MACD vs Signal | MACD above |

---

## Dashboard Sections

### Current Market Status
Four cards showing the live signal (LONG / CASH), detected HMM regime, voting score, and current BTC price. An expandable panel shows pass/fail for each of the 8 conditions.

### Candlestick Chart
Interactive hourly candlestick with:
- **Regime background shading** — green shades for bullish regimes, red shades for bearish
- EMA 50 (orange) and EMA 200 (purple) overlays
- Entry (▲ teal) and exit (▼ green = win, red = loss) trade markers
- Volume subplot

### Performance Metrics
| Metric | Description |
|---|---|
| Total Return | Strategy PnL including leverage |
| Alpha | Excess return vs buy-and-hold |
| Win Rate | Percentage of profitable trades |
| Max Drawdown | Largest peak-to-trough decline |
| Final Capital | Ending portfolio value |

### Additional Panels
- Portfolio value vs buy-and-hold area chart
- HMM regime distribution pie chart with state mean returns table
- Full trade log (entry/exit time, price, PnL, exit reason)

---

## How the HMM Works

1. **Features** — Three normalised time series are computed: percentage returns, bar range `(High - Low) / Close`, and volume volatility `std(Volume) / mean(Volume)`.
2. **Training** — A `GaussianHMM` with 7 components and full covariance matrices is fitted on all available data using the EM algorithm.
3. **State labelling** — States are sorted by mean return. The state with the highest mean return is labelled **Bull Run**; the state with the lowest is labelled **Bear Crash**. Remaining states are labelled Bullish, Neutral, or Bearish based on return sign.
4. **Regime signal** — At each bar the model predicts the most likely hidden state; the strategy engine acts on the resulting label.

---

## Requirements

```
streamlit>=1.32.0
plotly>=5.18.0
yfinance>=0.2.36
hmmlearn>=0.3.2
scikit-learn>=1.4.0
pandas>=2.1.0
numpy>=1.26.0
```

---
