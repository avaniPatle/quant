"""
backtester.py
─────────────
Contains:
  • Technical indicator helpers (_rsi, _adx, _macd)
  • compute_indicators()    – adds all 8 strategy signals to the DataFrame
  • get_current_conditions() – human-readable condition dict for the dashboard
  • HMMRegimeDetector        – wraps hmmlearn GaussianHMM (7 states)
  • run_backtest()           – full simulation with leverage + cooldown
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
# Technical indicator helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta     = prices.diff()
    gain      = delta.clip(lower=0)
    loss      = -delta.clip(upper=0)
    avg_gain  = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss  = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs        = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low,
         (high - prev_close).abs(),
         (low  - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    up   = high.diff()
    down = -low.diff()
    dm_plus  = up.where((up > down)   & (up > 0),   0.0)
    dm_minus = down.where((down > up) & (down > 0), 0.0)

    atr      = tr.ewm(alpha=1 / period, min_periods=period).mean()
    di_plus  = 100 * dm_plus.ewm( alpha=1/period, min_periods=period).mean() / (atr + 1e-10)
    di_minus = 100 * dm_minus.ewm(alpha=1/period, min_periods=period).mean() / (atr + 1e-10)

    dx  = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-10)
    adx = dx.ewm(alpha=1 / period, min_periods=period).mean()
    return adx


def _macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple:
    ema_fast    = prices.ewm(span=fast,   min_periods=fast).mean()
    ema_slow    = prices.ewm(span=slow,   min_periods=slow).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, min_periods=signal).mean()
    return macd_line, signal_line


# ─────────────────────────────────────────────────────────────────────────────
# Indicator computation (vectorised)
# ─────────────────────────────────────────────────────────────────────────────

CONDITION_COLS = [
    "cond_rsi", "cond_momentum", "cond_vol", "cond_volume",
    "cond_adx", "cond_ema50",    "cond_ema200", "cond_macd",
]

CONDITION_LABELS = {
    "cond_rsi":      "RSI < 90",
    "cond_momentum": "Momentum > 1%",
    "cond_vol":      "Volatility < 6%",
    "cond_volume":   "Volume > SMA 20",
    "cond_adx":      "ADX > 25",
    "cond_ema50":    "Price > EMA 50",
    "cond_ema200":   "Price > EMA 200",
    "cond_macd":     "MACD > Signal",
}


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append all 8 strategy indicators and a 'votes' column to *df*.
    Rows where any indicator is NaN (look-back warmup) are dropped.
    """
    df = df.copy()

    # Raw indicators
    df["rsi"]        = _rsi(df["Close"])
    df["momentum"]   = df["Close"].pct_change(14) * 100          # 14-bar % move
    # Daily volatility for hourly bars: rolling-24-period std × √24
    df["volatility"] = df["returns"].rolling(24).std() * np.sqrt(24) * 100
    df["vol_sma20"]  = df["Volume"].rolling(20).mean()
    df["adx"]        = _adx(df)
    df["ema50"]      = df["Close"].ewm(span=50,  min_periods=50).mean()
    df["ema200"]     = df["Close"].ewm(span=200, min_periods=200).mean()
    df["macd"], df["macd_signal"] = _macd(df["Close"])

    df.dropna(inplace=True)

    # Boolean conditions
    df["cond_rsi"]      = df["rsi"]       < 90
    df["cond_momentum"] = df["momentum"]  > 1.0
    df["cond_vol"]      = df["volatility"]< 6.0
    df["cond_volume"]   = df["Volume"]    > df["vol_sma20"]
    df["cond_adx"]      = df["adx"]       > 25
    df["cond_ema50"]    = df["Close"]     > df["ema50"]
    df["cond_ema200"]   = df["Close"]     > df["ema200"]
    df["cond_macd"]     = df["macd"]      > df["macd_signal"]

    df["votes"] = df[CONDITION_COLS].sum(axis=1).astype(int)

    return df


def get_current_conditions(row: pd.Series) -> dict:
    """Return human-readable {label: bool} for the latest bar."""
    return {
        CONDITION_LABELS[col]: bool(row[col])
        for col in CONDITION_COLS
    }


# ─────────────────────────────────────────────────────────────────────────────
# HMM Regime Detector
# ─────────────────────────────────────────────────────────────────────────────

class HMMRegimeDetector:
    """
    Fits a GaussianHMM with *n_components* latent states on three market
    features (returns, range, volume_volatility) and automatically labels:
      • Bull Run   → state with highest mean return
      • Bear Crash → state with lowest mean return
      • Others     → Bullish / Bearish / Neutral based on mean return sign
    """

    FEATURE_COLS = ["returns", "range", "volume_volatility"]

    def __init__(self, n_components: int = 7, n_iter: int = 500):
        self.n_components         = n_components
        self.n_iter               = n_iter
        self.model                = None          # GaussianHMM set in fit()
        self.scaler               = StandardScaler()
        self.bull_state           = None          # int
        self.bear_state           = None          # int
        self.state_labels         = {}            # {int: str}
        self.state_mean_returns   = {}            # {int: float}

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> np.ndarray:
        """
        Train on *df* (must already contain FEATURE_COLS).
        Returns the in-sample state sequence as a numpy array.
        """
        X        = df[self.FEATURE_COLS].values
        X_scaled = self.scaler.fit_transform(X)

        self.model = hmm.GaussianHMM(
            n_components   = self.n_components,
            covariance_type= "full",
            n_iter         = self.n_iter,
            random_state   = 42,
            verbose        = False,
        )
        self.model.fit(X_scaled)

        states  = self.model.predict(X_scaled)
        returns = df["returns"].values

        # Mean return per state
        for s in range(self.n_components):
            mask = states == s
            self.state_mean_returns[s] = (
                float(returns[mask].mean()) if mask.any() else 0.0
            )

        sorted_states   = sorted(self.state_mean_returns.items(), key=lambda kv: kv[1])
        self.bear_state = sorted_states[0][0]     # lowest  → Bear Crash
        self.bull_state = sorted_states[-1][0]    # highest → Bull Run

        for s, mr in self.state_mean_returns.items():
            if   s == self.bull_state:      self.state_labels[s] = "Bull Run"
            elif s == self.bear_state:      self.state_labels[s] = "Bear Crash"
            elif mr >  5e-4:                self.state_labels[s] = "Bullish"
            elif mr < -5e-4:                self.state_labels[s] = "Bearish"
            else:                           self.state_labels[s] = "Neutral"

        return states

    # ── predict ──────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler.transform(df[self.FEATURE_COLS].values)
        return self.model.predict(X_scaled)

    def is_bullish(self, state: int) -> bool:
        return int(state) == self.bull_state

    def is_bearish(self, state: int) -> bool:
        return int(state) == self.bear_state


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    df: pd.DataFrame,
    detector: HMMRegimeDetector,
    initial_capital: float = 10_000,
    leverage: float = 2.5,
    cooldown_hours: int = 48,
    min_votes: int = 7,
) -> tuple:
    """
    Simulate the strategy on *df*.

    Entry rule  : HMM state == Bull Run  AND  votes >= min_votes  AND  not in cooldown
    Exit rule   : HMM state == Bear Crash  (immediate market-order exit)
    Cooldown    : 48 h after any exit before re-entry is allowed
    Leverage    : applied linearly to PnL calculation (2.5× default)
    Capital     : cannot go below $0 (liquidation floor)

    Returns
    -------
    results : pd.DataFrame   – original df + regime, regime_label, portfolio_value
    trades  : list[dict]     – one dict per closed trade
    metrics : dict           – aggregate performance statistics
    """
    results = df.copy()
    states  = detector.predict(results)
    results["regime"]       = states
    results["regime_label"] = pd.array(states, dtype=int)
    results["regime_label"] = results["regime"].astype(int).map(detector.state_labels)

    # ── Simulation state ──────────────────────────────────────────────────────
    capital         = float(initial_capital)
    in_position     = False
    entry_price     = 0.0
    entry_time      = None
    last_exit_time  = None
    trades          = []
    portfolio_vals  = []

    for idx, row in results.iterrows():
        state    = int(row["regime"])
        is_bull  = detector.is_bullish(state)
        is_crash = detector.is_bearish(state)
        votes    = int(row["votes"])
        price    = float(row["Close"])

        # ── EXIT ─────────────────────────────────────────────────────────────
        if in_position and is_crash:
            pnl_pct    = (price - entry_price) / entry_price
            pnl_dollar = capital * pnl_pct * leverage
            capital    = max(capital + pnl_dollar, 0.0)

            trades.append({
                "entry_time"  : entry_time,
                "exit_time"   : idx,
                "entry_price" : entry_price,
                "exit_price"  : price,
                "pnl_pct"     : pnl_pct * leverage * 100,
                "pnl_dollar"  : pnl_dollar,
                "capital_after": capital,
                "exit_reason" : "Regime → Bear/Crash",
                "result"      : "Win" if pnl_dollar >= 0 else "Loss",
            })

            in_position    = False
            last_exit_time = idx
            entry_price    = 0.0
            entry_time     = None

        # ── ENTRY ─────────────────────────────────────────────────────────────
        if not in_position:
            in_cooldown = (
                last_exit_time is not None
                and (idx - last_exit_time).total_seconds() / 3600 < cooldown_hours
            )
            if is_bull and votes >= min_votes and not in_cooldown:
                in_position = True
                entry_price = price
                entry_time  = idx

        # ── MARK-TO-MARKET ────────────────────────────────────────────────────
        if in_position:
            unrealized = (price - entry_price) / entry_price * leverage
            portfolio_vals.append(max(capital * (1 + unrealized), 0.0))
        else:
            portfolio_vals.append(capital)

    results["portfolio_value"] = portfolio_vals

    # Close open position at end of data
    if in_position:
        last_price = float(results["Close"].iloc[-1])
        pnl_pct    = (last_price - entry_price) / entry_price
        pnl_dollar = capital * pnl_pct * leverage
        capital    = max(capital + pnl_dollar, 0.0)
        trades.append({
            "entry_time"  : entry_time,
            "exit_time"   : results.index[-1],
            "entry_price" : entry_price,
            "exit_price"  : last_price,
            "pnl_pct"     : pnl_pct * leverage * 100,
            "pnl_dollar"  : pnl_dollar,
            "capital_after": capital,
            "exit_reason" : "End of Data",
            "result"      : "Win" if pnl_dollar >= 0 else "Loss",
        })

    # ── Metrics ───────────────────────────────────────────────────────────────
    final_value  = float(results["portfolio_value"].iloc[-1])
    total_return = (final_value - initial_capital) / initial_capital * 100
    bh_return    = (
        (results["Close"].iloc[-1] - results["Close"].iloc[0])
        / results["Close"].iloc[0] * 100
    )
    alpha    = total_return - bh_return
    wins     = sum(1 for t in trades if t["result"] == "Win")
    win_rate = wins / len(trades) * 100 if trades else 0.0

    rolling_max  = results["portfolio_value"].cummax()
    max_drawdown = float(
        ((results["portfolio_value"] - rolling_max) / rolling_max * 100).min()
    )

    metrics = {
        "initial_capital": initial_capital,
        "final_capital"  : final_value,
        "total_return"   : total_return,
        "bh_return"      : bh_return,
        "alpha"          : alpha,
        "win_rate"       : win_rate,
        "max_drawdown"   : max_drawdown,
        "n_trades"       : len(trades),
        "n_wins"         : wins,
        "leverage"       : leverage,
    }

    return results, trades, metrics
