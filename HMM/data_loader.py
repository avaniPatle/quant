"""
data_loader.py
──────────────
Fetches BTC-USD hourly OHLCV data via yfinance and computes the three
features used to train the Hidden Markov Model.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import yfinance as yf


# ─────────────────────────────────────────────────────────────────────────────
# Raw data
# ─────────────────────────────────────────────────────────────────────────────

def load_btc_data(interval: str = "1h") -> pd.DataFrame:
    """
    Download BTC-USD OHLCV data for the last *days* days at *interval* cadence.

    Uses period= instead of start/end so Yahoo Finance's server-side 730-day
    rolling window limit for hourly data is respected regardless of the local
    system clock.

    Returns
    -------
    pd.DataFrame  with columns: Open, High, Low, Close, Volume
                  index: timezone-naive DatetimeIndex (UTC)
    """
    ticker = "BTC-USD"
    # "2y" ≈ 730 days and is a valid Yahoo Finance period token.
    # Using Ticker.history() + a relative period lets Yahoo's server
    # determine the date range, avoiding local system-clock conflicts.
    period = "2y"

    print(f"[data_loader] Fetching {ticker} {interval} data (period={period}) …")

    tkr = yf.Ticker(ticker)
    df  = tkr.history(period=period, interval=interval, auto_adjust=True)

    if df.empty:
        raise ValueError(f"yfinance returned empty data for {ticker}")

    # Flatten MultiIndex columns (present in some yfinance versions)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalise column names
    df.columns = [str(c).strip() for c in df.columns]

    # Remove timezone so plotly + pandas play nicely
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df.sort_index(inplace=True)
    df.dropna(inplace=True)

    print(f"[data_loader] Loaded {len(df):,} rows.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# HMM feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the three features fed into the Gaussian HMM:

      1. returns           – 1-period % change of Close
      2. range             – (High − Low) / Close  (normalised bar range)
      3. volume_volatility – rolling std(Volume) / rolling mean(Volume)

    Rows with NaN (from rolling windows) are dropped.
    """
    df = df.copy()
    vol_window = 20

    df["returns"] = df["Close"].pct_change()
    df["range"]   = (df["High"] - df["Low"]) / df["Close"]

    vol_mean = df["Volume"].rolling(vol_window).mean()
    vol_std  = df["Volume"].rolling(vol_window).std()
    df["volume_volatility"] = vol_std / (vol_mean + 1e-10)

    df.dropna(inplace=True)
    return df
