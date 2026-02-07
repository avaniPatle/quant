"""
Project 1: Market Data Analysis
================================
Statistical analysis of equity returns: distribution properties, correlation
structures, and hypothesis testing on synthetic market data.
"""

import numpy as np
import pandas as pd
from scipy import stats


def generate_market_data(tickers, n_days=1000, seed=42):
    """Generate synthetic daily price data with realistic properties.

    Uses a correlated GBM model with fat-tailed innovations to produce
    price paths that exhibit volatility clustering and cross-asset correlation.
    """
    np.random.seed(seed)
    n_assets = len(tickers)

    # Realistic annual parameters
    annual_returns = np.array([0.08, 0.10, 0.12, 0.06, 0.09])[:n_assets]
    annual_vols = np.array([0.20, 0.25, 0.18, 0.15, 0.30])[:n_assets]

    # Correlation matrix
    base_corr = np.array([
        [1.00, 0.65, 0.50, 0.30, 0.70],
        [0.65, 1.00, 0.55, 0.25, 0.75],
        [0.50, 0.55, 1.00, 0.40, 0.45],
        [0.30, 0.25, 0.40, 1.00, 0.20],
        [0.70, 0.75, 0.45, 0.20, 1.00],
    ])[:n_assets, :n_assets]

    daily_returns_mu = annual_returns / 252
    daily_vols = annual_vols / np.sqrt(252)

    cov_matrix = np.outer(daily_vols, daily_vols) * base_corr
    L = np.linalg.cholesky(cov_matrix)

    # Use t-distribution innovations for fat tails (df=5)
    raw = stats.t.rvs(df=5, size=(n_days, n_assets))
    # Scale t-distributed samples to have unit variance
    raw = raw / np.sqrt(5 / 3)
    correlated = raw @ L.T + daily_returns_mu

    prices = 100 * np.exp(np.cumsum(correlated, axis=0))
    dates = pd.bdate_range(start="2020-01-02", periods=n_days)

    return pd.DataFrame(prices, index=dates, columns=tickers)


def compute_returns(prices):
    """Compute log returns from price series."""
    return np.log(prices / prices.shift(1)).dropna()


def return_statistics(returns):
    """Compute descriptive statistics for each asset's return series."""
    stats_dict = {}
    for col in returns.columns:
        r = returns[col]
        stats_dict[col] = {
            "mean_annual": r.mean() * 252,
            "vol_annual": r.std() * np.sqrt(252),
            "skewness": r.skew(),
            "kurtosis": r.kurtosis(),  # excess kurtosis
            "min": r.min(),
            "max": r.max(),
            "sharpe": (r.mean() * 252) / (r.std() * np.sqrt(252)),
        }
    return pd.DataFrame(stats_dict).T


def test_normality(returns):
    """Run Jarque-Bera normality test on each return series.

    Under the null hypothesis, returns are normally distributed.
    A low p-value indicates significant departure from normality.
    """
    results = {}
    for col in returns.columns:
        jb_stat, jb_pval = stats.jarque_bera(returns[col])
        _, sw_pval = stats.shapiro(returns[col][:500])  # Shapiro limited to 5000
        results[col] = {
            "jarque_bera_stat": jb_stat,
            "jarque_bera_pval": jb_pval,
            "shapiro_wilk_pval": sw_pval,
            "is_normal_jb_5pct": jb_pval > 0.05,
            "is_normal_sw_5pct": sw_pval > 0.05,
        }
    return pd.DataFrame(results).T


def rolling_correlation(returns, window=60):
    """Compute rolling pairwise correlation matrix over a given window."""
    pairs = []
    cols = returns.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            roll_corr = returns[cols[i]].rolling(window).corr(returns[cols[j]])
            pairs.append(
                pd.DataFrame(
                    {
                        "pair": f"{cols[i]}-{cols[j]}",
                        "date": returns.index,
                        "correlation": roll_corr.values,
                    }
                )
            )
    return pd.concat(pairs, ignore_index=True).dropna()


def correlation_stability(returns, window=60):
    """Measure how stable correlations are over time."""
    roll_df = rolling_correlation(returns, window)
    summary = roll_df.groupby("pair")["correlation"].agg(
        ["mean", "std", "min", "max"]
    )
    summary["range"] = summary["max"] - summary["min"]
    return summary


def detect_regime_changes(returns, vol_window=20, threshold=1.5):
    """Simple regime detection based on realized volatility.

    Labels periods where rolling volatility exceeds threshold * long-term
    average as 'high_vol' regimes.
    """
    portfolio_returns = returns.mean(axis=1)
    rolling_vol = portfolio_returns.rolling(vol_window).std() * np.sqrt(252)
    long_term_vol = portfolio_returns.std() * np.sqrt(252)

    regimes = pd.Series("normal", index=returns.index)
    regimes[rolling_vol > threshold * long_term_vol] = "high_vol"
    regimes[rolling_vol < long_term_vol / threshold] = "low_vol"

    return pd.DataFrame(
        {"rolling_vol": rolling_vol, "regime": regimes, "threshold": long_term_vol}
    )


def main():
    tickers = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
    print("=" * 70)
    print("PROJECT 1: MARKET DATA ANALYSIS")
    print("=" * 70)

    # Generate data
    print("\n1. Generating synthetic market data...")
    prices = generate_market_data(tickers)
    returns = compute_returns(prices)
    print(f"   Period: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"   Assets: {', '.join(tickers)}")
    print(f"   Observations: {len(returns)}")

    # Descriptive statistics
    print("\n2. Return Statistics (annualized):")
    print("-" * 70)
    desc = return_statistics(returns)
    print(desc.to_string(float_format=lambda x: f"{x:.4f}"))

    # Normality tests
    print("\n3. Normality Tests:")
    print("-" * 70)
    norm = test_normality(returns)
    print(norm.to_string())
    normal_count = norm["is_normal_jb_5pct"].sum()
    print(f"\n   {normal_count}/{len(tickers)} assets pass Jarque-Bera "
          f"normality test at 5% level")
    if normal_count < len(tickers):
        print("   -> Returns exhibit fat tails, consistent with real market data")

    # Correlation analysis
    print("\n4. Correlation Matrix:")
    print("-" * 70)
    corr = returns.corr()
    print(corr.to_string(float_format=lambda x: f"{x:.3f}"))

    # Correlation stability
    print("\n5. Correlation Stability (60-day rolling window):")
    print("-" * 70)
    stability = correlation_stability(returns)
    print(stability.to_string(float_format=lambda x: f"{x:.3f}"))

    # Regime detection
    print("\n6. Volatility Regime Analysis:")
    print("-" * 70)
    regimes = detect_regime_changes(returns)
    regime_counts = regimes["regime"].value_counts()
    for regime, count in regime_counts.items():
        pct = count / len(regimes) * 100
        print(f"   {regime:10s}: {count:4d} days ({pct:.1f}%)")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
