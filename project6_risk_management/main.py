"""
Project 6: Risk Management Framework
======================================
Value-at-Risk (parametric, historical, Monte Carlo), Expected Shortfall (CVaR),
stress testing, and VaR backtesting.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_portfolio_data(n_days=1500, seed=42):
    """Generate synthetic portfolio P&L data with fat tails and vol clustering."""
    np.random.seed(seed)

    # Simulate GARCH-like returns with t-distributed innovations
    n = n_days
    omega, alpha, beta = 0.00001, 0.08, 0.90
    sigma2 = np.zeros(n)
    returns = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
        # t-distributed innovations for fat tails
        returns[t] = np.sqrt(sigma2[t]) * (stats.t.rvs(df=5) / np.sqrt(5 / 3))

    # Convert to portfolio P&L (assume $10M portfolio)
    portfolio_value = 10_000_000
    pnl = portfolio_value * returns

    dates = pd.bdate_range(start="2019-01-02", periods=n)
    return pd.DataFrame(
        {"return": returns, "pnl": pnl, "cond_vol": np.sqrt(sigma2)},
        index=dates,
    ), portfolio_value


# ---------------------------------------------------------------------------
# VaR Methods
# ---------------------------------------------------------------------------

def parametric_var(returns, confidence=0.99, portfolio_value=1.0):
    """Parametric (variance-covariance) VaR assuming normal distribution.

    VaR = -mu + z_alpha * sigma
    """
    mu = np.mean(returns)
    sigma = np.std(returns)
    z = stats.norm.ppf(confidence)
    var_pct = -(mu - z * sigma)
    return var_pct * portfolio_value


def parametric_var_t(returns, confidence=0.99, portfolio_value=1.0):
    """Parametric VaR using fitted t-distribution (handles fat tails)."""
    # Fit t-distribution
    df, loc, scale = stats.t.fit(returns)
    t_quantile = stats.t.ppf(1 - confidence, df, loc, scale)
    var_pct = -t_quantile
    return var_pct * portfolio_value, df


def historical_var(returns, confidence=0.99, portfolio_value=1.0):
    """Historical simulation VaR.

    Uses empirical quantile of the return distribution.
    """
    var_pct = -np.percentile(returns, (1 - confidence) * 100)
    return var_pct * portfolio_value


def monte_carlo_var(
    returns, confidence=0.99, portfolio_value=1.0, n_simulations=100000, seed=42
):
    """Monte Carlo VaR using fitted distribution parameters."""
    np.random.seed(seed)
    mu = np.mean(returns)
    sigma = np.std(returns)

    simulated = np.random.normal(mu, sigma, n_simulations)
    var_pct = -np.percentile(simulated, (1 - confidence) * 100)
    return var_pct * portfolio_value


def monte_carlo_var_t(
    returns, confidence=0.99, portfolio_value=1.0, n_simulations=100000, seed=42
):
    """Monte Carlo VaR using t-distribution for fat tails."""
    np.random.seed(seed)
    df, loc, scale = stats.t.fit(returns)
    simulated = stats.t.rvs(df, loc=loc, scale=scale, size=n_simulations)
    var_pct = -np.percentile(simulated, (1 - confidence) * 100)
    return var_pct * portfolio_value


# ---------------------------------------------------------------------------
# Expected Shortfall (CVaR)
# ---------------------------------------------------------------------------

def expected_shortfall(returns, confidence=0.99, portfolio_value=1.0):
    """Expected Shortfall (CVaR) - average loss beyond VaR.

    ES = E[Loss | Loss > VaR]
    """
    cutoff = np.percentile(returns, (1 - confidence) * 100)
    tail_losses = returns[returns <= cutoff]
    es_pct = -np.mean(tail_losses)
    return es_pct * portfolio_value


def parametric_es(returns, confidence=0.99, portfolio_value=1.0):
    """Parametric Expected Shortfall assuming normality.

    ES = mu + sigma * phi(z_alpha) / (1 - alpha)
    """
    mu = np.mean(returns)
    sigma = np.std(returns)
    z_alpha = stats.norm.ppf(1 - confidence)
    # ES = -mu + sigma * pdf(z_alpha) / (1 - confidence)
    es_pct = -mu + sigma * stats.norm.pdf(z_alpha) / (1 - confidence)
    return es_pct * portfolio_value


# ---------------------------------------------------------------------------
# Stress Testing
# ---------------------------------------------------------------------------

def stress_test_scenarios(portfolio_value):
    """Define historical and hypothetical stress scenarios."""
    scenarios = {
        "2008 Financial Crisis": {"equity_shock": -0.40, "vol_spike": 3.0},
        "COVID March 2020": {"equity_shock": -0.30, "vol_spike": 4.0},
        "Flash Crash 2010": {"equity_shock": -0.09, "vol_spike": 2.5},
        "Rate Shock +200bps": {"equity_shock": -0.15, "vol_spike": 1.5},
        "Tail Event (4-sigma)": {"equity_shock": -0.04 * 4, "vol_spike": 2.0},
        "Black Swan (6-sigma)": {"equity_shock": -0.04 * 6, "vol_spike": 5.0},
    }

    results = {}
    for name, params in scenarios.items():
        loss = portfolio_value * abs(params["equity_shock"])
        loss_pct = abs(params["equity_shock"])
        results[name] = {
            "loss_pct": loss_pct,
            "loss_dollar": loss,
            "vol_multiplier": params["vol_spike"],
        }

    return pd.DataFrame(results).T


# ---------------------------------------------------------------------------
# VaR Backtesting
# ---------------------------------------------------------------------------

def var_backtest(returns, var_series, confidence=0.99):
    """Backtest VaR using rolling estimates.

    Kupiec POF (Proportion of Failures) test:
    H0: The observed violation rate equals the expected rate.
    """
    violations = returns < -var_series
    n_violations = violations.sum()
    n_obs = len(returns)
    expected_rate = 1 - confidence
    actual_rate = n_violations / n_obs

    # Kupiec likelihood ratio test
    if n_violations == 0 or n_violations == n_obs:
        lr_stat = np.nan
        lr_pval = np.nan
    else:
        p = expected_rate
        p_hat = actual_rate
        lr_stat = -2 * (
            n_violations * np.log(p / p_hat)
            + (n_obs - n_violations) * np.log((1 - p) / (1 - p_hat))
        )
        lr_pval = 1 - stats.chi2.cdf(lr_stat, df=1)

    return {
        "n_observations": n_obs,
        "n_violations": n_violations,
        "expected_rate": expected_rate,
        "actual_rate": actual_rate,
        "ratio": actual_rate / expected_rate if expected_rate > 0 else np.inf,
        "kupiec_stat": lr_stat,
        "kupiec_pval": lr_pval,
        "model_adequate": lr_pval > 0.05 if not np.isnan(lr_pval) else None,
    }


def rolling_var(returns, window=250, confidence=0.99):
    """Compute rolling VaR estimates."""
    var_values = pd.Series(index=returns.index, dtype=float)
    for i in range(window, len(returns)):
        hist = returns.iloc[i - window : i]
        var_values.iloc[i] = -np.percentile(hist, (1 - confidence) * 100)
    return var_values


def main():
    print("=" * 70)
    print("PROJECT 6: RISK MANAGEMENT FRAMEWORK")
    print("=" * 70)

    data, portfolio_value = generate_portfolio_data()
    returns = data["return"].values
    pnl = data["pnl"].values

    print(f"\nPortfolio Value: ${portfolio_value:,.0f}")
    print(f"Period: {data.index[0].date()} to {data.index[-1].date()}")
    print(f"Observations: {len(returns)}")
    print(f"Mean daily return: {np.mean(returns):.6f}")
    print(f"Daily volatility: {np.std(returns):.6f}")
    print(f"Skewness: {pd.Series(returns).skew():.4f}")
    print(f"Excess kurtosis: {pd.Series(returns).kurtosis():.4f}")

    # VaR at multiple confidence levels
    for conf in [0.95, 0.99]:
        print(f"\n{'=' * 70}")
        print(f"VALUE-AT-RISK ({conf:.0%} confidence, 1-day)")
        print("=" * 70)

        p_var = parametric_var(returns, conf, portfolio_value)
        p_var_t, df = parametric_var_t(returns, conf, portfolio_value)
        h_var = historical_var(returns, conf, portfolio_value)
        mc_var = monte_carlo_var(returns, conf, portfolio_value)
        mc_var_t = monte_carlo_var_t(returns, conf, portfolio_value)

        print(f"\n  {'Method':<30} {'VaR ($)':>15} {'VaR (%)':>10}")
        print(f"  {'-'*55}")
        print(f"  {'Parametric (Normal)':<30} {p_var:>15,.0f} {p_var/portfolio_value:>10.2%}")
        t_label = f"Parametric (t-dist, df={df:.1f})"
        print(f"  {t_label:<30} {p_var_t:>15,.0f} {p_var_t/portfolio_value:>10.2%}")
        print(f"  {'Historical Simulation':<30} {h_var:>15,.0f} {h_var/portfolio_value:>10.2%}")
        print(f"  {'Monte Carlo (Normal)':<30} {mc_var:>15,.0f} {mc_var/portfolio_value:>10.2%}")
        print(f"  {'Monte Carlo (t-dist)':<30} {mc_var_t:>15,.0f} {mc_var_t/portfolio_value:>10.2%}")

        # Expected Shortfall
        es = expected_shortfall(returns, conf, portfolio_value)
        p_es = parametric_es(returns, conf, portfolio_value)
        print(f"\n  Expected Shortfall (Historical): ${es:>12,.0f} ({es/portfolio_value:.2%})")
        print(f"  Expected Shortfall (Parametric): ${p_es:>12,.0f} ({p_es/portfolio_value:.2%})")
        print(f"  ES/VaR ratio: {es/h_var:.2f}x")

    # Stress testing
    print(f"\n{'=' * 70}")
    print("STRESS TESTING")
    print("=" * 70)
    stress = stress_test_scenarios(portfolio_value)
    print(f"\n  {'Scenario':<25} {'Loss (%)':>10} {'Loss ($)':>15} {'Vol Mult':>10}")
    print(f"  {'-'*60}")
    for name, row in stress.iterrows():
        print(
            f"  {name:<25} {row['loss_pct']:>10.1%} "
            f"{row['loss_dollar']:>15,.0f} {row['vol_multiplier']:>10.1f}x"
        )

    # VaR Backtesting
    print(f"\n{'=' * 70}")
    print("VAR BACKTESTING (Historical VaR, 250-day rolling window)")
    print("=" * 70)

    returns_series = pd.Series(returns, index=data.index)
    roll_var = rolling_var(returns_series, window=250, confidence=0.99)

    # Only evaluate where we have VaR estimates
    valid = roll_var.dropna()
    valid_returns = returns_series[valid.index]

    bt = var_backtest(valid_returns.values, valid.values, confidence=0.99)
    print(f"\n  Observations:       {bt['n_observations']:>8}")
    print(f"  Violations:         {bt['n_violations']:>8}")
    print(f"  Expected rate:      {bt['expected_rate']:>8.2%}")
    print(f"  Actual rate:        {bt['actual_rate']:>8.2%}")
    print(f"  Violation ratio:    {bt['ratio']:>8.2f}x")
    print(f"  Kupiec LR stat:     {bt['kupiec_stat']:>8.2f}")
    print(f"  Kupiec p-value:     {bt['kupiec_pval']:>8.4f}")
    print(f"  Model adequate:     {bt['model_adequate']}")

    # Risk decomposition
    print(f"\n{'=' * 70}")
    print("RISK SUMMARY")
    print("=" * 70)
    var_99 = historical_var(returns, 0.99, portfolio_value)
    es_99 = expected_shortfall(returns, 0.99, portfolio_value)
    worst_loss = -min(pnl)
    print(f"\n  Daily VaR (99%):          ${var_99:>12,.0f}")
    print(f"  Daily ES (99%):           ${es_99:>12,.0f}")
    print(f"  Worst historical loss:    ${worst_loss:>12,.0f}")
    print(f"  10-day VaR (99%):         ${var_99 * np.sqrt(10):>12,.0f}  (sqrt-time rule)")
    print(f"  Annual VaR (99%):         ${var_99 * np.sqrt(252):>12,.0f}  (sqrt-time rule)")
    print(f"\n  Note: sqrt-time scaling assumes i.i.d. returns,")
    print(f"  which understates risk when volatility clusters.")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
