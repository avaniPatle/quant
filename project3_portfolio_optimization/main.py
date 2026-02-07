"""
Project 3: Portfolio Optimization
===================================
Mean-variance optimization, efficient frontier, and risk parity allocation
using synthetic market data.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def generate_asset_data(n_assets=5, n_days=1000, seed=42):
    """Generate synthetic return data for portfolio optimization."""
    np.random.seed(seed)

    # Expected annual returns and volatilities
    mu_annual = np.array([0.08, 0.12, 0.10, 0.06, 0.14])[:n_assets]
    vol_annual = np.array([0.15, 0.25, 0.20, 0.10, 0.30])[:n_assets]

    # Correlation matrix
    corr = np.array([
        [1.00, 0.40, 0.50, -0.10, 0.30],
        [0.40, 1.00, 0.60, 0.05, 0.70],
        [0.50, 0.60, 1.00, 0.00, 0.50],
        [-0.10, 0.05, 0.00, 1.00, -0.05],
        [0.30, 0.70, 0.50, -0.05, 1.00],
    ])[:n_assets, :n_assets]

    daily_mu = mu_annual / 252
    daily_vol = vol_annual / np.sqrt(252)
    cov = np.outer(daily_vol, daily_vol) * corr

    returns = np.random.multivariate_normal(daily_mu, cov, n_days)
    tickers = ["US_EQ", "EM_EQ", "EU_EQ", "BOND", "CMDTY"][:n_assets]

    return pd.DataFrame(returns, columns=tickers), mu_annual, vol_annual


def portfolio_return(weights, mu):
    """Annualized portfolio expected return."""
    return weights @ mu


def portfolio_volatility(weights, cov):
    """Annualized portfolio volatility."""
    return np.sqrt(weights @ cov @ weights)


def portfolio_sharpe(weights, mu, cov, rf=0.02):
    """Portfolio Sharpe ratio."""
    ret = portfolio_return(weights, mu)
    vol = portfolio_volatility(weights, cov)
    return (ret - rf) / vol


def minimum_variance_portfolio(cov, n_assets):
    """Find the minimum variance portfolio (long-only)."""
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n_assets
    w0 = np.ones(n_assets) / n_assets

    result = minimize(
        lambda w: portfolio_volatility(w, cov),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return result.x


def max_sharpe_portfolio(mu, cov, rf=0.02):
    """Find the maximum Sharpe ratio portfolio (long-only)."""
    n = len(mu)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0, 1)] * n
    w0 = np.ones(n) / n

    result = minimize(
        lambda w: -portfolio_sharpe(w, mu, cov, rf),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return result.x


def efficient_frontier(mu, cov, n_points=50, rf=0.02):
    """Compute the efficient frontier by targeting return levels."""
    n = len(mu)

    # Find return range
    w_min_var = minimum_variance_portfolio(cov, n)
    min_ret = portfolio_return(w_min_var, mu)
    max_ret = max(mu)

    target_returns = np.linspace(min_ret, max_ret, n_points)
    frontier = []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mu) - t},
        ]
        bounds = [(0, 1)] * n
        w0 = np.ones(n) / n

        result = minimize(
            lambda w: portfolio_volatility(w, cov),
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        if result.success:
            vol = portfolio_volatility(result.x, cov)
            sharpe = (target - rf) / vol if vol > 0 else 0
            frontier.append({
                "return": target,
                "volatility": vol,
                "sharpe": sharpe,
            })

    return pd.DataFrame(frontier)


def risk_parity_portfolio(cov):
    """Risk parity: equalize risk contribution from each asset.

    Each asset contributes equally to total portfolio variance:
        w_i * (Cov @ w)_i / (w' Cov w) = 1/n  for all i
    """
    n = cov.shape[0]

    def risk_contribution(w):
        port_vol = np.sqrt(w @ cov @ w)
        marginal = cov @ w
        rc = w * marginal / port_vol
        return rc

    def objective(w):
        rc = risk_contribution(w)
        target = np.ones(n) / n * np.sqrt(w @ cov @ w)
        return np.sum((rc - target) ** 2)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.01, 1)] * n
    w0 = np.ones(n) / n

    result = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    return result.x


def risk_contribution_breakdown(weights, cov):
    """Compute each asset's contribution to total portfolio risk."""
    port_vol = np.sqrt(weights @ cov @ weights)
    marginal = cov @ weights
    rc = weights * marginal / port_vol
    rc_pct = rc / port_vol
    return rc, rc_pct


def main():
    print("=" * 70)
    print("PROJECT 3: PORTFOLIO OPTIMIZATION")
    print("=" * 70)

    # Generate data
    returns_df, mu_annual, vol_annual = generate_asset_data()
    tickers = returns_df.columns.tolist()
    n_assets = len(tickers)

    # Use sample estimates
    mu = returns_df.mean().values * 252
    cov_annual = returns_df.cov().values * 252

    print("\n1. Asset Parameters (annualized)")
    print("-" * 70)
    print(f"   {'Asset':<10} {'Exp Return':>12} {'Volatility':>12} {'Sharpe':>10}")
    for i, t in enumerate(tickers):
        sharpe = (mu[i] - 0.02) / np.sqrt(cov_annual[i, i])
        print(f"   {t:<10} {mu[i]:>12.2%} {np.sqrt(cov_annual[i, i]):>12.2%} {sharpe:>10.2f}")

    print("\n   Correlation Matrix:")
    corr_matrix = returns_df.corr()
    print(corr_matrix.to_string(float_format=lambda x: f"{x:.3f}"))

    # Equal weight portfolio
    print("\n2. Equal Weight Portfolio (1/N)")
    print("-" * 70)
    w_eq = np.ones(n_assets) / n_assets
    ret_eq = portfolio_return(w_eq, mu)
    vol_eq = portfolio_volatility(w_eq, cov_annual)
    print(f"   Return:     {ret_eq:.2%}")
    print(f"   Volatility: {vol_eq:.2%}")
    print(f"   Sharpe:     {(ret_eq - 0.02) / vol_eq:.2f}")

    # Minimum variance
    print("\n3. Minimum Variance Portfolio")
    print("-" * 70)
    w_mv = minimum_variance_portfolio(cov_annual, n_assets)
    ret_mv = portfolio_return(w_mv, mu)
    vol_mv = portfolio_volatility(w_mv, cov_annual)
    print(f"   Weights: {dict(zip(tickers, [f'{w:.1%}' for w in w_mv]))}")
    print(f"   Return:     {ret_mv:.2%}")
    print(f"   Volatility: {vol_mv:.2%}")
    print(f"   Sharpe:     {(ret_mv - 0.02) / vol_mv:.2f}")

    # Max Sharpe
    print("\n4. Maximum Sharpe Ratio Portfolio")
    print("-" * 70)
    w_ms = max_sharpe_portfolio(mu, cov_annual)
    ret_ms = portfolio_return(w_ms, mu)
    vol_ms = portfolio_volatility(w_ms, cov_annual)
    print(f"   Weights: {dict(zip(tickers, [f'{w:.1%}' for w in w_ms]))}")
    print(f"   Return:     {ret_ms:.2%}")
    print(f"   Volatility: {vol_ms:.2%}")
    print(f"   Sharpe:     {(ret_ms - 0.02) / vol_ms:.2f}")

    # Risk parity
    print("\n5. Risk Parity Portfolio")
    print("-" * 70)
    w_rp = risk_parity_portfolio(cov_annual)
    ret_rp = portfolio_return(w_rp, mu)
    vol_rp = portfolio_volatility(w_rp, cov_annual)
    print(f"   Weights: {dict(zip(tickers, [f'{w:.1%}' for w in w_rp]))}")
    print(f"   Return:     {ret_rp:.2%}")
    print(f"   Volatility: {vol_rp:.2%}")
    print(f"   Sharpe:     {(ret_rp - 0.02) / vol_rp:.2f}")

    rc, rc_pct = risk_contribution_breakdown(w_rp, cov_annual)
    print(f"   Risk Contributions:")
    for i, t in enumerate(tickers):
        print(f"     {t}: {rc_pct[i]:.1%}")

    # Efficient frontier
    print("\n6. Efficient Frontier (sample points)")
    print("-" * 70)
    frontier = efficient_frontier(mu, cov_annual)
    sample_points = frontier.iloc[::max(1, len(frontier) // 8)]
    print(f"   {'Return':>10} {'Volatility':>12} {'Sharpe':>10}")
    for _, row in sample_points.iterrows():
        print(f"   {row['return']:>10.2%} {row['volatility']:>12.2%} {row['sharpe']:>10.2f}")

    # Comparison
    print("\n7. Strategy Comparison")
    print("-" * 70)
    strategies = {
        "Equal Weight": (w_eq, ret_eq, vol_eq),
        "Min Variance": (w_mv, ret_mv, vol_mv),
        "Max Sharpe": (w_ms, ret_ms, vol_ms),
        "Risk Parity": (w_rp, ret_rp, vol_rp),
    }
    print(f"   {'Strategy':<15} {'Return':>10} {'Vol':>10} {'Sharpe':>10}")
    for name, (w, r, v) in strategies.items():
        s = (r - 0.02) / v
        print(f"   {name:<15} {r:>10.2%} {v:>10.2%} {s:>10.2f}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
