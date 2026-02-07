"""
Project 4: Volatility Modeling
================================
EWMA and GARCH(1,1) volatility estimation, forecasting, and evaluation.
Implemented from scratch without external GARCH libraries.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def generate_garch_data(n=2000, omega=0.00001, alpha=0.08, beta=0.90, seed=42):
    """Generate synthetic return data from a GARCH(1,1) process.

    r_t = sigma_t * z_t,  z_t ~ N(0,1)
    sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
    """
    np.random.seed(seed)
    returns = np.zeros(n)
    sigma2 = np.zeros(n)

    # Initialize with unconditional variance
    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
        returns[t] = np.sqrt(sigma2[t]) * np.random.standard_normal()

    dates = pd.bdate_range(start="2018-01-02", periods=n)
    return pd.DataFrame(
        {"return": returns, "true_vol": np.sqrt(sigma2) * np.sqrt(252)},
        index=dates,
    )


def ewma_volatility(returns, lam=0.94):
    """Compute EWMA volatility (RiskMetrics approach).

    sigma_t^2 = lambda * sigma_{t-1}^2 + (1 - lambda) * r_{t-1}^2
    """
    n = len(returns)
    var = np.zeros(n)
    var[0] = returns[:20].var() if len(returns) > 20 else returns.var()

    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1 - lam) * returns[t - 1] ** 2

    return np.sqrt(var) * np.sqrt(252)


def garch_log_likelihood(params, returns):
    """Negative log-likelihood for GARCH(1,1).

    Parameters: [omega, alpha, beta]
    """
    omega, alpha, beta = params

    # Parameter constraints
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        return 1e10

    n = len(returns)
    sigma2 = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
        if sigma2[t] <= 0:
            return 1e10

    # Log-likelihood (dropping constants)
    ll = -0.5 * np.sum(np.log(sigma2[1:]) + returns[1:] ** 2 / sigma2[1:])
    return -ll  # Minimize negative log-likelihood


def fit_garch(returns):
    """Fit GARCH(1,1) model via maximum likelihood estimation."""
    # Initial parameter guess
    var_sample = np.var(returns)
    x0 = [var_sample * 0.02, 0.05, 0.90]

    bounds = [(1e-8, 1), (1e-8, 0.5), (0.5, 0.9999)]

    result = minimize(
        garch_log_likelihood,
        x0,
        args=(returns,),
        method="L-BFGS-B",
        bounds=bounds,
    )

    omega, alpha, beta = result.x
    persistence = alpha + beta
    unconditional_var = omega / (1 - alpha - beta) if persistence < 1 else np.nan
    half_life = np.log(0.5) / np.log(beta) if beta > 0 else np.nan

    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "unconditional_vol": np.sqrt(unconditional_var * 252) if not np.isnan(unconditional_var) else np.nan,
        "half_life_days": half_life,
        "log_likelihood": -result.fun,
        "success": result.success,
    }


def garch_filter(returns, omega, alpha, beta):
    """Apply GARCH(1,1) filter to compute conditional volatilities."""
    n = len(returns)
    sigma2 = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]

    return np.sqrt(sigma2) * np.sqrt(252)


def garch_forecast(omega, alpha, beta, last_return, last_sigma2, horizon=10):
    """Multi-step ahead GARCH(1,1) variance forecast.

    E[sigma^2_{t+h}] = V_L + (alpha + beta)^{h-1} * (sigma^2_{t+1} - V_L)
    where V_L = omega / (1 - alpha - beta) is the long-run variance.
    """
    unconditional = omega / (1 - alpha - beta)
    one_step = omega + alpha * last_return**2 + beta * last_sigma2
    persistence = alpha + beta

    forecasts = []
    for h in range(1, horizon + 1):
        if h == 1:
            var_h = one_step
        else:
            var_h = unconditional + persistence ** (h - 1) * (one_step - unconditional)
        forecasts.append({
            "horizon": h,
            "variance": var_h,
            "vol_annual": np.sqrt(var_h * 252),
        })

    return pd.DataFrame(forecasts)


def realized_volatility(returns, window=20):
    """Compute rolling realized volatility."""
    return returns.rolling(window).std() * np.sqrt(252)


def forecast_evaluation(actual_vol, forecast_vol):
    """Evaluate volatility forecast accuracy."""
    mask = ~(np.isnan(actual_vol) | np.isnan(forecast_vol))
    actual = actual_vol[mask]
    forecast = forecast_vol[mask]

    mae = np.mean(np.abs(actual - forecast))
    rmse = np.sqrt(np.mean((actual - forecast) ** 2))
    mape = np.mean(np.abs((actual - forecast) / actual)) * 100
    correlation = np.corrcoef(actual, forecast)[0, 1]

    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "Correlation": correlation}


def main():
    print("=" * 70)
    print("PROJECT 4: VOLATILITY MODELING")
    print("=" * 70)

    # True GARCH parameters
    true_omega = 0.00001
    true_alpha = 0.08
    true_beta = 0.90

    # Generate data
    print("\n1. Data Generation (GARCH(1,1) process)")
    print("-" * 70)
    data = generate_garch_data(
        n=2000, omega=true_omega, alpha=true_alpha, beta=true_beta
    )
    returns = data["return"].values
    true_vol = data["true_vol"].values
    print(f"   True parameters: omega={true_omega}, alpha={true_alpha}, beta={true_beta}")
    print(f"   Persistence: {true_alpha + true_beta:.2f}")
    print(f"   Unconditional vol: {np.sqrt(true_omega / (1 - true_alpha - true_beta) * 252):.2%}")
    print(f"   Observations: {len(returns)}")
    print(f"   Mean return (daily): {np.mean(returns):.6f}")
    print(f"   Std return (daily): {np.std(returns):.6f}")
    print(f"   Skewness: {pd.Series(returns).skew():.4f}")
    print(f"   Excess kurtosis: {pd.Series(returns).kurtosis():.4f}")

    # EWMA volatility
    print("\n2. EWMA Volatility (lambda=0.94)")
    print("-" * 70)
    ewma_vol = ewma_volatility(returns, lam=0.94)
    ewma_eval = forecast_evaluation(true_vol, ewma_vol)
    for k, v in ewma_eval.items():
        print(f"   {k}: {v:.4f}")

    # GARCH estimation
    print("\n3. GARCH(1,1) Maximum Likelihood Estimation")
    print("-" * 70)
    garch_params = fit_garch(returns)
    print(f"   Estimated parameters:")
    print(f"     omega:         {garch_params['omega']:.8f}  (true: {true_omega})")
    print(f"     alpha:         {garch_params['alpha']:.4f}  (true: {true_alpha})")
    print(f"     beta:          {garch_params['beta']:.4f}  (true: {true_beta})")
    print(f"     persistence:   {garch_params['persistence']:.4f}  (true: {true_alpha + true_beta})")
    print(f"     uncondit. vol: {garch_params['unconditional_vol']:.2%}")
    print(f"     half-life:     {garch_params['half_life_days']:.1f} days")
    print(f"     log-likelihood: {garch_params['log_likelihood']:.2f}")
    print(f"     converged:     {garch_params['success']}")

    # GARCH filtered volatility
    print("\n4. GARCH vs EWMA vs Realized Volatility Comparison")
    print("-" * 70)
    garch_vol = garch_filter(
        returns, garch_params["omega"], garch_params["alpha"], garch_params["beta"]
    )
    realized_vol = realized_volatility(pd.Series(returns), window=20)

    garch_eval = forecast_evaluation(true_vol, garch_vol)
    rv_eval = forecast_evaluation(true_vol, realized_vol.values)

    print(f"   {'Metric':<15} {'GARCH':>10} {'EWMA':>10} {'Realized':>10}")
    for metric in ["MAE", "RMSE", "MAPE_%", "Correlation"]:
        print(
            f"   {metric:<15} {garch_eval[metric]:>10.4f} "
            f"{ewma_eval[metric]:>10.4f} {rv_eval[metric]:>10.4f}"
        )

    # Volatility forecasting
    print("\n5. Multi-Step Volatility Forecast")
    print("-" * 70)
    last_sigma2 = (garch_vol[-1] / np.sqrt(252)) ** 2
    forecasts = garch_forecast(
        garch_params["omega"],
        garch_params["alpha"],
        garch_params["beta"],
        returns[-1],
        last_sigma2,
        horizon=10,
    )
    print(f"   {'Horizon':>8} {'Forecast Vol':>14}")
    for _, row in forecasts.iterrows():
        print(f"   {row['horizon']:>8.0f} {row['vol_annual']:>14.2%}")
    print(f"\n   Long-run vol: {garch_params['unconditional_vol']:.2%}")
    print(f"   Forecast converges to long-run vol as horizon increases")

    # Different EWMA lambdas
    print("\n6. EWMA Lambda Sensitivity")
    print("-" * 70)
    lambdas = [0.90, 0.92, 0.94, 0.96, 0.98]
    print(f"   {'Lambda':>8} {'MAE':>10} {'RMSE':>10} {'Corr':>10}")
    for lam in lambdas:
        vol = ewma_volatility(returns, lam=lam)
        ev = forecast_evaluation(true_vol, vol)
        print(f"   {lam:>8.2f} {ev['MAE']:>10.4f} {ev['RMSE']:>10.4f} {ev['Correlation']:>10.4f}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
