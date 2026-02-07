"""
Project 2: Options Pricing Engine
===================================
Black-Scholes analytical pricing, Greeks computation, Monte Carlo simulation,
and implied volatility extraction.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


class BlackScholes:
    """Analytical Black-Scholes-Merton option pricing model."""

    def __init__(self, S, K, T, r, sigma, q=0.0):
        """
        Parameters
        ----------
        S : float - Current stock price
        K : float - Strike price
        T : float - Time to expiration (years)
        r : float - Risk-free rate (annualized)
        sigma : float - Volatility (annualized)
        q : float - Continuous dividend yield
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q

    @property
    def d1(self):
        return (
            np.log(self.S / self.K)
            + (self.r - self.q + 0.5 * self.sigma**2) * self.T
        ) / (self.sigma * np.sqrt(self.T))

    @property
    def d2(self):
        return self.d1 - self.sigma * np.sqrt(self.T)

    def call_price(self):
        return (
            self.S * np.exp(-self.q * self.T) * norm.cdf(self.d1)
            - self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)
        )

    def put_price(self):
        return (
            self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
            - self.S * np.exp(-self.q * self.T) * norm.cdf(-self.d1)
        )

    def delta(self, option_type="call"):
        if option_type == "call":
            return np.exp(-self.q * self.T) * norm.cdf(self.d1)
        return np.exp(-self.q * self.T) * (norm.cdf(self.d1) - 1)

    def gamma(self):
        return (
            np.exp(-self.q * self.T)
            * norm.pdf(self.d1)
            / (self.S * self.sigma * np.sqrt(self.T))
        )

    def vega(self):
        """Vega per 1% move in volatility."""
        return (
            self.S
            * np.exp(-self.q * self.T)
            * norm.pdf(self.d1)
            * np.sqrt(self.T)
            / 100
        )

    def theta(self, option_type="call"):
        """Theta in $/day."""
        term1 = -(
            self.S
            * np.exp(-self.q * self.T)
            * norm.pdf(self.d1)
            * self.sigma
            / (2 * np.sqrt(self.T))
        )
        if option_type == "call":
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)
            term3 = self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(self.d1)
        else:
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
            term3 = -self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(-self.d1)
        return (term1 + term2 + term3) / 365

    def rho(self, option_type="call"):
        """Rho per 1% move in rate."""
        if option_type == "call":
            return (
                self.K
                * self.T
                * np.exp(-self.r * self.T)
                * norm.cdf(self.d2)
                / 100
            )
        return (
            -self.K
            * self.T
            * np.exp(-self.r * self.T)
            * norm.cdf(-self.d2)
            / 100
        )


class MonteCarloPricer:
    """Monte Carlo option pricing with variance reduction."""

    def __init__(self, S, K, T, r, sigma, q=0.0, n_paths=100000, n_steps=252):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.n_paths = n_paths
        self.n_steps = n_steps

    def _simulate_paths(self, seed=None):
        """Simulate GBM paths using antithetic variates."""
        if seed is not None:
            np.random.seed(seed)

        dt = self.T / self.n_steps
        drift = (self.r - self.q - 0.5 * self.sigma**2) * dt
        diffusion = self.sigma * np.sqrt(dt)

        # Antithetic variates: use both Z and -Z
        half_paths = self.n_paths // 2
        Z = np.random.standard_normal((half_paths, self.n_steps))
        Z = np.vstack([Z, -Z])  # antithetic

        log_returns = drift + diffusion * Z
        log_price_paths = np.log(self.S) + np.cumsum(log_returns, axis=1)
        return np.exp(log_price_paths)

    def price(self, option_type="call", seed=42):
        """Price a European option via Monte Carlo."""
        paths = self._simulate_paths(seed)
        S_T = paths[:, -1]

        if option_type == "call":
            payoffs = np.maximum(S_T - self.K, 0)
        else:
            payoffs = np.maximum(self.K - S_T, 0)

        discounted = np.exp(-self.r * self.T) * payoffs
        price = np.mean(discounted)
        std_err = np.std(discounted) / np.sqrt(len(discounted))

        return price, std_err

    def convergence_analysis(self, option_type="call", seed=42):
        """Show how MC price converges as number of paths increases."""
        path_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
        results = []
        for n in path_counts:
            pricer = MonteCarloPricer(
                self.S, self.K, self.T, self.r, self.sigma,
                self.q, n_paths=n, n_steps=self.n_steps,
            )
            price, se = pricer.price(option_type, seed)
            results.append({"n_paths": n, "price": price, "std_error": se})
        return results


def implied_volatility(market_price, S, K, T, r, option_type="call", q=0.0):
    """Extract implied volatility using Brent's method."""

    def objective(sigma):
        bs = BlackScholes(S, K, T, r, sigma, q)
        if option_type == "call":
            return bs.call_price() - market_price
        return bs.put_price() - market_price

    try:
        return brentq(objective, 1e-6, 5.0)
    except ValueError:
        return np.nan


def put_call_parity_check(S, K, T, r, call_price, put_price, q=0.0):
    """Verify put-call parity: C - P = S*exp(-qT) - K*exp(-rT)."""
    lhs = call_price - put_price
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    return {"LHS (C-P)": lhs, "RHS (S*e^-qT - K*e^-rT)": rhs, "difference": lhs - rhs}


def main():
    print("=" * 70)
    print("PROJECT 2: OPTIONS PRICING ENGINE")
    print("=" * 70)

    S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.05, 0.20

    # Black-Scholes pricing
    print("\n1. Black-Scholes Pricing")
    print("-" * 70)
    bs = BlackScholes(S, K, T, r, sigma)
    call = bs.call_price()
    put = bs.put_price()
    print(f"   Parameters: S={S}, K={K}, T={T}y, r={r}, sigma={sigma}")
    print(f"   Call price: ${call:.4f}")
    print(f"   Put price:  ${put:.4f}")

    # Put-call parity
    print("\n2. Put-Call Parity Verification")
    print("-" * 70)
    pcp = put_call_parity_check(S, K, T, r, call, put)
    for key, val in pcp.items():
        print(f"   {key}: {val:.6f}")
    print(f"   Parity holds: {abs(pcp['difference']) < 1e-10}")

    # Greeks
    print("\n3. Greeks")
    print("-" * 70)
    print(f"   {'Greek':<10} {'Call':>12} {'Put':>12}")
    print(f"   {'Delta':<10} {bs.delta('call'):>12.4f} {bs.delta('put'):>12.4f}")
    print(f"   {'Gamma':<10} {bs.gamma():>12.4f} {bs.gamma():>12.4f}")
    print(f"   {'Vega':<10} {bs.vega():>12.4f} {bs.vega():>12.4f}")
    print(f"   {'Theta':<10} {bs.theta('call'):>12.4f} {bs.theta('put'):>12.4f}")
    print(f"   {'Rho':<10} {bs.rho('call'):>12.4f} {bs.rho('put'):>12.4f}")

    # Monte Carlo pricing
    print("\n4. Monte Carlo Pricing (100,000 paths, antithetic variates)")
    print("-" * 70)
    mc = MonteCarloPricer(S, K, T, r, sigma)
    mc_call, mc_call_se = mc.price("call")
    mc_put, mc_put_se = mc.price("put")
    print(f"   MC Call: ${mc_call:.4f} (SE: {mc_call_se:.4f})")
    print(f"   MC Put:  ${mc_put:.4f} (SE: {mc_put_se:.4f})")
    print(f"   BS Call: ${call:.4f}  (difference: {abs(mc_call - call):.4f})")
    print(f"   BS Put:  ${put:.4f}  (difference: {abs(mc_put - put):.4f})")

    # Convergence
    print("\n5. Monte Carlo Convergence Analysis (Call)")
    print("-" * 70)
    print(f"   {'Paths':>10} {'MC Price':>12} {'Std Error':>12} {'BS Diff':>12}")
    for res in mc.convergence_analysis("call"):
        diff = abs(res["price"] - call)
        print(
            f"   {res['n_paths']:>10,} {res['price']:>12.4f} "
            f"{res['std_error']:>12.4f} {diff:>12.4f}"
        )

    # Implied volatility
    print("\n6. Implied Volatility Extraction")
    print("-" * 70)
    strikes = [85, 90, 95, 100, 105, 110, 115]
    print(f"   {'Strike':>8} {'BS Price':>10} {'Implied Vol':>12} {'Input Vol':>10}")
    for k in strikes:
        bs_k = BlackScholes(S, k, T, r, sigma)
        price_k = bs_k.call_price()
        iv = implied_volatility(price_k, S, k, T, r, "call")
        print(f"   {k:>8} {price_k:>10.4f} {iv:>12.4f} {sigma:>10.4f}")

    # Volatility smile (using different true vols per strike to simulate smile)
    print("\n7. Volatility Smile Simulation")
    print("-" * 70)
    smile_vols = {85: 0.28, 90: 0.24, 95: 0.21, 100: 0.20, 105: 0.21, 110: 0.24, 115: 0.28}
    print(f"   {'Strike':>8} {'True Vol':>10} {'Mkt Price':>10} {'Recovered IV':>13}")
    for k, vol in smile_vols.items():
        bs_k = BlackScholes(S, k, T, r, vol)
        mkt_price = bs_k.call_price()
        iv = implied_volatility(mkt_price, S, k, T, r, "call")
        print(f"   {k:>8} {vol:>10.2%} {mkt_price:>10.4f} {iv:>13.2%}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
