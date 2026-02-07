"""
Project 5: Algorithmic Trading Backtester
==========================================
Event-driven backtesting framework with momentum and mean-reversion strategies.
Includes transaction costs, performance metrics, and statistical validation.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_price_data(n_days=2000, seed=42):
    """Generate synthetic daily price data for multiple assets."""
    np.random.seed(seed)
    dates = pd.bdate_range(start="2016-01-04", periods=n_days)

    assets = {}
    params = {
        "ALPHA": {"mu": 0.10, "sigma": 0.20, "mean_rev": 0.0},
        "BETA": {"mu": 0.08, "sigma": 0.25, "mean_rev": 0.0},
        "GAMMA": {"mu": 0.05, "sigma": 0.15, "mean_rev": 0.02},  # mean-reverting
        "DELTA": {"mu": 0.12, "sigma": 0.30, "mean_rev": 0.0},
    }

    for name, p in params.items():
        daily_mu = p["mu"] / 252
        daily_sigma = p["sigma"] / np.sqrt(252)
        log_price = np.log(100.0)
        prices = [np.exp(log_price)]

        for t in range(1, n_days):
            mean_rev_term = -p["mean_rev"] * (log_price - np.log(100))
            log_price += daily_mu + mean_rev_term + daily_sigma * np.random.randn()
            prices.append(np.exp(log_price))

        assets[name] = prices

    return pd.DataFrame(assets, index=dates)


# ---------------------------------------------------------------------------
# Strategy base class and implementations
# ---------------------------------------------------------------------------

class Strategy(ABC):
    """Base class for trading strategies."""

    def __init__(self, name):
        self.name = name

    @abstractmethod
    def generate_signals(self, prices):
        """Return a DataFrame of position signals (-1, 0, +1)."""
        pass


class MomentumStrategy(Strategy):
    """Time-series momentum: go long if trailing return > 0, else short."""

    def __init__(self, lookback=60):
        super().__init__(f"Momentum({lookback}d)")
        self.lookback = lookback

    def generate_signals(self, prices):
        trailing_return = prices / prices.shift(self.lookback) - 1
        signals = np.sign(trailing_return)
        signals.iloc[: self.lookback] = 0
        return signals


class MeanReversionStrategy(Strategy):
    """Bollinger Band mean-reversion: short when above upper band, long below lower."""

    def __init__(self, window=20, num_std=2.0):
        super().__init__(f"MeanRev({window}d, {num_std}std)")
        self.window = window
        self.num_std = num_std

    def generate_signals(self, prices):
        ma = prices.rolling(self.window).mean()
        std = prices.rolling(self.window).std()
        upper = ma + self.num_std * std
        lower = ma - self.num_std * std

        signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        signals[prices > upper] = -1.0  # short when expensive
        signals[prices < lower] = 1.0  # long when cheap
        signals.iloc[: self.window] = 0
        return signals


class MovingAverageCrossover(Strategy):
    """Dual moving average crossover: long when fast MA > slow MA."""

    def __init__(self, fast=50, slow=200):
        super().__init__(f"MA_Cross({fast}/{slow})")
        self.fast = fast
        self.slow = slow

    def generate_signals(self, prices):
        fast_ma = prices.rolling(self.fast).mean()
        slow_ma = prices.rolling(self.slow).mean()

        signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        signals[fast_ma > slow_ma] = 1.0
        signals[fast_ma <= slow_ma] = -1.0
        signals.iloc[: self.slow] = 0
        return signals


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:
    """Event-driven backtesting engine."""

    def __init__(self, prices, strategy, transaction_cost_bps=5, slippage_bps=2):
        self.prices = prices
        self.strategy = strategy
        self.tc_rate = transaction_cost_bps / 10000
        self.slip_rate = slippage_bps / 10000
        self.results = None

    def run(self):
        """Execute backtest and compute results."""
        signals = self.strategy.generate_signals(self.prices)
        returns = self.prices.pct_change().fillna(0)

        # Position changes incur costs
        position_changes = signals.diff().abs().fillna(0)
        costs = position_changes * (self.tc_rate + self.slip_rate)

        # Strategy returns = signal * asset return - costs
        strategy_returns = (signals.shift(1) * returns).sum(axis=1) / max(
            signals.abs().sum(axis=1).max(), 1
        )
        cost_drag = costs.sum(axis=1) / max(signals.abs().sum(axis=1).max(), 1)
        net_returns = strategy_returns - cost_drag

        # Benchmark: equal-weight buy and hold
        benchmark_returns = returns.mean(axis=1)

        self.results = pd.DataFrame(
            {
                "gross_return": strategy_returns,
                "costs": cost_drag,
                "net_return": net_returns,
                "benchmark": benchmark_returns,
                "cumulative_strategy": (1 + net_returns).cumprod(),
                "cumulative_benchmark": (1 + benchmark_returns).cumprod(),
            }
        )
        self.signals = signals
        return self.results

    def performance_metrics(self):
        """Compute comprehensive performance metrics."""
        if self.results is None:
            self.run()

        r = self.results["net_return"]
        b = self.results["benchmark"]

        metrics = {}
        metrics["total_return"] = (1 + r).prod() - 1
        metrics["annual_return"] = (1 + metrics["total_return"]) ** (252 / len(r)) - 1
        metrics["annual_vol"] = r.std() * np.sqrt(252)
        metrics["sharpe_ratio"] = (
            metrics["annual_return"] / metrics["annual_vol"]
            if metrics["annual_vol"] > 0
            else 0
        )

        # Sortino ratio (downside deviation)
        downside = r[r < 0]
        downside_vol = downside.std() * np.sqrt(252) if len(downside) > 0 else 1e-10
        metrics["sortino_ratio"] = metrics["annual_return"] / downside_vol

        # Max drawdown
        cum = (1 + r).cumprod()
        running_max = cum.cummax()
        drawdown = cum / running_max - 1
        metrics["max_drawdown"] = drawdown.min()
        metrics["calmar_ratio"] = (
            metrics["annual_return"] / abs(metrics["max_drawdown"])
            if metrics["max_drawdown"] != 0
            else 0
        )

        # Win rate
        trades = r[r != 0]
        metrics["win_rate"] = (trades > 0).mean() if len(trades) > 0 else 0
        metrics["avg_win"] = trades[trades > 0].mean() if (trades > 0).any() else 0
        metrics["avg_loss"] = trades[trades < 0].mean() if (trades < 0).any() else 0
        metrics["profit_factor"] = (
            abs(trades[trades > 0].sum() / trades[trades < 0].sum())
            if trades[trades < 0].sum() != 0
            else np.inf
        )

        # Benchmark comparison
        metrics["benchmark_return"] = (1 + b).prod() - 1
        metrics["benchmark_annual"] = (
            (1 + metrics["benchmark_return"]) ** (252 / len(b)) - 1
        )
        excess = r - b
        metrics["information_ratio"] = (
            excess.mean() * 252 / (excess.std() * np.sqrt(252))
            if excess.std() > 0
            else 0
        )

        # Total costs
        metrics["total_costs"] = self.results["costs"].sum()

        # Number of trades (approximation from signal changes)
        n_trades = (self.signals.diff().abs() > 0).sum().sum()
        metrics["num_trades"] = n_trades

        return metrics

    def statistical_tests(self):
        """Statistical validation of strategy returns."""
        from scipy import stats

        r = self.results["net_return"]

        # t-test: is mean return significantly different from zero?
        t_stat, t_pval = stats.ttest_1samp(r, 0)

        # Test against benchmark
        excess = r - self.results["benchmark"]
        t_excess, p_excess = stats.ttest_1samp(excess, 0)

        return {
            "t_statistic": t_stat,
            "p_value_vs_zero": t_pval,
            "significant_5pct": t_pval < 0.05,
            "t_stat_vs_benchmark": t_excess,
            "p_value_vs_benchmark": p_excess,
            "beats_benchmark_5pct": p_excess < 0.05 and t_excess > 0,
        }


def main():
    print("=" * 70)
    print("PROJECT 5: ALGORITHMIC TRADING BACKTESTER")
    print("=" * 70)

    prices = generate_price_data()
    print(f"\nData: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Assets: {', '.join(prices.columns)}")
    print(f"Observations: {len(prices)}")

    strategies = [
        MomentumStrategy(lookback=60),
        MeanReversionStrategy(window=20, num_std=2.0),
        MovingAverageCrossover(fast=50, slow=200),
    ]

    all_metrics = {}
    all_tests = {}

    for strategy in strategies:
        print(f"\n{'=' * 70}")
        print(f"Strategy: {strategy.name}")
        print("=" * 70)

        bt = Backtester(prices, strategy, transaction_cost_bps=5, slippage_bps=2)
        bt.run()
        metrics = bt.performance_metrics()
        tests = bt.statistical_tests()
        all_metrics[strategy.name] = metrics
        all_tests[strategy.name] = tests

        print("\nPerformance Metrics:")
        print("-" * 50)
        print(f"  Total Return:     {metrics['total_return']:>10.2%}")
        print(f"  Annual Return:    {metrics['annual_return']:>10.2%}")
        print(f"  Annual Vol:       {metrics['annual_vol']:>10.2%}")
        print(f"  Sharpe Ratio:     {metrics['sharpe_ratio']:>10.2f}")
        print(f"  Sortino Ratio:    {metrics['sortino_ratio']:>10.2f}")
        print(f"  Max Drawdown:     {metrics['max_drawdown']:>10.2%}")
        print(f"  Calmar Ratio:     {metrics['calmar_ratio']:>10.2f}")
        print(f"  Win Rate:         {metrics['win_rate']:>10.2%}")
        print(f"  Profit Factor:    {metrics['profit_factor']:>10.2f}")
        print(f"  Info Ratio:       {metrics['information_ratio']:>10.2f}")
        print(f"  Num Trades:       {metrics['num_trades']:>10,}")
        print(f"  Total Costs:      {metrics['total_costs']:>10.4f}")

        print("\nStatistical Validation:")
        print("-" * 50)
        print(f"  t-stat vs zero:      {tests['t_statistic']:.3f} "
              f"(p={tests['p_value_vs_zero']:.4f})")
        print(f"  Significant at 5%:   {tests['significant_5pct']}")
        print(f"  t-stat vs benchmark: {tests['t_stat_vs_benchmark']:.3f} "
              f"(p={tests['p_value_vs_benchmark']:.4f})")
        print(f"  Beats benchmark:     {tests['beats_benchmark_5pct']}")

    # Comparison table
    print(f"\n{'=' * 70}")
    print("STRATEGY COMPARISON")
    print("=" * 70)
    print(f"  {'Strategy':<25} {'Return':>8} {'Sharpe':>8} {'MaxDD':>8} "
          f"{'WinRate':>8} {'Signif':>8}")
    for name, m in all_metrics.items():
        sig = "Yes" if all_tests[name]["significant_5pct"] else "No"
        print(
            f"  {name:<25} {m['annual_return']:>8.2%} {m['sharpe_ratio']:>8.2f} "
            f"{m['max_drawdown']:>8.2%} {m['win_rate']:>8.2%} {sig:>8}"
        )
    # Benchmark
    bm = list(all_metrics.values())[0]
    print(f"  {'Benchmark (Equal Wt)':<25} {bm['benchmark_annual']:>8.2%} "
          f"{'--':>8} {'--':>8} {'--':>8} {'--':>8}")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
