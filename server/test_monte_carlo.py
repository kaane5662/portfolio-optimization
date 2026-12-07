"""Test and demonstration runner for Monte Carlo Portfolio Simulation.

Pure functional script to run Monte Carlo simulations for an MVO portfolio,
calculating VaR (5%), CVaR (5%), expected returns, directional momentum,
and dynamic time horizons (days, months, or years).
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
import pandas as pd

# Add current workspace to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.data_loader import load_dataset
from server.mvo import (
    estimate_returns,
    estimate_covariance,
    optimize_sharpe_ratio,
    optimize_minimum_variance,
    compute_equal_weighted_portfolio,
    PortfolioStats,
)
from server.monte_carlo import (
    run_monte_carlo_simulation,
    plot_monte_carlo_results,
    MonteCarloResult,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def print_monte_carlo_summary(
    strategy_name: str,
    result: MonteCarloResult,
    stats: PortfolioStats,
) -> None:
    """Print clean formatted terminal output of Monte Carlo simulation metrics."""
    rm = result["risk_metrics"]
    dm = result["direction_metrics"]
    init_val = result["initial_investment"]

    print("\n" + "=" * 70)
    print(f" MONTE CARLO SIMULATION RESULTS: {strategy_name.upper()}")
    print("=" * 70)
    print(f"  Simulation Horizon:          {result['horizon_label']}")
    print(f"  Total Simulated Paths:       {result['num_simulations']:,}")
    print(f"  Initial Investment:          ${init_val:,.2f}")
    print(f"  Underlying Portfolio Vol:    {stats['volatility'] * 100:.2f}% (Annualized)")
    print(f"  Underlying Sharpe Ratio:     {stats['sharpe_ratio']:.3f}")

    print("\n" + "-" * 70)
    print(" 1. EXPECTED RETURNS")
    print("-" * 70)
    print(f"  Period Expected Return:      {rm['expected_return_pct']:+.2f}%")
    print(f"  Annualized Expected Return:  {rm['expected_annualized_return_pct']:+.2f}%")
    print(f"  Expected Terminal Value:     ${rm['expected_terminal_value']:,.2f}")
    print(f"  Median Terminal Value:       ${rm['median_terminal_value']:,.2f}")

    print("\n" + "-" * 70)
    print(" 2. RISK ANALYSIS: VaR & CVaR (5% SIGNIFICANCE / 95% CONFIDENCE)")
    print("-" * 70)
    print(f"  Value-at-Risk (VaR 5%):      {rm['var_5_pct']:.2f}% loss  (${rm['var_5_dollar']:,.2f})")
    print(f"  Conditional VaR (CVaR 5%):   {rm['cvar_5_pct']:.2f}% loss  (${rm['cvar_5_dollar']:,.2f})")
    print(f"  Average Max Drawdown:        {rm['avg_max_drawdown_pct']:.2f}%")
    print(f"  5th Percentile (Worst 5%):   ${rm['percentile_5']:,.2f}")
    print(f"  95th Percentile (Best 5%):   ${rm['percentile_95']:,.2f}")

    print("\n" + "-" * 70)
    print(" 3. DIRECTIONAL MOMENTUM & DRIFT")
    print("-" * 70)
    bias_color = (
        "[+] BULLISH" if dm["directional_bias"] == "BULLISH"
        else "[-] BEARISH" if dm["directional_bias"] == "BEARISH"
        else "[=] NEUTRAL"
    )
    print(f"  Directional Bias:            {bias_color}")
    print(f"  Probability of Profit (Up):  {dm['prob_profit_pct']:.2f}%")
    print(f"  Probability of Loss (Down):  {dm['prob_loss_pct']:.2f}%")
    print(f"  Up / Down Odds Ratio:        {dm['up_down_ratio']:.2f}x")
    print(f"  Average Gain When Up:       +{dm['avg_gain_pct']:.2f}%")
    print(f"  Average Loss When Down:     -{dm['avg_loss_pct']:.2f}%")
    print(f"  Profit/Loss Expectation:     {dm['profit_loss_ratio']:.2f}")

    print("\n" + "-" * 70)
    print(" 4. VALUE DISTRIBUTION PERCENTILES")
    print("-" * 70)
    print(f"   5th Percentile:  ${rm['percentile_5']:10,.2f}  ({(rm['percentile_5']/init_val - 1)*100:+.2f}%)")
    print(f"  25th Percentile:  ${rm['percentile_25']:10,.2f}  ({(rm['percentile_25']/init_val - 1)*100:+.2f}%)")
    print(f"  50th Percentile:  ${rm['median_terminal_value']:10,.2f}  ({(rm['median_terminal_value']/init_val - 1)*100:+.2f}%) [Median]")
    print(f"  75th Percentile:  ${rm['percentile_75']:10,.2f}  ({(rm['percentile_75']/init_val - 1)*100:+.2f}%)")
    print(f"  95th Percentile:  ${rm['percentile_95']:10,.2f}  ({(rm['percentile_95']/init_val - 1)*100:+.2f}%)")
    print("=" * 70 + "\n")


def execute_monte_carlo_test(
    num_stocks: int = 50,
    lookback_years: int = 3,
    strategy: str = "max_sharpe",
    days: int | None = None,
    months: float | None = None,
    years: float | None = None,
    num_simulations: int = 10000,
    initial_investment: float = 10000.0,
    alpha: float = 0.05,
    seed: int | None = 42,
    output_plot: str = "server/cache/monte_carlo_simulation.png",
) -> MonteCarloResult:
    """Pure pipeline orchestrator for portfolio Monte Carlo testing."""
    dataset = load_dataset(num_stocks=num_stocks, lookback_years=lookback_years)
    prices = dataset["prices"]
    tickers = dataset["tickers"]

    mu = estimate_returns(prices, method="mean")
    cov = estimate_covariance(prices, method="ledoit_wolf")

    effective_max = max(0.05, 3.0 / num_stocks)

    # Optimize selected portfolio strategy
    if strategy == "max_sharpe":
        stats = optimize_sharpe_ratio(mu=mu, cov=cov, max_weight=effective_max)
        strat_title = "Tangency Portfolio (Max Sharpe)"
    elif strategy == "min_variance":
        stats = optimize_minimum_variance(cov=cov, mu=mu, max_weight=effective_max)
        strat_title = "Global Minimum Variance Portfolio"
    elif strategy == "equal_weight":
        stats = compute_equal_weighted_portfolio(tickers=tickers, mu=mu, cov=cov)
        strat_title = "Equal-Weighted (1/N) Portfolio"
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'max_sharpe', 'min_variance', or 'equal_weight'.")

    # Run Monte Carlo simulation with dynamic horizon
    mc_result = run_monte_carlo_simulation(
        weights=stats["weights"],
        mu=mu,
        cov=cov,
        initial_investment=initial_investment,
        num_simulations=num_simulations,
        days=days,
        months=months,
        years=years,
        alpha=alpha,
        seed=seed,
    )

    # Print terminal metrics
    print_monte_carlo_summary(strat_title, mc_result, stats)

    # Plot trajectories and return distribution
    plot_path = plot_monte_carlo_results(
        result=mc_result,
        portfolio_name=strat_title,
        output_path=output_plot,
    )
    print(f"Chart saved to: {plot_path}\n")

    return mc_result


def parse_args():
    parser = argparse.ArgumentParser(description="Monte Carlo Portfolio Simulation Runner")
    parser.add_argument(
        "--stocks",
        type=int,
        default=50,
        help="Number of stocks in historical universe (default: 50)",
    )
    parser.add_argument(
        "--years-history",
        type=int,
        default=3,
        help="Historical lookback window in years to estimate mu and Sigma (default: 3)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="max_sharpe",
        choices=["max_sharpe", "min_variance", "equal_weight"],
        help="Portfolio strategy to simulate: max_sharpe, min_variance, equal_weight (default: max_sharpe)",
    )
    # Dynamic Horizon arguments
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Dynamic horizon in trading days (e.g. --days 30, --days 90)",
    )
    parser.add_argument(
        "--months",
        type=float,
        default=None,
        help="Dynamic horizon in months (e.g. --months 3, --months 6, --months 18)",
    )
    parser.add_argument(
        "--years",
        type=float,
        default=None,
        help="Dynamic horizon in years (e.g. --years 1, --years 2.5)",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=10000,
        help="Number of Monte Carlo paths (default: 10000)",
    )
    parser.add_argument(
        "--investment",
        type=float,
        default=10000.0,
        help="Initial capital in dollars (default: 10000.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    execute_monte_carlo_test(
        num_stocks=args.stocks,
        lookback_years=args.years_history,
        strategy=args.strategy,
        days=args.days,
        months=args.months,
        years=args.years,
        num_simulations=args.sims,
        initial_investment=args.investment,
        seed=args.seed,
    )
