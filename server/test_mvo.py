"""Test and demonstration runner for Mean-Variance Optimization (MVO).

Pure functional runner that leverages PyPortfolioOpt for math abstraction,
loads historical data, executes Ledoit-Wolf shrinkage, computes Max Sharpe,
Min Volatility, and 1/N portfolios, and charts the Markowitz Efficient Frontier.
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
from typing import Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add current workspace to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.data_loader import load_dataset
from server.mvo import (
    estimate_returns,
    estimate_covariance,
    optimize_sharpe_ratio,
    optimize_minimum_variance,
    compute_equal_weighted_portfolio,
    compute_efficient_frontier,
    PortfolioStats,
    EfficientFrontierResult,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def print_portfolio_summary(name: str, stats: PortfolioStats, top_k: int = 10) -> None:
    """Print formatted portfolio statistics and top asset weights."""
    print(f"\n{'=' * 65}")
    print(f" {name.upper()}")
    print(f"{'=' * 65}")
    print(f"  Expected Annualized Return:  {stats['expected_return'] * 100:.2f}%")
    print(f"  Annualized Volatility (Risk): {stats['volatility'] * 100:.2f}%")
    print(f"  Sharpe Ratio (Rf=3.0%):      {stats['sharpe_ratio']:.3f}")
    print(f"  Diversification Ratio (DR):  {stats['diversification_ratio']:.3f}")
    print(f"  Effective Number of Assets:  {stats['effective_n_assets']:.1f}")
    print(f"\n  Top {top_k} Allocations:")
    print(f"  {'-' * 40}")

    weights = stats["weights"]
    for idx, (ticker, weight) in enumerate(list(weights.items())[:top_k]):
        bar = "#" * int(weight * 100)
        print(f"  {idx + 1:2d}. {ticker:<6} : {weight * 100:6.2f}%  {bar}")
    if len(weights) > top_k:
        remaining_weight = sum(list(weights.values())[top_k:])
        print(f"      ... and {len(weights) - top_k} other assets ({remaining_weight * 100:.2f}%)")


def plot_efficient_frontier(
    frontier: EfficientFrontierResult,
    max_sharpe: PortfolioStats,
    min_var: PortfolioStats,
    equal_weight: PortfolioStats,
    individual_mu: pd.Series,
    individual_cov: pd.DataFrame,
    output_path: str = "server/cache/mvo_efficient_frontier.png",
) -> str:
    """Plot the Markowitz Efficient Frontier, key portfolios, and individual assets."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 7))

    # Plot individual assets
    asset_vols = np.sqrt(np.diag(individual_cov.to_numpy()))
    ax.scatter(
        asset_vols,
        individual_mu.to_numpy(),
        color="lightgray",
        alpha=0.6,
        s=15,
        label="Individual Stocks",
    )

    # Plot Efficient Frontier curve
    if frontier["volatilities"]:
        ax.plot(
            frontier["volatilities"],
            frontier["returns"],
            color="#1f77b4",
            linewidth=2.5,
            linestyle="-",
            label="Efficient Frontier (PyPortfolioOpt)",
        )

    # Highlight Max Sharpe Portfolio
    ax.scatter(
        max_sharpe["volatility"],
        max_sharpe["expected_return"],
        color="#2ca02c",
        s=150,
        marker="*",
        zorder=5,
        label=f"Max Sharpe (SR: {max_sharpe['sharpe_ratio']:.2f})",
    )

    # Highlight Min Variance Portfolio
    ax.scatter(
        min_var["volatility"],
        min_var["expected_return"],
        color="#ff7f0e",
        s=120,
        marker="D",
        zorder=5,
        label=f"Min Variance (Vol: {min_var['volatility']*100:.1f}%)",
    )

    # Highlight Equal-Weighted Portfolio
    ax.scatter(
        equal_weight["volatility"],
        equal_weight["expected_return"],
        color="#d62728",
        s=120,
        marker="^",
        zorder=5,
        label=f"Equal-Weighted 1/N (SR: {equal_weight['sharpe_ratio']:.2f})",
    )

    ax.set_title("Markowitz Mean-Variance Optimization & Efficient Frontier", fontsize=14, pad=12)
    ax.set_xlabel("Annualized Volatility (Risk)", fontsize=12)
    ax.set_ylabel("Annualized Expected Return", fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y*100:.1f}%"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    logging.info("Efficient frontier plot saved to %s", output_path)
    return output_path


def run_mvo_test(
    num_stocks: int = 50,
    lookback_years: int = 3,
    max_weight: float | None = None,
    risk_free_rate: float = 0.03,
    return_method: str = "mean",
    cov_method: str = "ledoit_wolf",
) -> dict:
    """Execute end-to-end MVO workflow using PyPortfolioOpt math abstraction.

    1. Load and clean price dataset for top N stocks over lookback_years.
    2. Compute returns mu and Ledoit-Wolf shrinkage covariance Sigma.
    3. Optimize Maximum Sharpe Ratio portfolio.
    4. Optimize Minimum Variance portfolio.
    5. Evaluate Equal-Weighted benchmark.
    6. Compute the Markowitz Efficient Frontier.
    7. Generate visualization plot.
    """
    # Determine effective max weight if not specified
    if max_weight is None:
        effective_max_weight = max(0.05, 3.0 / num_stocks)
    else:
        effective_max_weight = max(max_weight, 1.0 / num_stocks)

    print("\n" + "=" * 65)
    print(" STARTING SIMPLIFIED MEAN-VARIANCE OPTIMIZATION (MVO) TEST")
    print("=" * 65)
    print(f"  Target Universe:      Top {num_stocks} Stocks")
    print(f"  Lookback Window:      {lookback_years} Years")
    print(f"  Covariance Estimator: {cov_method} (PyPortfolioOpt)")
    print(f"  Return Estimator:     {return_method} (PyPortfolioOpt)")
    print(f"  Max Weight per Asset: {effective_max_weight * 100:.1f}%")
    print(f"  Risk-Free Rate:       {risk_free_rate * 100:.1f}%\n")

    dataset = load_dataset(num_stocks=num_stocks, lookback_years=lookback_years)
    prices = dataset["prices"]
    tickers = dataset["tickers"]

    print(f"Successfully loaded {len(tickers)} stocks over {len(prices)} trading days.")
    print(f"Date Range: {dataset['start_date']} to {dataset['end_date']}")

    # Calculate mu and Sigma via PyPortfolioOpt abstraction
    mu = estimate_returns(prices, method=return_method)
    cov = estimate_covariance(prices, method=cov_method)

    # 1. Max Sharpe Portfolio
    print("\nOptimizing Tangency Portfolio (Maximum Sharpe Ratio)...")
    max_sharpe = optimize_sharpe_ratio(
        mu=mu,
        cov=cov,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max_weight,
    )
    print_portfolio_summary("Tangency Portfolio (Max Sharpe)", max_sharpe)

    # 2. Minimum Variance Portfolio
    print("\nOptimizing Global Minimum Variance (GMV) Portfolio...")
    min_var = optimize_minimum_variance(
        cov=cov,
        mu=mu,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max_weight,
    )
    print_portfolio_summary("Global Minimum Variance Portfolio", min_var)

    # 3. Equal-Weighted Benchmark
    eq_weight = compute_equal_weighted_portfolio(
        tickers=tickers,
        mu=mu,
        cov=cov,
        risk_free_rate=risk_free_rate,
    )
    print_portfolio_summary("Equal-Weighted 1/N Benchmark", eq_weight)

    # 4. Efficient Frontier
    print("\nComputing Markowitz Efficient Frontier curve...")
    frontier = compute_efficient_frontier(
        mu=mu,
        cov=cov,
        num_points=30,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max_weight,
    )
    print(f"Computed {len(frontier['returns'])} points along the frontier.")

    # 5. Visualization Plot
    plot_path = plot_efficient_frontier(
        frontier=frontier,
        max_sharpe=max_sharpe,
        min_var=min_var,
        equal_weight=eq_weight,
        individual_mu=mu,
        individual_cov=cov,
    )
    print(f"\nPlot exported to: {plot_path}")

    # Summary Comparison
    print("\n" + "=" * 65)
    print(" PORTFOLIO STRATEGY COMPARISON")
    print("=" * 65)
    print(f"{'Strategy':<25} | {'Exp. Return':<12} | {'Volatility':<12} | {'Sharpe':<8} | {'Eff. N':<7}")
    print("-" * 65)
    for label, stats in [
        ("Max Sharpe Portfolio", max_sharpe),
        ("Min Variance Portfolio", min_var),
        ("Equal-Weighted (1/N)", eq_weight),
    ]:
        print(
            f"{label:<25} | {stats['expected_return']*100:10.2f}% | "
            f"{stats['volatility']*100:10.2f}% | {stats['sharpe_ratio']:8.3f} | {stats['effective_n_assets']:7.1f}"
        )
    print("=" * 65 + "\n")

    return {
        "max_sharpe": max_sharpe,
        "min_var": min_var,
        "equal_weight": eq_weight,
        "frontier": frontier,
        "plot_path": plot_path,
        "prices": prices,
        "effective_max_weight": effective_max_weight,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Simplified Mean-Variance Optimization (MVO) Test Runner")
    parser.add_argument(
        "--stocks",
        type=int,
        default=50,
        help="Number of top stocks to test (e.g. 20, 50, or 500 for full universe)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=3,
        help="Number of lookback years (default: 3)",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        help="Maximum allocation per single asset (e.g. 0.05 for 5%%). Defaults adaptively based on universe size.",
    )
    parser.add_argument(
        "--rf",
        type=float,
        default=0.03,
        help="Annualized risk-free rate (default: 0.03 = 3%)",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run walk-forward out-of-sample backtest across the 3-year historical dataset",
    )
    parser.add_argument(
        "--mc",
        action="store_true",
        help="Run forward Monte Carlo simulation on the Max Sharpe portfolio",
    )
    parser.add_argument(
        "--bl",
        action="store_true",
        help="Run Black-Litterman optimization incorporating investor views and confidence levels",
    )
    parser.add_argument(
        "--var",
        action="store_true",
        help="Run VAR forecasting (returns, momentum, volatility), Diebold-Yilmaz spillover, and CAPM benchmark",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_mvo_test(
        num_stocks=args.stocks,
        lookback_years=args.years,
        max_weight=args.max_weight,
        risk_free_rate=args.rf,
    )

    if args.backtest:
        from server.backtesting import run_walk_forward_mvo
        eff_max = results["effective_max_weight"]
        print("\n" + "=" * 65)
        print(" RUNNING WALK-FORWARD OUT-OF-SAMPLE BACKTEST (1-yr lookback, monthly rebalance)")
        print("=" * 65)
        prices = results["prices"]
        bt_max_sharpe = run_walk_forward_mvo(prices, strategy_type="max_sharpe", max_weight=eff_max)
        bt_min_var = run_walk_forward_mvo(prices, strategy_type="min_variance", max_weight=eff_max)
        bt_eq = run_walk_forward_mvo(prices, strategy_type="equal_weight", max_weight=eff_max)

        print(f"{'Strategy':<22} | {'CAGR':<8} | {'Volatility':<10} | {'Sharpe':<7} | {'Max DD':<8} | {'Calmar':<7}")
        print("-" * 75)
        for name, res in [
            ("Max Sharpe Walk-Fwd", bt_max_sharpe),
            ("Min Var Walk-Fwd", bt_min_var),
            ("Equal Weight Walk-Fwd", bt_eq),
        ]:
            m = res["metrics"]
            print(
                f"{name:<22} | {m['annualized_return']*100:6.2f}% | {m['annualized_volatility']*100:8.2f}% | "
                f"{m['sharpe_ratio']:7.2f} | {m['max_drawdown']*100:6.2f}% | {m['calmar_ratio']:7.2f}"
            )
        print("=" * 75 + "\n")

    if args.mc:
        from server.monte_carlo import run_monte_carlo_simulation, plot_monte_carlo_results
        from server.test_monte_carlo import print_monte_carlo_summary
        prices = results["prices"]
        mu = estimate_returns(prices)
        cov = estimate_covariance(prices)
        max_sharpe_stats = results["max_sharpe"]

        mc_res = run_monte_carlo_simulation(
            weights=max_sharpe_stats["weights"],
            mu=mu,
            cov=cov,
            num_simulations=10000,
            years=1.0,
        )
        print_monte_carlo_summary("Max Sharpe Portfolio (1-Year MC Projection)", mc_res, max_sharpe_stats)
        plot_path = plot_monte_carlo_results(mc_res, portfolio_name="Max Sharpe Portfolio (1-Year)")
        print(f"Monte Carlo plot saved to: {plot_path}\n")

    if args.bl:
        from server.test_black_litterman import run_black_litterman_test
        run_black_litterman_test(
            num_stocks=args.stocks,
            lookback_years=args.years,
            risk_free_rate=args.rf,
        )

    if args.var:
        from server.test_var import run_var_test
        run_var_test(
            num_stocks=args.stocks,
            lookback_years=args.years,
            risk_free_rate=args.rf,
        )
