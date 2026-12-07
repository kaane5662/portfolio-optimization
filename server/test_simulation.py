"""Test and demonstration runner for Master Portfolio Simulation.

Runs full walk-forward backtest from 2015 to present using data from 2013,
combining MVO, VAR, Diebold-Yilmaz, Black-Litterman, and Monte Carlo,
with dynamic bearish reallocation, customizable budget, and projection verification.
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
import pandas as pd

# Add current workspace to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.simulation import (
    run_portfolio_simulation,
    plot_simulation_report,
    SimulationReport,
    SELECTED_20_TICKERS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def print_simulation_executive_summary(report: SimulationReport, show_recent_steps: int = 12) -> None:
    """Print clean executive summary and recent trade logs."""
    init_b = report["initial_budget"]
    final_v = report["final_portfolio_value"]
    net_profit = report["total_net_profit"]
    tot_ret = report["total_return_pct"]

    print("\n" + "=" * 80)
    print(" MASTER SIMULATION RESULTS: COMBINED QUANTITATIVE PORTFOLIO ENGINE")
    print("=" * 80)
    print(f"  Curated 20 Assets:     {', '.join(SELECTED_20_TICKERS[:10])}")
    print(f"                         {', '.join(SELECTED_20_TICKERS[10:])}")
    print(f"  Historical Baseline:   Data starting from 2013")
    print(f"  Active Trading Period: {report['dates'][0]} to {report['dates'][-1]}")
    print(f"  Total Rebalance Steps: {len(report['rebalance_history'])} Months")

    print("\n" + "-" * 80)
    print(" 1. FINANCIAL BOTTOM LINE & BUDGET PERFORMANCE")
    print("-" * 80)
    print(f"  Starting Budget:             ${init_b:12,.2f}")
    print(f"  Final Portfolio Value:       ${final_v:12,.2f}")
    print(f"  Total Net Profit Made:       ${net_profit:12,.2f}  ({tot_ret:+.2f}%)")
    print(f"  Annualized Return (CAGR):     {report['annualized_return_cagr']:11.2f}%")
    print(f"  Annualized Volatility:        {report['annualized_volatility']:11.2f}%")
    print(f"  Sharpe Ratio (Rf=3.0%):       {report['sharpe_ratio']:11.3f}")
    print(f"  Sortino Ratio:                {report['sortino_ratio']:11.3f}")
    print(f"  Maximum Drawdown:             {report['max_drawdown_pct']:11.2f}%")
    print(f"  Calmar Ratio:                 {report['calmar_ratio']:11.3f}")

    print("\n" + "-" * 80)
    print(" 2. BENCHMARK COMPARISON: S&P 500 (SPY)")
    print("-" * 80)
    bm_v = report["benchmark_final_value"]
    bm_prof = report["benchmark_total_profit"]
    print(f"  S&P 500 Final Value:         ${bm_v:12,.2f}")
    print(f"  S&P 500 Net Profit:          ${bm_prof:12,.2f}  ({report['benchmark_return_pct']:+.2f}%)")
    print(f"  S&P 500 CAGR:                 {report['benchmark_cagr']:11.2f}%")
    print(f"  S&P 500 Max Drawdown:         {report['benchmark_max_drawdown_pct']:11.2f}%")
    print(f"  S&P 500 Sharpe Ratio:         {report['benchmark_sharpe']:11.3f}")
    print(f"  Excess Alpha Generated:      {report['alpha_over_benchmark_pct']:+11.2f}% (Annualized Alpha)")

    print("\n" + "-" * 80)
    print(" 3. PROJECTION ACCURACY & PREDICTIVE VERIFICATION")
    print("-" * 80)
    print(f"  Directional Prediction Hit Rate: {report['directional_accuracy_pct']:.1f}%")
    print(f"  Monthly Win Rate (Profitable):   {report['win_rate_pct']:.1f}%")
    print(f"  Projection Correlation:          {report['projection_correlation']:+.3f}")
    print(f"  Mean Absolute Forecast Error:     {report['projection_mae_pct']:.2f}% per month")

    print("\n" + "-" * 80)
    print(f" 4. RECENT REBALANCE STEPS & ACCURACY (LAST {show_recent_steps} MONTHS)")
    print("-" * 80)
    print(
        f"{'Step':<5} | {'Date':<10} | {'Port. Value':<12} | {'Mo. Profit':<11} | "
        f"{'Projected':<10} | {'Actual':<9} | {'Error':<8} | {'Cash %':<7} | {'Dir':<4}"
    )
    print("-" * 80)

    recent_history = report["rebalance_history"][-show_recent_steps:]
    for step in recent_history:
        dir_icon = "[OK]" if step["directional_accuracy"] else "[X] "
        print(
            f"{step['step_index']:<5} | {step['date']:<10} | ${step['portfolio_value_end']:10,.0f} | "
            f"${step['monthly_profit_dollar']:+9,.0f} | {step['projected_monthly_return_pct']:+8.2f}% | "
            f"{step['actual_monthly_return_pct']:+7.2f}% | {step['projection_error_pct']:+6.2f}% | "
            f"{step['cash_allocation_pct']:5.1f}% | {dir_icon}"
        )

    print("=" * 80 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Master Portfolio Walk-Forward Simulation Runner")
    parser.add_argument(
        "--budget",
        type=float,
        default=10000.0,
        help="Starting portfolio budget / investment capital in dollars (default: 10000.0)",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2015,
        help="Start year of active trading simulation (default: 2015, uses 2013-2015 as initial lookback)",
    )
    parser.add_argument(
        "--rebalance-days",
        type=int,
        default=21,
        help="Trading days between rebalances (default: 21 = ~1 month)",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=12,
        help="Number of recent rebalance periods to print in the trade table (default: 12)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    report = run_portfolio_simulation(
        initial_budget=args.budget,
        start_year=args.start_year,
        rebalance_frequency_days=args.rebalance_days,
    )

    print_simulation_executive_summary(report, show_recent_steps=args.recent)

    plot_path = plot_simulation_report(report)
    print(f"Comprehensive 4-panel visual report exported to: {plot_path}\n")
