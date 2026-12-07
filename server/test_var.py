"""Test and demonstration runner for VAR modeling, Diebold-Yilmaz index, and CAPM integration.

Pure functional script executing:
1. Multi-feature VAR forecasts (Returns, Momentum, Volatility).
2. Diebold-Yilmaz (2012) Volatility Spillover Index and Connectedness.
3. CAPM benchmarking and alpha calculation.
4. Black-Litterman MVO integration using VAR forecasts as dynamic views.
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add current workspace to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from server.data_loader import load_dataset
from server.mvo import estimate_returns, estimate_covariance, optimize_sharpe_ratio
from server.var import (
    run_var_black_litterman_pipeline,
    VARBlackLittermanIntegration,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def print_var_results_table(
    integration: VARBlackLittermanIntegration,
    top_k: int = 10,
) -> None:
    """Print formatted tables of VAR forecasts, Diebold-Yilmaz index, and CAPM metrics."""
    var_preds = integration["var_forecasts"]["asset_predictions"]
    dy = integration["diebold_yilmaz"]
    bl = integration["bl_result"]

    print("\n" + "=" * 78)
    print(" 1. VECTOR AUTOREGRESSIVE (VAR) FORECASTS VS. CAPM BENCHMARK")
    print("=" * 78)
    print(
        f"{'Ticker':<8} | {'VAR Return':<11} | {'CAPM Return':<12} | {'VAR Alpha':<11} | "
        f"{'Proj. Vol':<10} | {'Proj. Mom':<10} | {'Confidence':<10}"
    )
    print("-" * 78)

    # Sort by absolute VAR Alpha
    sorted_preds = var_preds.sort_values(by="var_alpha", key=abs, ascending=False)
    for ticker, row in sorted_preds.iloc[:top_k].iterrows():
        print(
            f"{ticker:<8} | {row['var_expected_return']*100:9.2f}% | "
            f"{row['capm_expected_return']*100:10.2f}% | "
            f"{row['var_alpha']*100:+9.2f}% | "
            f"{row['var_projected_volatility']*100:8.2f}% | "
            f"{row['var_momentum']*100:+8.2f}% | "
            f"{row['confidence']*100:8.1f}%"
        )

    print("\n" + "=" * 78)
    print(f" 2. DIEBOLD-YILMAZ (2012) VOLATILITY CONNECTEDNESS (TSI: {dy['total_spillover_index']:.2f}%)")
    print("=" * 78)
    print(f"  Total Spillover Index (TSI): {dy['total_spillover_index']:.2f}% of variance explained by cross-market shocks")
    print("\n  Top Volatility Transmitters (Systemic Risk Drivers):")
    for idx, t in enumerate(dy["top_transmitters"]):
        net_val = dy["net_spillovers"][t]
        to_val = dy["to_spillovers"][t]
        from_val = dy["from_spillovers"][t]
        print(f"    {idx+1}. {t:<6} : Net +{net_val:5.2f}%  (Transmitted: {to_val:5.2f}% | Received: {from_val:5.2f}%)")

    print("\n  Top Volatility Receivers (Shock Absorbers / Safe Havens):")
    for idx, t in enumerate(dy["top_receivers"]):
        net_val = dy["net_spillovers"][t]
        to_val = dy["to_spillovers"][t]
        from_val = dy["from_spillovers"][t]
        print(f"    {idx+1}. {t:<6} : Net {net_val:5.2f}%  (Transmitted: {to_val:5.2f}% | Received: {from_val:5.2f}%)")

    print("\n" + "=" * 78)
    print(" 3. BLACK-LITTERMAN MVO INTEGRATION (DRIVEN BY VAR & DY)")
    print("=" * 78)
    print("  Generated Investor Views from VAR Forecasts:")
    for idx, v in enumerate(integration["views_generated"]):
        t = v.get("ticker", "")
        ret = v.get("return_target", 0.0)
        conf = v.get("confidence", 0.0)
        print(f"    {idx+1}. View on {t:<6} : Expected Return = {ret*100:+.2f}% (Confidence: {conf*100:.1f}%)")

    print("\n  Portfolio Allocation Tilts (BL-VAR vs. Prior Market Equilibrium):")
    tilts = bl["allocation_tilts"]
    for idx, (t, tilt) in enumerate(list(tilts.items())[:top_k]):
        w = bl["optimal_portfolio"]["weights"].get(t, 0.0)
        bar = ("+" if tilt > 0 else "-") * min(20, int(abs(tilt) * 200))
        print(f"    {idx+1:2d}. {t:<6} | Final Weight: {w*100:5.2f}% | Shift: {tilt*100:+6.2f}%  {bar}")

    opt = bl["optimal_portfolio"]
    print("\n  Optimized Portfolio Metrics:")
    print(f"    Expected Annualized Return:  {opt['expected_return']*100:.2f}%")
    print(f"    Annualized Volatility:       {opt['volatility']*100:.2f}%")
    print(f"    Sharpe Ratio (Rf=3.0%):      {opt['sharpe_ratio']:.3f}")
    print(f"    Effective Number of Assets:  {opt['effective_n_assets']:.1f}")
    print("=" * 78 + "\n")


def plot_var_diebold_yilmaz_analysis(
    integration: VARBlackLittermanIntegration,
    output_path: str = "server/cache/var_diebold_yilmaz_analysis.png",
    top_n: int = 10,
) -> str:
    """Generate three-panel visualization:

    1. Diebold-Yilmaz Net Spillovers (Transmitters vs. Receivers)
    2. Expected Return Attribution: CAPM vs. VAR Forecast vs. Black-Litterman
    3. Portfolio Allocation Tilts from VAR+BL MVO
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, (ax_spill, ax_returns, ax_weights) = plt.subplots(1, 3, figsize=(18, 6))

    dy = integration["diebold_yilmaz"]
    var_preds = integration["var_forecasts"]["asset_predictions"]
    bl = integration["bl_result"]

    # 1. Panel 1: Diebold-Yilmaz Net Spillover
    net_spill = dy["net_spillovers"].sort_values()
    display_assets = list(net_spill.index[:5]) + list(net_spill.index[-5:])
    display_vals = [net_spill[t] for t in display_assets]
    colors_spill = ["#2ca02c" if v < 0 else "#d62728" for v in display_vals]

    y_pos_spill = np.arange(len(display_assets))
    ax_spill.barh(y_pos_spill, display_vals, color=colors_spill, alpha=0.85)
    ax_spill.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax_spill.set_yticks(y_pos_spill)
    ax_spill.set_yticklabels(display_assets, fontsize=10)
    ax_spill.set_xlabel("Net Volatility Spillover (%)", fontsize=11)
    ax_spill.set_title(f"Diebold-Yilmaz Spillover\n(TSI: {dy['total_spillover_index']:.1f}%)", fontsize=12, pad=10)
    ax_spill.grid(True, linestyle="--", alpha=0.4)

    # 2. Panel 2: Returns (CAPM vs VAR vs BL)
    top_alpha_assets = list(var_preds.sort_values(by="var_alpha", key=abs, ascending=False).index[:top_n])
    top_alpha_assets.reverse()
    y_pos_ret = np.arange(len(top_alpha_assets))

    capm_vals = [var_preds.loc[t, "capm_expected_return"] * 100.0 for t in top_alpha_assets]
    var_vals = [var_preds.loc[t, "var_expected_return"] * 100.0 for t in top_alpha_assets]
    bl_vals = [bl["posterior_returns"].get(t, 0.0) * 100.0 for t in top_alpha_assets]

    ax_returns.barh(y_pos_ret - 0.25, capm_vals, height=0.25, color="gray", alpha=0.7, label="CAPM Expected")
    ax_returns.barh(y_pos_ret, var_vals, height=0.25, color="#1f77b4", alpha=0.85, label="VAR Forecast")
    ax_returns.barh(y_pos_ret + 0.25, bl_vals, height=0.25, color="#2ca02c", alpha=0.9, label="BL Posterior")
    ax_returns.set_yticks(y_pos_ret)
    ax_returns.set_yticklabels(top_alpha_assets, fontsize=10)
    ax_returns.set_xlabel("Expected Return (%)", fontsize=11)
    ax_returns.set_title("Expected Return Benchmark\n(CAPM vs. VAR vs. BL)", fontsize=12, pad=10)
    ax_returns.grid(True, linestyle="--", alpha=0.4)
    ax_returns.legend(loc="lower right", fontsize=9, frameon=True)

    # 3. Panel 3: Portfolio Allocation Tilts
    tilts = bl["allocation_tilts"]
    tilt_assets = list(tilts.keys())[:top_n]
    tilt_assets.reverse()
    tilt_vals = [tilts[t] * 100.0 for t in tilt_assets]
    colors_tilt = ["#2ca02c" if v > 0 else "#d62728" for v in tilt_vals]

    y_pos_tilt = np.arange(len(tilt_assets))
    ax_weights.barh(y_pos_tilt, tilt_vals, color=colors_tilt, alpha=0.85)
    ax_weights.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax_weights.set_yticks(y_pos_tilt)
    ax_weights.set_yticklabels(tilt_assets, fontsize=10)
    ax_weights.set_xlabel("Allocation Shift (% Weight)", fontsize=11)
    ax_weights.set_title("MVO Allocation Tilts\n(Driven by VAR Views)", fontsize=12, pad=10)
    ax_weights.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def run_var_test(
    num_stocks: int = 50,
    lookback_years: int = 3,
    lags: int = 2,
    forecast_days: int = 21,
    top_k_views: int = 8,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
) -> VARBlackLittermanIntegration:
    """Execute end-to-end VAR test pipeline."""
    dataset = load_dataset(num_stocks=num_stocks, lookback_years=lookback_years)
    prices = dataset["prices"]
    cov = estimate_covariance(prices, method="ledoit_wolf")

    effective_max = max(0.05, 3.0 / num_stocks)

    integration = run_var_black_litterman_pipeline(
        prices=prices,
        cov=cov,
        lags=lags,
        forecast_horizon_days=forecast_days,
        top_k_views=top_k_views,
        tau=tau,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max,
        strategy="max_sharpe",
    )

    print_var_results_table(integration)

    plot_path = plot_var_diebold_yilmaz_analysis(integration)
    print(f"Analysis chart exported to: {plot_path}\n")

    return integration


def parse_args():
    parser = argparse.ArgumentParser(description="VAR Forecasting & Diebold-Yilmaz Connectedness Runner")
    parser.add_argument(
        "--stocks",
        type=int,
        default=50,
        help="Number of stocks in universe (default: 50)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=3,
        help="Lookback window in years for data (default: 3)",
    )
    parser.add_argument(
        "--lags",
        type=int,
        default=2,
        help="VAR model lag order (default: 2)",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=21,
        help="Forward forecast horizon in trading days (default: 21 = 1 month)",
    )
    parser.add_argument(
        "--views",
        type=int,
        default=8,
        help="Number of top VAR conviction views to feed into Black-Litterman (default: 8)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.05,
        help="Black-Litterman tau scalar (default: 0.05)",
    )
    parser.add_argument(
        "--rf",
        type=float,
        default=0.03,
        help="Risk-free rate (default: 0.03)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_var_test(
        num_stocks=args.stocks,
        lookback_years=args.years,
        lags=args.lags,
        forecast_days=args.forecast_days,
        top_k_views=args.views,
        tau=args.tau,
        risk_free_rate=args.rf,
    )
