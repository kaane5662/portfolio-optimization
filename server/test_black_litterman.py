"""Test and demonstration runner for Black-Litterman MVO integration.

Pure functional script demonstrating how investor insights and confidence levels
adjust market equilibrium returns and tilt Mean-Variance allocations.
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
    PortfolioStats,
)
from server.black_litterman import (
    optimize_black_litterman_mvo,
    InvestorView,
    BlackLittermanResult,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def parse_cli_views(
    view_strings: Sequence[str],
    rel_view_strings: Sequence[str],
) -> list[InvestorView]:
    """Parse user CLI view inputs into InvestorView dictionaries.

    Format for absolute views: 'TICKER=RETURN:CONFIDENCE' (e.g. 'NVDA=0.35:0.80')
    Format for relative views: 'ASSET_A-ASSET_B=MARGIN:CONFIDENCE' (e.g. 'GOOGL-MSFT=0.06:0.65')
    """
    views: list[InvestorView] = []

    for v_str in view_strings:
        try:
            # TICKER=RETURN:CONF
            ticker, rest = v_str.split("=")
            ret_str, conf_str = rest.split(":")
            views.append({
                "ticker": ticker.strip().upper(),
                "return_target": float(ret_str),
                "confidence": float(conf_str),
            })
        except Exception as exc:
            logging.warning("Could not parse absolute view '%s': %s", v_str, exc)

    for rv_str in rel_view_strings:
        try:
            pair, rest = rv_str.split("=")
            a, b = pair.split("-")
            margin_str, conf_str = rest.split(":")
            views.append({
                "asset_a": a.strip().upper(),
                "asset_b": b.strip().upper(),
                "relative_margin": float(margin_str),
                "confidence": float(conf_str),
            })
        except Exception as exc:
            logging.warning("Could not parse relative view '%s': %s", rv_str, exc)

    return views


def get_default_sample_views() -> list[InvestorView]:
    """Curated representative views reflecting high conviction investor insights."""
    return [
        {"ticker": "NVDA", "return_target": 0.40, "confidence": 0.80},
        {"ticker": "AAPL", "return_target": 0.25, "confidence": 0.70},
        {"asset_a": "GOOGL", "asset_b": "MSFT", "relative_margin": 0.08, "confidence": 0.65},
        {"asset_a": "XOM", "asset_b": "CVX", "relative_margin": 0.05, "confidence": 0.60},
    ]


def print_black_litterman_report(
    bl_res: BlackLittermanResult,
    hist_stats: PortfolioStats,
    top_k: int = 10,
) -> None:
    """Print comprehensive comparison between Historical MVO and Black-Litterman MVO."""
    print("\n" + "=" * 70)
    print(" BLACK-LITTERMAN INVESTOR INSIGHT & CONFIDENCE INTEGRATION")
    print("=" * 70)

    print("\nApplied Investor Views:")
    print("-" * 50)
    for idx, v in enumerate(bl_res["views_applied"]):
        print(f"  {idx + 1}. [{v['type'].upper()}] {v['description']:<40} (Confidence: {v['confidence']})")

    # 1. Expected Return Shifts
    print("\n" + "-" * 70)
    print(" 1. EXPECTED RETURN ADJUSTMENTS (Prior Equilibrium vs. BL Posterior)")
    print("-" * 70)
    print(f"{'Ticker':<8} | {'Prior Return (Pi)':<18} | {'BL Posterior Return':<20} | {'Shift (Delta)':<12}")
    print("-" * 70)

    delta_ret = bl_res["delta_returns"]
    # Sort tickers by largest absolute return shift
    top_shifted = delta_ret.abs().sort_values(ascending=False).index[:top_k]
    for t in top_shifted:
        prior_r = bl_res["prior_returns"][t]
        post_r = bl_res["posterior_returns"][t]
        shift = delta_ret[t]
        print(f"{t:<8} | {prior_r * 100:16.2f}% | {post_r * 100:18.2f}% | {shift * 100:+11.2f}%")

    # 2. Allocation Tilts
    print("\n" + "-" * 70)
    print(" 2. PORTFOLIO ALLOCATION TILTS (Weight Adjustments from Views)")
    print("-" * 70)
    tilts = bl_res["allocation_tilts"]
    if tilts:
        print(f"{'Ticker':<8} | {'BL Allocation':<15} | {'Weight Tilt (Change)':<20}")
        print("-" * 50)
        for t, tilt in list(tilts.items())[:top_k]:
            bl_w = bl_res["optimal_portfolio"]["weights"].get(t, 0.0)
            bar = ("+" if tilt > 0 else "-") * min(20, int(abs(tilt) * 200))
            print(f"{t:<8} | {bl_w * 100:13.2f}% | {tilt * 100:+10.2f}%  {bar}")
    else:
        print("  No substantial allocation shifts observed.")

    # 3. Strategy Comparison
    bl_stats = bl_res["optimal_portfolio"]
    print("\n" + "=" * 70)
    print(" PORTFOLIO STRATEGY COMPARISON")
    print("=" * 70)
    print(f"{'Strategy':<25} | {'Exp. Return':<12} | {'Volatility':<12} | {'Sharpe':<8} | {'Eff. N':<7}")
    print("-" * 70)
    print(
        f"{'Historical Baseline MVO':<25} | {hist_stats['expected_return']*100:10.2f}% | "
        f"{hist_stats['volatility']*100:10.2f}% | {hist_stats['sharpe_ratio']:8.3f} | {hist_stats['effective_n_assets']:7.1f}"
    )
    print(
        f"{'Black-Litterman MVO':<25} | {bl_stats['expected_return']*100:10.2f}% | "
        f"{bl_stats['volatility']*100:10.2f}% | {bl_stats['sharpe_ratio']:8.3f} | {bl_stats['effective_n_assets']:7.1f}"
    )
    print("=" * 70 + "\n")


def plot_black_litterman_analysis(
    bl_res: BlackLittermanResult,
    hist_weights: dict[str, float],
    output_path: str = "server/cache/black_litterman_analysis.png",
    top_n: int = 10,
) -> str:
    """Plot return shifts and allocation tilts comparing baseline and Black-Litterman."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, (ax_ret, ax_weights) = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Left Plot: Return shifts for top changed assets
    delta_ret = bl_res["delta_returns"]
    top_assets = list(delta_ret.abs().sort_values(ascending=False).index[:top_n])
    top_assets.reverse()

    y_pos = np.arange(len(top_assets))
    prior_vals = [bl_res["prior_returns"][t] * 100.0 for t in top_assets]
    post_vals = [bl_res["posterior_returns"][t] * 100.0 for t in top_assets]

    ax_ret.barh(y_pos - 0.2, prior_vals, height=0.4, color="gray", alpha=0.7, label="Market Prior (Pi)")
    ax_ret.barh(y_pos + 0.2, post_vals, height=0.4, color="#1f77b4", alpha=0.9, label="BL Posterior (Views+Confidence)")
    ax_ret.set_yticks(y_pos)
    ax_ret.set_yticklabels(top_assets, fontsize=10)
    ax_ret.set_xlabel("Annualized Expected Return (%)", fontsize=11)
    ax_ret.set_title("Expected Return Shift via Investor Insights", fontsize=12, pad=10)
    ax_ret.grid(True, linestyle="--", alpha=0.4)
    ax_ret.legend(loc="lower right", frameon=True)

    # 2. Right Plot: Weight comparison for active assets
    bl_weights = bl_res["optimal_portfolio"]["weights"]
    combined_tickers = set(list(bl_weights.keys())[:top_n] + list(hist_weights.keys())[:top_n])
    sorted_tickers = sorted(list(combined_tickers), key=lambda x: bl_weights.get(x, 0.0), reverse=True)[:top_n]
    sorted_tickers.reverse()

    y_pos_w = np.arange(len(sorted_tickers))
    h_w = [hist_weights.get(t, 0.0) * 100.0 for t in sorted_tickers]
    b_w = [bl_weights.get(t, 0.0) * 100.0 for t in sorted_tickers]

    ax_weights.barh(y_pos_w - 0.2, h_w, height=0.4, color="#ff7f0e", alpha=0.7, label="Baseline MVO Weight")
    ax_weights.barh(y_pos_w + 0.2, b_w, height=0.4, color="#2ca02c", alpha=0.9, label="BL Optimized Weight")
    ax_weights.set_yticks(y_pos_w)
    ax_weights.set_yticklabels(sorted_tickers, fontsize=10)
    ax_weights.set_xlabel("Portfolio Weight (%)", fontsize=11)
    ax_weights.set_title("Portfolio Allocation Tilts", fontsize=12, pad=10)
    ax_weights.grid(True, linestyle="--", alpha=0.4)
    ax_weights.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def run_black_litterman_test(
    num_stocks: int = 50,
    lookback_years: int = 3,
    custom_views: Optional[Sequence[str]] = None,
    custom_rel_views: Optional[Sequence[str]] = None,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
) -> BlackLittermanResult:
    """Execute end-to-end Black-Litterman optimization test."""
    dataset = load_dataset(num_stocks=num_stocks, lookback_years=lookback_years)
    prices = dataset["prices"]

    hist_mu = estimate_returns(prices, method="mean")
    cov = estimate_covariance(prices, method="ledoit_wolf")

    effective_max = max(0.05, 3.0 / num_stocks)

    # 1. Historical baseline MVO
    hist_mvo = optimize_sharpe_ratio(
        mu=hist_mu,
        cov=cov,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max,
    )

    # 2. Parse views or use sample investor insights
    if custom_views or custom_rel_views:
        views = parse_cli_views(custom_views or [], custom_rel_views or [])
    else:
        views = get_default_sample_views()

    # 3. Execute Black-Litterman MVO integration
    bl_res = optimize_black_litterman_mvo(
        cov=cov,
        views=views,
        tau=tau,
        risk_free_rate=risk_free_rate,
        max_weight=effective_max,
        strategy="max_sharpe",
    )

    # 4. Display Report
    print_black_litterman_report(bl_res, hist_mvo)

    # 5. Export Plot
    plot_path = plot_black_litterman_analysis(
        bl_res=bl_res,
        hist_weights=hist_mvo["weights"],
    )
    print(f"Black-Litterman analysis chart saved to: {plot_path}\n")

    return bl_res


def parse_args():
    parser = argparse.ArgumentParser(description="Black-Litterman Portfolio Optimization Runner")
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
        help="Lookback window in years for covariance matrix (default: 3)",
    )
    parser.add_argument(
        "--view",
        action="append",
        dest="views",
        help="Absolute view: TICKER=RETURN:CONFIDENCE (e.g. --view NVDA=0.35:0.80)",
    )
    parser.add_argument(
        "--rel-view",
        action="append",
        dest="rel_views",
        help="Relative view: ASSET_A-ASSET_B=MARGIN:CONFIDENCE (e.g. --rel-view GOOGL-MSFT=0.06:0.65)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.05,
        help="Black-Litterman prior uncertainty scalar tau (default: 0.05)",
    )
    parser.add_argument(
        "--rf",
        type=float,
        default=0.03,
        help="Annualized risk-free rate (default: 0.03 = 3%)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_black_litterman_test(
        num_stocks=args.stocks,
        lookback_years=args.years,
        custom_views=args.views,
        custom_rel_views=args.rel_views,
        tau=args.tau,
        risk_free_rate=args.rf,
    )
