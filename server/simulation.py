"""Master Portfolio Simulation and Walk-Forward Backtesting Engine.

Integrates all created quantitative components in a pure functional pipeline:
1. Mean-Variance Optimization (MVO with Ledoit-Wolf shrinkage).
2. Vector Autoregressive (VAR) forecasting (Returns, Momentum, Volatility).
3. Diebold-Yilmaz (2012) Volatility Spillover Index and Connectedness.
4. Black-Litterman model with confidence weighting and market equilibrium priors.
5. Monte Carlo forward trajectory projection (VaR 5%, CVaR 5%, Directional Momentum).
6. Dynamic Bearish Reallocation / Hedging / Selling with cash preservation buffers.
7. Budget tracking, trade logging, and projection vs. actual price verification.
"""

from __future__ import annotations

import os
import sys
import logging
from datetime import datetime
from typing import TypedDict, Sequence, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from server.data_loader import clean_price_data
from server.mvo import (
    estimate_returns,
    estimate_covariance,
    optimize_sharpe_ratio,
    optimize_minimum_variance,
    PortfolioStats,
)
from server.var import (
    compute_asset_features,
    predict_asset_dynamics_var,
    compute_diebold_yilmaz_index,
    calculate_capm_metrics,
    generate_bl_views_from_var,
    DieboldYilmazSummary,
)
from server.black_litterman import optimize_black_litterman_mvo
from server.monte_carlo import run_monte_carlo_simulation, MonteCarloResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# Curated, highly liquid, diversified 20-stock universe across all core sectors
SELECTED_20_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",  # Tech & Communication
    "JPM", "V",                               # Financials
    "UNH", "JNJ", "MRK", "ABBV",              # Healthcare
    "XOM", "CVX",                             # Energy
    "PG", "KO", "PEP", "COST",                # Consumer Staples
    "HD", "MCD",                              # Consumer Discretionary
    "CAT",                                    # Industrials
]


class RebalanceStepRecord(TypedDict):
    step_index: int
    date: str
    portfolio_value_start: float
    portfolio_value_end: float
    monthly_profit_dollar: float
    actual_monthly_return_pct: float
    projected_monthly_return_pct: float
    projection_error_pct: float
    directional_accuracy: bool  # True if sign of actual matches projected
    directional_bias: str      # 'BULLISH', 'NEUTRAL', 'BEARISH'
    tsi_spillover_pct: float
    var_5_pct: float
    cvar_5_pct: float
    cash_allocation_pct: float
    holdings: dict[str, float]


class SimulationReport(TypedDict):
    initial_budget: float
    final_portfolio_value: float
    total_net_profit: float
    total_return_pct: float
    annualized_return_cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    win_rate_pct: float
    projection_mae_pct: float
    projection_correlation: float
    directional_accuracy_pct: float
    benchmark_final_value: float
    benchmark_total_profit: float
    benchmark_return_pct: float
    benchmark_cagr: float
    benchmark_max_drawdown_pct: float
    benchmark_sharpe: float
    alpha_over_benchmark_pct: float
    rebalance_history: list[RebalanceStepRecord]
    equity_series: pd.Series
    benchmark_equity_series: pd.Series
    dates: list[str]


# ---------------------------------------------------------------------------
# 1. Historical Data Loading with Cache (2013 to Present)
# ---------------------------------------------------------------------------

def load_simulation_dataset(
    tickers: Sequence[str] = SELECTED_20_TICKERS,
    start_date: str = "2013-01-01",
    end_date: Optional[str] = None,
    cache_path: str = "server/cache/simulation_20_stocks_2013_now.csv.gz",
    benchmark_ticker: str = "SPY",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load historical adjusted close prices for the 20 assets + SPY benchmark

    from start_date (2013) to end_date with local gzip caching.
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    all_symbols = list(tickers) + [benchmark_ticker]

    if os.path.exists(cache_path):
        try:
            cached_df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if all(s in cached_df.columns for s in all_symbols):
                logging.info("Loaded cached simulation dataset from %s (%d rows)", cache_path, len(cached_df))
                prices_assets = cached_df[list(tickers)].dropna()
                benchmark = cached_df[benchmark_ticker].reindex(prices_assets.index).ffill().bfill()
                return prices_assets, benchmark
        except Exception as exc:
            logging.warning("Could not read simulation cache: %s. Re-downloading.", exc)

    logging.info("Downloading historical prices for 20 assets + %s from %s to %s...", benchmark_ticker, start_date, end_date)
    download_str = " ".join(all_symbols)
    raw_data = yf.download(
        tickers=download_str,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if "Close" in raw_data.columns:
        close_df = raw_data["Close"]
    else:
        close_df = raw_data

    # Remove duplicate columns if any
    close_df = close_df.loc[:, ~close_df.columns.duplicated()]

    cleaned = clean_price_data(close_df, min_history_pct=0.90)

    # Save to cache
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    try:
        cleaned.to_csv(cache_path, compression="gzip")
        logging.info("Cached simulation prices to %s", cache_path)
    except Exception as exc:
        logging.warning("Failed to save simulation cache: %s", exc)

    prices_assets = cleaned[[t for t in tickers if t in cleaned.columns]]
    benchmark = cleaned[benchmark_ticker] if benchmark_ticker in cleaned.columns else prices_assets.mean(axis=1)

    return prices_assets, benchmark


# ---------------------------------------------------------------------------
# 2. Dynamic Bearish Reallocation and Risk Policy
# ---------------------------------------------------------------------------

def determine_dynamic_allocation_policy(
    mc_result: MonteCarloResult,
    dy_summary: DieboldYilmazSummary,
    bl_weights: dict[str, float],
    min_var_weights: dict[str, float],
    max_equity_weight: float = 0.15,
) -> tuple[dict[str, float], float, str]:
    """Pure decision rule combining:

    - Monte Carlo Directional Drift (prob_profit, directional_bias)
    - Diebold-Yilmaz Systemic Connectedness (Total Spillover Index TSI)
    - Asset-level Net Spillovers (Transmitters vs. Shock Absorber Receivers)

    Returns:
    (equity_weights, cash_buffer_fraction, regime_label)
    """
    dm = mc_result["direction_metrics"]
    rm = mc_result["risk_metrics"]
    tsi = dy_summary["total_spillover_index"]

    bias = dm["directional_bias"]
    prob_profit = dm["prob_profit_pct"]
    var_5 = rm["var_5_pct"]

    # 1. Identify Shock Absorbers (safe havens) and Systemic Transmitters
    net_spills = dy_summary["net_spillovers"]
    top_receivers = dy_summary["top_receivers"]
    top_transmitters = dy_summary["top_transmitters"]

    # 2. Decision Logic
    if bias == "BEARISH" or prob_profit < 45.0 or tsi >= 65.0 or var_5 > 8.0:
        # Severe Bearish / Crisis Contagion:
        # 1. Raise 40% - 60% cash buffer.
        # 2. Reallocate remaining equity purely into Global Minimum Variance & Safe Havens.
        # 3. Completely eliminate high systemic volatility transmitters.
        regime = "BEARISH (DEFENSIVE CASH & SAFE HAVENS)"
        cash_fraction = 0.45

        # Base equity on Minimum Variance
        base_weights = {k: v for k, v in min_var_weights.items()}

        # Eliminate top transmitters
        for t in top_transmitters[:3]:
            base_weights[t] = 0.0

        # Overweight top shock absorbers (safe havens)
        for r in top_receivers:
            base_weights[r] = base_weights.get(r, 0.0) + 0.03

    elif tsi >= 50.0 or bias == "NEUTRAL" or prob_profit < 55.0:
        # Moderate Risk / Neutral Drift:
        # 1. Hold 15% cash buffer.
        # 2. 50/50 blend between Black-Litterman Max Sharpe and Min Variance.
        regime = "NEUTRAL (BALANCED BL-MVO & 15% CASH)"
        cash_fraction = 0.15

        all_keys = set(bl_weights.keys()).union(set(min_var_weights.keys()))
        base_weights = {}
        for k in all_keys:
            base_weights[k] = 0.5 * bl_weights.get(k, 0.0) + 0.5 * min_var_weights.get(k, 0.0)

    else:
        # Bullish Growth Regime:
        # 1. 0% cash (100% invested).
        # 2. Follow Black-Litterman Max Sharpe portfolio driven by VAR convictions.
        regime = "BULLISH (100% BL-VAR MAX SHARPE)"
        cash_fraction = 0.0
        base_weights = {k: v for k, v in bl_weights.items()}

    # Normalize equity weights to sum to (1.0 - cash_fraction)
    total_w = sum(base_weights.values())
    equity_target = 1.0 - cash_fraction

    if total_w > 1e-6:
        normalized_weights = {
            t: float(np.clip((w / total_w) * equity_target, 0.0, max_equity_weight))
            for t, w in base_weights.items()
        }
        # Re-scale to exactly equity_target
        sum_norm = sum(normalized_weights.values())
        if sum_norm > 1e-6:
            scaling = equity_target / sum_norm
            normalized_weights = {t: float(w * scaling) for t, w in normalized_weights.items()}
    else:
        normalized_weights = {}

    return normalized_weights, cash_fraction, regime


# ---------------------------------------------------------------------------
# 3. Master Walk-Forward Simulation Loop (2015 to Present)
# ---------------------------------------------------------------------------

def run_portfolio_simulation(
    initial_budget: float = 10000.0,
    start_year: int = 2015,
    end_date_str: Optional[str] = None,
    rebalance_frequency_days: int = 21,
    history_start_date: str = "2013-01-01",
    transaction_cost_bps: float = 10.0,
    risk_free_rate: float = 0.03,
) -> SimulationReport:
    """Master pure functional simulation:

    - Historical baseline from 2013 to start_year.
    - Steps forward monthly from start_year to end_date.
    - Every month:
      1. Uses data from 2013 up to date t.
      2. Computes VAR forecasts (returns, momentum, volatility).
      3. Computes Diebold-Yilmaz Spillover Index (TSI and Net Spillovers).
      4. Optimizes Black-Litterman & Min Variance MVO.
      5. Runs Monte Carlo simulation projecting next month.
      6. Applies bearish reallocation / cash hedging policy.
      7. Trades into new allocations with transaction costs.
      8. Steps forward 21 days in actual historical market prices.
      9. Verifies projected return vs. actual realized return.
    """
    prices_all, benchmark_all = load_simulation_dataset(
        start_date=history_start_date,
        end_date=end_date_str,
    )

    tickers = list(prices_all.columns)
    dates = prices_all.index
    total_bars = len(prices_all)

    # Locate start index for simulation (first trading day in start_year)
    start_dt = pd.Timestamp(f"{start_year}-01-01")
    valid_start_indices = np.where(dates >= start_dt)[0]
    if len(valid_start_indices) == 0:
        raise ValueError(f"Start year {start_year} is beyond available data range ({dates[-1]}).")

    start_idx = int(valid_start_indices[0])
    logging.info(
        "Starting simulation at index %d (%s) with %d lookback days from %s",
        start_idx,
        str(dates[start_idx])[:10],
        start_idx,
        history_start_date,
    )

    # State variables
    portfolio_value = float(initial_budget)
    benchmark_value = float(initial_budget)
    current_shares = {t: 0.0 for t in tickers}
    current_cash = float(initial_budget)

    cost_fraction = transaction_cost_bps / 10000.0

    rebalance_history: list[RebalanceStepRecord] = []
    equity_curve: list[float] = [portfolio_value]
    benchmark_curve: list[float] = [benchmark_value]
    tracking_dates: list[str] = [str(dates[start_idx])[:10]]

    # Step through time in blocks of rebalance_frequency_days (1 month)
    step_num = 0
    for t_idx in range(start_idx, total_bars - 1, rebalance_frequency_days):
        next_t_idx = min(t_idx + rebalance_frequency_days, total_bars - 1)
        current_date_str = str(dates[t_idx])[:10]

        # 1. Historical data up to date t (from 2013)
        in_sample_prices = prices_all.iloc[: t_idx + 1]

        # Current spot prices
        spot_prices = in_sample_prices.iloc[-1]

        # 2. Covariance with Ledoit-Wolf shrinkage
        cov = estimate_covariance(in_sample_prices, method="ledoit_wolf")

        # 3. VAR Multi-Feature Predictions
        var_res = predict_asset_dynamics_var(in_sample_prices, lags=2, forecast_horizon_days=rebalance_frequency_days)

        # 4. Diebold-Yilmaz Connectedness
        _, _, vol_df = compute_asset_features(in_sample_prices)
        dy_res = compute_diebold_yilmaz_index(vol_df, lags=2, horizon=10)

        # 5. CAPM Benchmarking
        returns_df = in_sample_prices.pct_change().dropna()
        capm_df = calculate_capm_metrics(returns_df, risk_free_rate=risk_free_rate)

        # 6. Generate Black-Litterman Views & Posterior Estimates
        combined_preds = var_res["asset_predictions"].join(capm_df[["capm_expected_return", "beta"]])
        combined_preds["var_alpha"] = combined_preds["var_expected_return"] - combined_preds["capm_expected_return"]

        views = generate_bl_views_from_var(combined_preds, capm_df, dy_summary=dy_res, top_k_views=8)

        bl_res = optimize_black_litterman_mvo(
            cov=cov,
            views=views,
            risk_free_rate=risk_free_rate,
            max_weight=0.15,
            strategy="max_sharpe",
        )

        min_var_res = optimize_minimum_variance(
            cov=cov,
            risk_free_rate=risk_free_rate,
            max_weight=0.15,
        )

        # 7. Monte Carlo Simulation: project next month (21 days)
        mc_res = run_monte_carlo_simulation(
            weights=bl_res["optimal_portfolio"]["weights"],
            mu=bl_res["posterior_returns"],
            cov=bl_res["posterior_cov"],
            initial_investment=portfolio_value,
            num_simulations=5000,
            days=rebalance_frequency_days,
            seed=42 + step_num,
        )

        projected_monthly_return_pct = mc_res["risk_metrics"]["expected_return_pct"]

        # 8. Dynamic Allocation & Bearish Reallocation Decision
        target_weights, target_cash_pct, regime = determine_dynamic_allocation_policy(
            mc_result=mc_res,
            dy_summary=dy_res,
            bl_weights=bl_res["optimal_portfolio"]["weights"],
            min_var_weights=min_var_res["weights"],
        )

        # 9. Execute Rebalance & Deduct Transaction Costs
        # Calculate current equity value before rebalancing
        val_before = current_cash + sum(current_shares[t] * spot_prices[t] for t in tickers)

        target_dollars = {t: val_before * target_weights.get(t, 0.0) for t in tickers}
        current_dollars = {t: current_shares[t] * spot_prices[t] for t in tickers}

        turnover_dollars = sum(abs(target_dollars[t] - current_dollars[t]) for t in tickers)
        rebalance_cost = turnover_dollars * cost_fraction

        net_val_after_cost = val_before - rebalance_cost

        # Set new shares and cash
        current_cash = net_val_after_cost * target_cash_pct
        for t in tickers:
            alloc_dollar = net_val_after_cost * target_weights.get(t, 0.0)
            current_shares[t] = alloc_dollar / spot_prices[t] if spot_prices[t] > 0 else 0.0

        # 10. Step Forward Through Realized Market Month
        out_sample_prices = prices_all.iloc[t_idx : next_t_idx + 1]
        out_sample_benchmark = benchmark_all.iloc[t_idx : next_t_idx + 1]

        # Track daily equity along the month
        for bar_i in range(1, len(out_sample_prices)):
            bar_prices = out_sample_prices.iloc[bar_i]
            day_val = current_cash + sum(current_shares[t] * bar_prices[t] for t in tickers)
            equity_curve.append(day_val)

            # Benchmark performance
            bm_ret = out_sample_benchmark.iloc[bar_i] / out_sample_benchmark.iloc[bar_i - 1]
            benchmark_value *= bm_ret
            benchmark_curve.append(benchmark_value)

            tracking_dates.append(str(out_sample_prices.index[bar_i])[:10])

        # Value at end of period
        end_spot_prices = out_sample_prices.iloc[-1]
        val_end = current_cash + sum(current_shares[t] * end_spot_prices[t] for t in tickers)

        actual_monthly_return_pct = ((val_end / val_before) - 1.0) * 100.0
        profit_dollar = val_end - val_before
        error_pct = actual_monthly_return_pct - projected_monthly_return_pct
        directional_match = (actual_monthly_return_pct >= 0 and projected_monthly_return_pct >= 0) or (
            actual_monthly_return_pct < 0 and projected_monthly_return_pct < 0
        )

        rebalance_history.append({
            "step_index": step_num + 1,
            "date": current_date_str,
            "portfolio_value_start": val_before,
            "portfolio_value_end": val_end,
            "monthly_profit_dollar": profit_dollar,
            "actual_monthly_return_pct": actual_monthly_return_pct,
            "projected_monthly_return_pct": projected_monthly_return_pct,
            "projection_error_pct": error_pct,
            "directional_accuracy": directional_match,
            "directional_bias": mc_res["direction_metrics"]["directional_bias"],
            "tsi_spillover_pct": dy_res["total_spillover_index"],
            "var_5_pct": mc_res["risk_metrics"]["var_5_pct"],
            "cvar_5_pct": mc_res["risk_metrics"]["cvar_5_pct"],
            "cash_allocation_pct": target_cash_pct * 100.0,
            "holdings": {t: w for t, w in target_weights.items() if w > 0.005},
        })

        portfolio_value = val_end
        step_num += 1

    # 11. Compile Final Summary Performance Analytics
    equity_series = pd.Series(equity_curve, index=pd.to_datetime(tracking_dates))
    benchmark_series = pd.Series(benchmark_curve, index=pd.to_datetime(tracking_dates))

    daily_returns = equity_series.pct_change().dropna()
    bm_daily_returns = benchmark_series.pct_change().dropna()

    total_profit = float(equity_series.iloc[-1] - initial_budget)
    total_return_pct = float((equity_series.iloc[-1] / initial_budget - 1.0) * 100.0)

    total_years = len(daily_returns) / 252.0
    cagr = float(((1.0 + total_return_pct / 100.0) ** (1.0 / max(total_years, 0.1)) - 1.0) * 100.0)
    ann_vol = float(daily_returns.std() * np.sqrt(252) * 100.0)

    rf_daily = (risk_free_rate / 252.0)
    excess_ret = daily_returns - rf_daily
    sharpe = float(np.sqrt(252) * excess_ret.mean() / (daily_returns.std() + 1e-10))

    downside_ret = daily_returns[daily_returns < 0]
    downside_vol = float(downside_ret.std() * np.sqrt(252) * 100.0) if len(downside_ret) > 0 else 1e-6
    sortino = float((cagr - risk_free_rate * 100.0) / downside_vol)

    running_max = equity_series.cummax()
    drawdowns = (equity_series - running_max) / running_max
    max_dd_pct = float(abs(drawdowns.min()) * 100.0)
    calmar = float(cagr / max_dd_pct) if max_dd_pct > 1e-6 else 0.0

    # Benchmark metrics
    bm_final_val = float(benchmark_series.iloc[-1])
    bm_profit = bm_final_val - initial_budget
    bm_total_ret = float((bm_final_val / initial_budget - 1.0) * 100.0)
    bm_cagr = float(((1.0 + bm_total_ret / 100.0) ** (1.0 / max(total_years, 0.1)) - 1.0) * 100.0)
    bm_ann_vol = float(bm_daily_returns.std() * np.sqrt(252) * 100.0)
    bm_excess = bm_daily_returns - rf_daily
    bm_sharpe = float(np.sqrt(252) * bm_excess.mean() / (bm_daily_returns.std() + 1e-10))

    bm_running_max = benchmark_series.cummax()
    bm_dd = (benchmark_series - bm_running_max) / bm_running_max
    bm_max_dd = float(abs(bm_dd.min()) * 100.0)

    alpha_over_bm = cagr - bm_cagr

    # Projection Accuracy
    proj_returns = [r["projected_monthly_return_pct"] for r in rebalance_history]
    act_returns = [r["actual_monthly_return_pct"] for r in rebalance_history]
    abs_errors = [abs(p - a) for p, a in zip(proj_returns, act_returns)]
    mae = float(np.mean(abs_errors)) if abs_errors else 0.0

    corr_mat = np.corrcoef(proj_returns, act_returns)
    proj_corr = float(corr_mat[0, 1]) if len(proj_returns) > 2 and not np.isnan(corr_mat[0, 1]) else 0.0

    directional_acc = float(np.mean([r["directional_accuracy"] for r in rebalance_history]) * 100.0)
    win_rate = float(np.mean([r["actual_monthly_return_pct"] > 0 for r in rebalance_history]) * 100.0)

    return {
        "initial_budget": initial_budget,
        "final_portfolio_value": float(equity_series.iloc[-1]),
        "total_net_profit": total_profit,
        "total_return_pct": total_return_pct,
        "annualized_return_cagr": cagr,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd_pct,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate,
        "projection_mae_pct": mae,
        "projection_correlation": proj_corr,
        "directional_accuracy_pct": directional_acc,
        "benchmark_final_value": bm_final_val,
        "benchmark_total_profit": bm_profit,
        "benchmark_return_pct": bm_total_ret,
        "benchmark_cagr": bm_cagr,
        "benchmark_max_drawdown_pct": bm_max_dd,
        "benchmark_sharpe": bm_sharpe,
        "alpha_over_benchmark_pct": alpha_over_bm,
        "rebalance_history": rebalance_history,
        "equity_series": equity_series,
        "benchmark_equity_series": benchmark_series,
        "dates": tracking_dates,
    }


# ---------------------------------------------------------------------------
# 4. Multi-Panel Performance & Projection Visualization
# ---------------------------------------------------------------------------

def plot_simulation_report(
    report: SimulationReport,
    output_path: str = "server/cache/master_simulation_results.png",
) -> str:
    """Generate professional 4-panel report chart:

    1. Portfolio Equity Growth ($) vs. S&P 500 (SPY).
    2. Historical Drawdowns (Capital Protection in Crashes).
    3. Projected vs. Actual Monthly Returns (Scatter & Accuracy).
    4. Dynamic Cash Allocation & Risk Regimes over Time.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    (ax_equity, ax_dd), (ax_proj, ax_cash) = axes

    eq_series = report["equity_series"]
    bm_series = report["benchmark_equity_series"]

    # 1. Equity Curve
    ax_equity.plot(eq_series.index, eq_series.values, color="#1f77b4", linewidth=2.5, label=f"Optimal Algorithmic Portfolio (${eq_series.iloc[-1]:,.0f})")
    ax_equity.plot(bm_series.index, bm_series.values, color="gray", linewidth=1.5, linestyle="--", label=f"S&P 500 (SPY) Benchmark (${bm_series.iloc[-1]:,.0f})")
    ax_equity.axhline(report["initial_budget"], color="black", linestyle=":", alpha=0.6, label=f"Starting Budget (${report['initial_budget']:,.0f})")
    ax_equity.set_title(f"Cumulative Portfolio Value ({eq_series.index[0].year} - {eq_series.index[-1].year})\nCAGR: {report['annualized_return_cagr']:.1f}% vs. Benchmark: {report['benchmark_cagr']:.1f}%", fontsize=12, pad=10)
    ax_equity.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax_equity.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax_equity.grid(True, linestyle="--", alpha=0.4)
    ax_equity.legend(loc="upper left", frameon=True)

    # 2. Drawdowns
    running_max = eq_series.cummax()
    dd_port = (eq_series - running_max) / running_max * 100.0

    bm_running_max = bm_series.cummax()
    dd_bm = (bm_series - bm_running_max) / bm_running_max * 100.0

    ax_dd.plot(eq_series.index, dd_port.values, color="#d62728", linewidth=1.8, label=f"Algorithmic Portfolio (Max DD: {report['max_drawdown_pct']:.1f}%)")
    ax_dd.plot(bm_series.index, dd_bm.values, color="gray", linewidth=1.2, linestyle="--", label=f"S&P 500 (Max DD: {report['benchmark_max_drawdown_pct']:.1f}%)")
    ax_dd.fill_between(eq_series.index, dd_port.values, 0, color="#d62728", alpha=0.2)
    ax_dd.set_title("Drawdown Profiles: Bearish Risk Reduction", fontsize=12, pad=10)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=11)
    ax_dd.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax_dd.grid(True, linestyle="--", alpha=0.4)
    ax_dd.legend(loc="lower left", frameon=True)

    # 3. Projected vs Actual Monthly Returns
    hist = report["rebalance_history"]
    proj_vals = [r["projected_monthly_return_pct"] for r in hist]
    act_vals = [r["actual_monthly_return_pct"] for r in hist]
    colors_proj = ["#2ca02c" if r["directional_accuracy"] else "#d62728" for r in hist]

    ax_proj.scatter(proj_vals, act_vals, c=colors_proj, alpha=0.7, s=40, edgecolors="none")
    # Identity line (perfect prediction)
    min_lim = min(min(proj_vals), min(act_vals)) - 2.0
    max_lim = max(max(proj_vals), max(act_vals)) + 2.0
    ax_proj.plot([min_lim, max_lim], [min_lim, max_lim], color="black", linestyle="--", alpha=0.6, label="Perfect Projection Line")
    ax_proj.axhline(0, color="gray", linestyle=":", alpha=0.5)
    ax_proj.axvline(0, color="gray", linestyle=":", alpha=0.5)
    ax_proj.set_xlim(min_lim, max_lim)
    ax_proj.set_ylim(min_lim, max_lim)
    ax_proj.set_title(f"Projected vs. Realized Monthly Returns\nDirectional Accuracy: {report['directional_accuracy_pct']:.1f}% | MAE: {report['projection_mae_pct']:.2f}%", fontsize=12, pad=10)
    ax_proj.set_xlabel("Projected Monthly Return (%)", fontsize=11)
    ax_proj.set_ylabel("Actual Realized Monthly Return (%)", fontsize=11)
    ax_proj.grid(True, linestyle="--", alpha=0.4)
    ax_proj.legend(loc="upper left", frameon=True)

    # 4. Dynamic Cash Allocation & Spillover Index Over Time
    rebal_dates = pd.to_datetime([r["date"] for r in hist])
    cash_allocs = [r["cash_allocation_pct"] for r in hist]
    tsi_vals = [r["tsi_spillover_pct"] for r in hist]

    ax_cash.fill_between(rebal_dates, cash_allocs, color="#ff7f0e", alpha=0.4, label="Cash Buffer % (Bearish Protection)")
    ax_cash.plot(rebal_dates, cash_allocs, color="#ff7f0e", linewidth=1.5)
    ax_cash.set_ylabel("Cash Buffer (%)", color="#ff7f0e", fontsize=11)
    ax_cash.set_ylim(0, 100)
    ax_cash.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax_tsi = ax_cash.twinx()
    ax_tsi.plot(rebal_dates, tsi_vals, color="#9467bd", linewidth=1.5, linestyle=":", label="Diebold-Yilmaz Spillover (TSI %)")
    ax_tsi.set_ylabel("Total Spillover Index (%)", color="#9467bd", fontsize=11)
    ax_tsi.set_ylim(20, 90)

    ax_cash.set_title("Dynamic Bearish Reallocation: Cash Buffer & Contagion Regimes", fontsize=12, pad=10)
    ax_cash.grid(True, linestyle="--", alpha=0.4)

    # Combine legends for twin axis
    lines_1, labels_1 = ax_cash.get_legend_handles_labels()
    lines_2, labels_2 = ax_tsi.get_legend_handles_labels()
    ax_cash.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
