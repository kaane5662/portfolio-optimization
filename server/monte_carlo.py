"""Monte Carlo Simulation module for portfolio risk and return projection.

Pure functional implementations for simulating correlated asset/portfolio trajectories,
computing Value-at-Risk (VaR 5%), Conditional Value-at-Risk (CVaR 5%), expected returns,
directional probability, and dynamic multi-period horizons (days, months, years).
"""

from __future__ import annotations

import os
from typing import TypedDict, Sequence, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DirectionMetrics(TypedDict):
    prob_profit_pct: float
    prob_loss_pct: float
    directional_bias: str  # 'BULLISH', 'BEARISH', 'NEUTRAL'
    up_down_ratio: float
    avg_gain_pct: float
    avg_loss_pct: float
    profit_loss_ratio: float


class RiskMetrics(TypedDict):
    var_5_pct: float  # Value-at-Risk at 5% (percentage loss)
    var_5_dollar: float
    cvar_5_pct: float  # Conditional Value-at-Risk / Expected Shortfall at 5%
    cvar_5_dollar: float
    expected_return_pct: float  # Average expected total return
    expected_annualized_return_pct: float
    expected_terminal_value: float
    median_terminal_value: float
    percentile_5: float
    percentile_25: float
    percentile_75: float
    percentile_95: float
    avg_max_drawdown_pct: float


class MonteCarloResult(TypedDict):
    horizon_label: str
    num_days: int
    num_simulations: int
    initial_investment: float
    simulation_paths: np.ndarray  # shape: (num_simulations, num_days + 1)
    terminal_returns: np.ndarray  # shape: (num_simulations,)
    terminal_values: np.ndarray  # shape: (num_simulations,)
    risk_metrics: RiskMetrics
    direction_metrics: DirectionMetrics


def resolve_time_horizon(
    days: Optional[int] = None,
    months: Optional[float] = None,
    years: Optional[float] = None,
    trading_days_per_year: int = 252,
    trading_days_per_month: float = 21.0,
) -> Tuple[int, float, str]:
    """Pure functional resolver that converts any combination of days, months,

    or years into total trading days, horizon in years, and a readable label.
    Priority: days > months > years (default: 1 year = 252 trading days).
    """
    if days is not None and days > 0:
        total_days = int(days)
        horizon_years = total_days / trading_days_per_year
        label = f"{total_days} Trading Days"
    elif months is not None and months > 0:
        total_days = max(1, int(round(months * trading_days_per_month)))
        horizon_years = total_days / trading_days_per_year
        label = f"{months:g} Month{'s' if months != 1 else ''} ({total_days} Trading Days)"
    elif years is not None and years > 0:
        total_days = max(1, int(round(years * trading_days_per_year)))
        horizon_years = float(years)
        label = f"{years:g} Year{'s' if years != 1 else ''} ({total_days} Trading Days)"
    else:
        # Default to 1 year
        total_days = trading_days_per_year
        horizon_years = 1.0
        label = "1 Year (252 Trading Days)"

    return total_days, horizon_years, label


def simulate_correlated_portfolio_paths(
    weights: dict[str, float],
    mu: pd.Series,
    cov: pd.DataFrame,
    num_days: int,
    num_simulations: int = 10000,
    initial_value: float = 10000.0,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Simulate correlated Geometric Brownian Motion trajectories for the portfolio.

    Returns an array of shape (num_simulations, num_days + 1).
    """
    if seed is not None:
        np.random.seed(seed)

    # Filter for assets present in both weights, mu, and cov
    active_tickers = [t for t, w in weights.items() if w > 1e-5 and t in mu.index and t in cov.columns]
    if not active_tickers:
        raise ValueError("No matching active assets found in weights, returns, and covariance.")

    w_vec = np.array([weights[t] for t in active_tickers], dtype=float)
    w_vec /= np.sum(w_vec)  # Normalize

    mu_sub = mu[active_tickers].to_numpy(dtype=float)
    cov_sub = cov.loc[active_tickers, active_tickers].to_numpy(dtype=float)

    # Annualized portfolio expected return and variance
    port_mu = float(np.dot(w_vec, mu_sub))
    port_var = float(w_vec.T @ cov_sub @ w_vec)
    port_vol = float(np.sqrt(max(port_var, 1e-10)))

    # Daily parameters
    dt = 1.0 / 252.0
    drift_daily = (port_mu - 0.5 * (port_vol ** 2)) * dt
    shock_daily = port_vol * np.sqrt(dt)

    # Generate standard normal random innovations: (num_simulations, num_days)
    random_normals = np.random.normal(loc=0.0, scale=1.0, size=(num_simulations, num_days))

    # Daily log returns
    daily_log_returns = drift_daily + shock_daily * random_normals

    # Cumulative log returns starting at 0
    cum_log_returns = np.zeros((num_simulations, num_days + 1), dtype=float)
    cum_log_returns[:, 1:] = np.cumsum(daily_log_returns, axis=1)

    # Price paths
    paths = initial_value * np.exp(cum_log_returns)
    return paths


def calculate_var_cvar(
    terminal_returns: np.ndarray,
    alpha: float = 0.05,
    initial_investment: float = 10000.0,
) -> Tuple[float, float, float, float]:
    """Calculate Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR / Expected Shortfall)

    at significance level alpha (default: 0.05 = 5th percentile / 95% confidence).

    Returns:
    (var_pct, var_dollar, cvar_pct, cvar_dollar)
    where positive values represent the loss percentage and dollar amount.
    """
    # 5th percentile of return distribution
    q_alpha = float(np.percentile(terminal_returns, alpha * 100.0))

    # VaR as positive loss
    var_pct = float(-q_alpha)
    var_dollar = float(initial_investment * var_pct)

    # Tail returns beyond VaR
    tail = terminal_returns[terminal_returns <= q_alpha]
    if len(tail) > 0:
        cvar_ret = float(np.mean(tail))
    else:
        cvar_ret = q_alpha

    cvar_pct = float(-cvar_ret)
    cvar_dollar = float(initial_investment * cvar_pct)

    return var_pct, var_dollar, cvar_pct, cvar_dollar


def calculate_direction_metrics(terminal_returns: np.ndarray) -> DirectionMetrics:
    """Analyze the directional momentum and distribution of the simulated trajectories.

    Computes probability of profit, loss, bias, up/down ratio, and gain/loss asymmetry.
    """
    total_sims = len(terminal_returns)
    positive_returns = terminal_returns[terminal_returns > 0]
    negative_returns = terminal_returns[terminal_returns < 0]

    prob_profit = float(len(positive_returns) / total_sims * 100.0)
    prob_loss = float(len(negative_returns) / total_sims * 100.0)

    # Directional bias classification
    if prob_profit >= 55.0:
        bias = "BULLISH"
    elif prob_profit <= 45.0:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    # Up/Down probability ratio
    up_down_ratio = float(len(positive_returns) / max(len(negative_returns), 1))

    # Average gain when profitable vs average loss when negative
    avg_gain = float(np.mean(positive_returns) * 100.0) if len(positive_returns) > 0 else 0.0
    avg_loss = float(abs(np.mean(negative_returns)) * 100.0) if len(negative_returns) > 0 else 0.0

    # Total profit-to-loss expectation ratio
    expected_profit = (avg_gain / 100.0) * (prob_profit / 100.0)
    expected_loss = (avg_loss / 100.0) * (prob_loss / 100.0)
    pl_ratio = float(expected_profit / expected_loss) if expected_loss > 1e-8 else 999.0

    return {
        "prob_profit_pct": prob_profit,
        "prob_loss_pct": prob_loss,
        "directional_bias": bias,
        "up_down_ratio": up_down_ratio,
        "avg_gain_pct": avg_gain,
        "avg_loss_pct": avg_loss,
        "profit_loss_ratio": pl_ratio,
    }


def calculate_max_drawdown_paths(paths: np.ndarray) -> float:
    """Compute average maximum drawdown experienced across all simulated trajectories."""
    # Running maximum along time axis
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - running_max) / running_max
    max_drawdowns = np.min(drawdowns, axis=1)  # negative values
    return float(abs(np.mean(max_drawdowns)) * 100.0)


def run_monte_carlo_simulation(
    weights: dict[str, float],
    mu: pd.Series,
    cov: pd.DataFrame,
    initial_investment: float = 10000.0,
    num_simulations: int = 10000,
    days: Optional[int] = None,
    months: Optional[float] = None,
    years: Optional[float] = None,
    alpha: float = 0.05,
    seed: Optional[int] = 42,
) -> MonteCarloResult:
    """Top-level pure functional pipeline to execute a dynamic Monte Carlo simulation.

    Supports custom dynamic horizon specified via days, months, or years.
    """
    num_days, horizon_years, horizon_label = resolve_time_horizon(
        days=days,
        months=months,
        years=years,
    )

    paths = simulate_correlated_portfolio_paths(
        weights=weights,
        mu=mu,
        cov=cov,
        num_days=num_days,
        num_simulations=num_simulations,
        initial_value=initial_investment,
        seed=seed,
    )

    terminal_values = paths[:, -1]
    terminal_returns = (terminal_values - initial_investment) / initial_investment

    # Risk metrics (VaR & CVaR)
    var_pct, var_dollar, cvar_pct, cvar_dollar = calculate_var_cvar(
        terminal_returns=terminal_returns,
        alpha=alpha,
        initial_investment=initial_investment,
    )

    # Return statistics
    exp_return_pct = float(np.mean(terminal_returns) * 100.0)
    # Annualized return
    if exp_return_pct > -100.0 and horizon_years > 0:
        exp_ann_return = float(((1.0 + exp_return_pct / 100.0) ** (1.0 / horizon_years) - 1.0) * 100.0)
    else:
        exp_ann_return = exp_return_pct

    # Direction metrics
    direction = calculate_direction_metrics(terminal_returns)
    avg_mdd = calculate_max_drawdown_paths(paths)

    risk_metrics: RiskMetrics = {
        "var_5_pct": var_pct * 100.0,
        "var_5_dollar": var_dollar,
        "cvar_5_pct": cvar_pct * 100.0,
        "cvar_5_dollar": cvar_dollar,
        "expected_return_pct": exp_return_pct,
        "expected_annualized_return_pct": exp_ann_return,
        "expected_terminal_value": float(np.mean(terminal_values)),
        "median_terminal_value": float(np.median(terminal_values)),
        "percentile_5": float(np.percentile(terminal_values, 5)),
        "percentile_25": float(np.percentile(terminal_values, 25)),
        "percentile_75": float(np.percentile(terminal_values, 75)),
        "percentile_95": float(np.percentile(terminal_values, 95)),
        "avg_max_drawdown_pct": avg_mdd,
    }

    return {
        "horizon_label": horizon_label,
        "num_days": num_days,
        "num_simulations": num_simulations,
        "initial_investment": initial_investment,
        "simulation_paths": paths,
        "terminal_returns": terminal_returns,
        "terminal_values": terminal_values,
        "risk_metrics": risk_metrics,
        "direction_metrics": direction,
    }


def plot_monte_carlo_results(
    result: MonteCarloResult,
    portfolio_name: str = "Optimal Portfolio",
    output_path: str = "server/cache/monte_carlo_simulation.png",
    num_trajectories_to_plot: int = 100,
) -> str:
    """Plot Monte Carlo simulation trajectory fan chart and terminal distribution histogram."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, (ax_paths, ax_dist) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [3, 2]})

    paths = result["simulation_paths"]
    num_days = result["num_days"]
    days_axis = np.arange(num_days + 1)
    init_val = result["initial_investment"]
    rm = result["risk_metrics"]
    dm = result["direction_metrics"]

    # 1. Left Plot: Simulation Paths
    sample_indices = np.random.choice(len(paths), size=min(num_trajectories_to_plot, len(paths)), replace=False)
    for idx in sample_indices:
        ax_paths.plot(days_axis, paths[idx], color="#1f77b4", alpha=0.08, linewidth=1.0)

    # Median and Percentile bands
    p5 = np.percentile(paths, 5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)

    ax_paths.plot(days_axis, p50, color="#d62728", linewidth=2.5, label=f"Median Path (${p50[-1]:,.0f})")
    ax_paths.fill_between(days_axis, p25, p75, color="#1f77b4", alpha=0.25, label="50% Interquartile Range")
    ax_paths.fill_between(days_axis, p5, p95, color="#1f77b4", alpha=0.12, label="90% Confidence Band (5%-95%)")
    ax_paths.axhline(init_val, color="black", linestyle="--", alpha=0.7, label=f"Initial (${init_val:,.0f})")

    ax_paths.set_title(
        f"Monte Carlo Projections: {portfolio_name}\nHorizon: {result['horizon_label']} ({result['num_simulations']:,} Paths)",
        fontsize=12,
        pad=10,
    )
    ax_paths.set_xlabel("Trading Days Ahead", fontsize=11)
    ax_paths.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax_paths.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax_paths.grid(True, linestyle="--", alpha=0.4)
    ax_paths.legend(loc="upper left", fontsize=9, frameon=True)

    # 2. Right Plot: Terminal Return Distribution
    term_returns = result["terminal_returns"] * 100.0
    var_5 = -rm["var_5_pct"]  # As negative return value on chart
    cvar_5 = -rm["cvar_5_pct"]

    counts, bins, patches = ax_dist.hist(term_returns, bins=60, density=True, color="#2ca02c", alpha=0.6, edgecolor="white")
    for b_idx in range(len(patches)):
        if bins[b_idx] < 0:
            patches[b_idx].set_facecolor("#d62728")
            patches[b_idx].set_alpha(0.6)

    ax_dist.axvline(0, color="black", linestyle="-", linewidth=1.2, label="Break-Even (0%)")
    ax_dist.axvline(
        rm["expected_return_pct"],
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label=f"Mean Return: {rm['expected_return_pct']:.1f}%",
    )
    ax_dist.axvline(
        var_5,
        color="#ff7f0e",
        linestyle="--",
        linewidth=2.0,
        label=f"VaR (5%): {rm['var_5_pct']:.1f}% loss",
    )
    ax_dist.axvline(
        cvar_5,
        color="#9467bd",
        linestyle="-.",
        linewidth=2.0,
        label=f"CVaR (5%): {rm['cvar_5_pct']:.1f}% loss",
    )

    ax_dist.set_title(
        f"Terminal Return Distribution\nDirection: {dm['directional_bias']} (Win: {dm['prob_profit_pct']:.1f}%)",
        fontsize=12,
        pad=10,
    )
    ax_dist.set_xlabel("Terminal Return (%)", fontsize=11)
    ax_dist.set_ylabel("Probability Density", fontsize=11)
    ax_dist.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax_dist.grid(True, linestyle="--", alpha=0.4)
    ax_dist.legend(loc="upper right", fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
