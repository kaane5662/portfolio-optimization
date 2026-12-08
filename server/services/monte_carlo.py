"""Monte Carlo Portfolio Simulation Service.

Wraps run_monte_carlo, mcVaR, and mcCVaR from server/mc.py alongside MVO, GARCH,
and ARIMA return/covariance inputs for both existing holdings and arbitrary custom portfolios.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from server.arima_model import forecast_arima_returns
from server.garch_model import forecast_garch_covariance
from server.m_V_o import calculate_mvo
from server.mc import mcCVaR, mcVaR, run_monte_carlo
from server.services.sentiment import fetch_prices_resilient

logger = logging.getLogger(__name__)


def build_forecast_cone(sim_paths: np.ndarray, horizon_days: int, max_points: int = 30) -> List[Dict[str, Any]]:
    """Build percentile trajectory cone points (p5..p95) from Monte Carlo paths."""
    time_points: List[Dict[str, Any]] = []
    step = max(1, horizon_days // max_points)
    indices = list(range(0, horizon_days, step))
    if indices and indices[-1] != horizon_days - 1:
        indices.append(horizon_days - 1)

    now = datetime.utcnow()
    for idx in indices:
        slice_vals = sim_paths[idx, :]
        future_date = (now + timedelta(days=int((idx + 1) * (365 / 252)))).strftime("%b %d")
        time_points.append({
            "day": int(idx + 1),
            "date": future_date,
            "p5": round(float(np.percentile(slice_vals, 5)), 2),
            "p25": round(float(np.percentile(slice_vals, 25)), 2),
            "median": round(float(np.percentile(slice_vals, 50)), 2),
            "p75": round(float(np.percentile(slice_vals, 75)), 2),
            "p95": round(float(np.percentile(slice_vals, 95)), 2),
        })
    return time_points


def run_monte_carlo_from_prices(
    prices_df: pd.DataFrame,
    weights: Dict[str, float],
    initial_value: float,
    horizon_days: int = 100,
    sims: int = 300,
    alpha: float = 5.0,
    use_garch: bool = False,
    use_arima: bool = False,
) -> Dict[str, Any]:
    """Core Monte Carlo runner shared by portfolio forecast and custom allocation simulations."""
    available_tickers = [t for t in weights.keys() if t in prices_df.columns]
    if not available_tickers:
        raise ValueError("No price observations available for the requested tickers.")

    sub_prices = prices_df[available_tickers].dropna()
    if len(sub_prices) < 5:
        raise ValueError("Insufficient historical price observations to run Monte Carlo simulation.")

    raw_weights = {t: max(0.0, float(weights[t])) for t in available_tickers}
    tot_w = sum(raw_weights.values())
    if tot_w <= 0:
        norm_weights = {t: 1.0 / len(available_tickers) for t in available_tickers}
    else:
        norm_weights = {t: raw_weights[t] / tot_w for t in available_tickers}

    if len(available_tickers) == 1:
        t0 = available_tickers[0]
        rets = sub_prices[t0].pct_change(fill_method=None).dropna()
        daily_mean = pd.Series([float(rets.mean())], index=[t0])
        daily_cov = pd.DataFrame([[max(float(rets.var()), 1e-8)]], index=[t0], columns=[t0])
    else:
        projected_returns = None
        conditional_cov = None
        daily_rets = sub_prices.pct_change(fill_method=None).dropna()

        if use_arima and len(daily_rets) >= 20:
            try:
                projected_returns = forecast_arima_returns(daily_rets, plot=False)
            except Exception as exc:
                logger.warning("ARIMA forecasting failed in Monte Carlo, falling back: %s", exc)

        if use_garch and len(daily_rets) >= 20:
            try:
                conditional_cov, _ = forecast_garch_covariance(daily_rets)
            except Exception as exc:
                logger.warning("GARCH forecasting failed in Monte Carlo, falling back: %s", exc)

        mvo_res = calculate_mvo(
            sub_prices,
            conditional_volatilty=conditional_cov,
            projected_returns=projected_returns,
        )
        mean_returns = mvo_res["exp_returns_mean"]
        cov_matrix = mvo_res["cov_matrix"]
        daily_mean = mean_returns / 252.0
        daily_cov = cov_matrix / 252.0

    portfolio_sims = run_monte_carlo(
        weights=norm_weights,
        meanReturns=daily_mean,
        covMatrix=daily_cov,
        initial_value=initial_value,
        mc_sims=sims,
        T=horizon_days,
        plot=False,
        tickers=available_tickers,
    )

    port_results = pd.Series(portfolio_sims[-1, :])
    var_dollar = float(initial_value - mcVaR(port_results, alpha=alpha))
    cvar_dollar = float(initial_value - mcCVaR(port_results, alpha=alpha))
    expected_terminal_val = float(port_results.mean())
    median_terminal_val = float(port_results.median())
    expected_drift_pct = float((expected_terminal_val - initial_value) / initial_value * 100.0) if initial_value > 0 else 0.0
    prob_profit = float(np.mean(port_results >= initial_value) * 100.0)

    return {
        "portfolio_value": round(initial_value, 2),
        "allocations": {t: round(w, 4) for t, w in norm_weights.items()},
        "horizon_days": horizon_days,
        "simulations": sims,
        "expected_drift_pct": round(expected_drift_pct, 2),
        "expected_terminal_value": round(expected_terminal_val, 2),
        "median_terminal_value": round(median_terminal_val, 2),
        "var_dollar": round(var_dollar, 2),
        "var_pct": round(var_dollar / initial_value * 100.0, 2) if initial_value > 0 else 0.0,
        "cvar_dollar": round(cvar_dollar, 2),
        "cvar_pct": round(cvar_dollar / initial_value * 100.0, 2) if initial_value > 0 else 0.0,
        "prob_profit_pct": round(prob_profit, 1),
        "use_garch": use_garch,
        "use_arima": use_arima,
        "trajectory_cone": build_forecast_cone(portfolio_sims, horizon_days, max_points=30),
    }


def run_custom_monte_carlo_service(
    allocations: Dict[str, float],
    initial_value: float = 10000.0,
    horizon_days: int = 100,
    simulations: int = 400,
    alpha: float = 5.0,
    lookback_days: int = 500,
    use_garch: bool = False,
    use_arima: bool = False,
) -> Dict[str, Any]:
    """
    Runs a Monte Carlo forward simulation for a specific user-provided stock/ETF portfolio
    and allocation weights (percentages or decimals).
    """
    clean_allocs = {
        k.strip().upper(): float(v)
        for k, v in allocations.items()
        if k.strip() and float(v) > 0
    }
    if not clean_allocs:
        raise ValueError("Allocations must contain at least one ticker with positive weight.")

    start_date = (datetime.utcnow().date() - timedelta(days=max(90, lookback_days))).isoformat()
    prices_df, valid_tickers = fetch_prices_resilient(list(clean_allocs.keys()), start=start_date, min_rows=20)
    filtered_allocs = {t: clean_allocs[t] for t in valid_tickers if t in clean_allocs}

    res = run_monte_carlo_from_prices(
        prices_df=prices_df,
        weights=filtered_allocs,
        initial_value=initial_value,
        horizon_days=horizon_days,
        sims=simulations,
        alpha=alpha,
        use_garch=use_garch,
        use_arima=use_arima,
    )
    res["tickers"] = valid_tickers
    return res
