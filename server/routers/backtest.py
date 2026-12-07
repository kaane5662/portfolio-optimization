"""Backtest Router (FastAPI Blueprint).

Purely functional walk-forward strategy backtester comparing MVO, Black-Litterman,
and benchmark growth given settings configured directly on the page.
Initial_value is the starting point, and budget is the investment per trading period.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from pypfopt import EfficientFrontier, objective_functions

from server.get_prices import get_ticker_prices
from server.m_V_o import calculate_mvo
from server.bl import compute_bl
from server.garch_model import forecast_garch_covariance
from server.arima_model import forecast_arima_returns

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


class BacktestSettings(BaseModel):
    start_date: str = Field("2023-01-01", description="Backtest start date YYYY-MM-DD")
    end_date: str = Field("2024-01-01", description="Backtest end date YYYY-MM-DD")
    trading_period: str = Field("monthly", description="'daily' or 'monthly'")
    initial_value: float = Field(10000.0, description="Starting portfolio value at inception")
    budget: float = Field(500.0, description="Recurring investment contributed per trading period")
    strategy: str = Field("black_litterman", description="'black_litterman', 'mvo_max_sharpe', or 'equal_weight'")
    tickers: List[str] = Field(default_factory=lambda: ["SPY", "QQQ", "TLT", "GLD", "AAPL"])
    views: Dict[str, float] = Field(default_factory=lambda: {
        "SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10, "AAPL": 0.15
    })
    confidence: Dict[str, float] = Field(default_factory=lambda: {
        "SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80, "AAPL": 0.75
    })
    min_alloc: float = Field(0.05, description="Minimum allocation per stock ETF")
    max_alloc: float = Field(0.40, description="Maximum allocation per stock ETF")
    use_garch: bool = Field(False, description="Use GARCH(1,1) conditional covariance matrix instead of historical sample covariance")
    use_arima: bool = Field(False, description="Use ARIMA(1,0,1) model to project expected returns rather than historical EMA/mean returns")


def calculate_rebalance_weights(
    strategy: str,
    hist_prices: pd.DataFrame,
    active_tickers: List[str],
    views: Dict[str, float],
    confidence: Dict[str, float],
    min_alloc: float,
    max_alloc: float,
    use_garch: bool = False,
    use_arima: bool = False,
) -> Dict[str, float]:
    """Pure functional helper to compute optimal allocation weights on rebalance date."""
    n = len(active_tickers)
    if n == 0:
        return {}
    if strategy == "equal_weight":
        return {t: 1.0 / n for t in active_tickers}

    sub_prices = hist_prices[active_tickers]
    market_prices = hist_prices["SPY"] if "SPY" in hist_prices.columns else sub_prices[sub_prices.columns[0]]

    # Forecast GARCH conditional covariance matrix if toggled
    conditional_cov = None
    if use_garch:
        try:
            rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(rets) >= 20:
                garch_cov, _ = forecast_garch_covariance(rets)
                conditional_cov = garch_cov
        except Exception as exc:
            logger.warning("GARCH covariance calculation failed, falling back: %s", exc)

    # Forecast ARIMA expected returns if toggled
    projected_returns = None
    if use_arima:
        try:
            rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(rets) >= 20:
                projected_returns = forecast_arima_returns(rets, plot=False)
        except Exception as exc:
            logger.warning("ARIMA returns forecasting failed, falling back: %s", exc)

    if strategy == "black_litterman":
        # Pure functional invocation of compute_bl from bl.py
        # If ARIMA is enabled, use ARIMA projected returns as quantitative return views
        if use_arima and projected_returns is not None:
            views_clean = {t: float(projected_returns.get(t, views.get(t, 0.10))) for t in active_tickers}
        else:
            views_clean = {t: float(views.get(t, 0.10)) for t in active_tickers}
        conf_clean = [float(confidence.get(t, 0.75)) for t in active_tickers]
        try:
            post_rets, post_cov, _ = compute_bl(
                prices=sub_prices,
                market_prices=market_prices,
                views=views_clean,
                views_confidence=conf_clean,
                risk_free_rate=0.035,
                tau=0.05,
            )
            cov_to_use = conditional_cov if conditional_cov is not None else post_cov
            ef = EfficientFrontier(post_rets, cov_to_use)
            ef.add_objective(objective_functions.L2_reg)
            ef.add_constraint(lambda x: x >= min_alloc)
            ef.add_constraint(lambda x: x <= max_alloc)
            weights = ef.max_sharpe(risk_free_rate=0.035)
            clean = {t: float(weights.get(t, 0.0)) for t in active_tickers}
            tot = sum(clean.values())
            return {t: clean[t] / tot if tot > 0 else 1.0 / n for t in active_tickers}
        except Exception as exc:
            logger.warning("BL optimization fallback: %s", exc)

    # Strategy: mvo_max_sharpe using calculate_mvo from m_V_o.py with optional conditional_volatility & projected_returns
    try:
        mvo_res = calculate_mvo(
            sub_prices,
            conditional_volatilty=conditional_cov,
            projected_returns=projected_returns,
        )
        weights = mvo_res["weights"]
        clean = {t: float(weights.get(t, 0.0)) for t in active_tickers}
        tot = sum(clean.values())
        return {t: clean[t] / tot if tot > 0 else 1.0 / n for t in active_tickers}
    except Exception as exc:
        logger.warning("MVO calculation fallback: %s", exc)
        return {t: 1.0 / n for t in active_tickers}


@router.post("")
def run_backtest(settings: BacktestSettings):
    """
    Executes a walk-forward backtest given the settings configured directly on the page.
    Initial_value is the starting portfolio, and budget is contributed on each trading period.
    Directly invokes calculate_mvo from m_V_o.py and compute_bl from bl.py.
    """
    tickers = list(dict.fromkeys(settings.tickers))
    if len(tickers) < 2:
        raise HTTPException(status_code=400, detail="Backtest requires at least 2 tickers.")

    # Include SPY as market benchmark
    all_tickers = sorted(list(set(tickers + ["SPY"])))

    # Fetch with lookback prior to start_date for initial estimation
    start_dt = datetime.strptime(settings.start_date, "%Y-%m-%d")
    lookback_start = (start_dt - timedelta(days=365)).strftime("%Y-%m-%d")

    try:
        all_prices = get_ticker_prices(all_tickers, start=lookback_start, end=settings.end_date)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Price fetching failed for backtest: {exc}")

    available_tickers = [t for t in tickers if t in all_prices.columns]
    if len(available_tickers) < 2:
        raise HTTPException(status_code=400, detail="Insufficient price history for chosen tickers.")

    # Filter prices from start_date forward for performance evaluation
    eval_prices = all_prices.loc[all_prices.index >= settings.start_date]
    if len(eval_prices) < 10:
        raise HTTPException(status_code=400, detail="Not enough trading days in chosen date range.")

    daily_returns = eval_prices[available_tickers].pct_change(fill_method=None).dropna()
    eval_dates = daily_returns.index

    # Determine rebalancing schedule
    rebalance_dates = set()
    if settings.trading_period.lower() == "daily":
        rebalance_dates = set(eval_dates)
    else:  # Monthly
        current_m = -1
        for dt in eval_dates:
            if dt.month != current_m:
                rebalance_dates.add(dt)
                current_m = dt.month

    # Always ensure first evaluation day is a rebalance day
    rebalance_dates.add(eval_dates[0])

    # Benchmark tracking (SPY with same initial_value and recurring periodic budget)
    has_spy = "SPY" in eval_prices.columns
    spy_units = (settings.initial_value / float(eval_prices["SPY"].iloc[0])) if has_spy else 0.0

    # Walk-forward simulation
    portfolio_equity = settings.initial_value
    total_capital_invested = settings.initial_value
    current_weights = {t: 1.0 / len(available_tickers) for t in available_tickers}

    equity_points = []
    rebalance_log = []

    running_max = portfolio_equity
    portfolio_daily_returns = []

    for idx, dt in enumerate(eval_dates):
        # On rebalance date: inject recurring budget (except day 0 which already has initial_value)
        if dt in rebalance_dates and idx > 0 and settings.budget > 0:
            portfolio_equity += settings.budget
            total_capital_invested += settings.budget
            if has_spy:
                spy_price_today = float(eval_prices["SPY"].loc[dt])
                spy_units += (settings.budget / spy_price_today)

        # Check if today is a rebalance date to re-optimize weights
        if dt in rebalance_dates:
            # Historical slice up to today (including lookback)
            hist_slice = all_prices.loc[all_prices.index <= dt]
            if len(hist_slice) >= 30:
                current_weights = calculate_rebalance_weights(
                    strategy=settings.strategy,
                    hist_prices=hist_slice,
                    active_tickers=available_tickers,
                    views=settings.views,
                    confidence=settings.confidence,
                    min_alloc=settings.min_alloc,
                    max_alloc=settings.max_alloc,
                    use_garch=settings.use_garch,
                    use_arima=settings.use_arima,
                )
                rebalance_log.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "weights": {t: round(w, 4) for t, w in current_weights.items()},
                    "portfolio_value": round(portfolio_equity, 2),
                    "capital_invested": round(total_capital_invested, 2),
                    "garch_applied": settings.use_garch,
                    "arima_applied": settings.use_arima,
                })

        # Apply daily return to portfolio
        day_ret_vec = daily_returns.loc[dt]
        w_vec = np.array([current_weights.get(t, 0.0) for t in available_tickers])
        day_port_return = float(np.dot(w_vec, day_ret_vec.to_numpy()))
        portfolio_daily_returns.append(day_port_return)

        portfolio_equity *= (1.0 + day_port_return)

        # Track benchmark
        if has_spy:
            spy_curr = float(eval_prices["SPY"].loc[dt])
            benchmark_equity = spy_units * spy_curr
        else:
            benchmark_equity = total_capital_invested

        # Drawdown
        running_max = max(running_max, portfolio_equity)
        dd_pct = ((portfolio_equity - running_max) / running_max * 100.0) if running_max > 0 else 0.0

        equity_points.append({
            "date": dt.strftime("%Y-%m-%d"),
            "portfolio_value": round(portfolio_equity, 2),
            "benchmark_value": round(benchmark_equity, 2),
            "capital_invested": round(total_capital_invested, 2),
            "drawdown_pct": round(dd_pct, 2),
        })

    # Summary performance metrics
    total_days = len(eval_dates)
    total_profit = portfolio_equity - total_capital_invested
    total_return_pct = (total_profit / total_capital_invested) * 100.0 if total_capital_invested > 0 else 0.0
    years = max(total_days / 252.0, 0.05)
    cagr_pct = (((portfolio_equity / total_capital_invested) ** (1.0 / years)) - 1.0) * 100.0 if portfolio_equity > 0 else -100.0

    ret_series = pd.Series(portfolio_daily_returns)
    ann_vol_pct = float(ret_series.std() * np.sqrt(252) * 100.0) if len(ret_series) > 5 else 0.0
    sharpe = float(((cagr_pct / 100.0) - 0.035) / max(ann_vol_pct / 100.0, 1e-4))

    all_dds = [pt["drawdown_pct"] for pt in equity_points]
    max_drawdown_pct = float(abs(min(all_dds))) if all_dds else 0.0

    win_rate_pct = float(np.mean(ret_series > 0) * 100.0) if len(ret_series) > 0 else 0.0

    benchmark_final = equity_points[-1]["benchmark_value"] if equity_points else total_capital_invested
    benchmark_return_pct = ((benchmark_final - total_capital_invested) / total_capital_invested) * 100.0 if total_capital_invested > 0 else 0.0

    return {
        "settings": settings.model_dump(),
        "summary": {
            "initial_value": round(settings.initial_value, 2),
            "periodic_budget": round(settings.budget, 2),
            "total_capital_invested": round(total_capital_invested, 2),
            "final_portfolio_value": round(portfolio_equity, 2),
            "total_profit": round(total_profit, 2),
            "total_return_pct": round(total_return_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "annualized_volatility_pct": round(ann_vol_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "win_rate_pct": round(win_rate_pct, 1),
            "total_trading_days": total_days,
            "use_garch": settings.use_garch,
            "use_arima": settings.use_arima,
            "benchmark_final_value": round(benchmark_final, 2),
            "benchmark_return_pct": round(benchmark_return_pct, 2),
        },
        "equity_curve": equity_points,
        "rebalance_log": rebalance_log[:30],
    }
