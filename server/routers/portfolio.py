"""Portfolio Router (FastAPI Blueprint).

Purely functional implementation for portfolio tracking, Black-Litterman integration,
Monte Carlo drift forecasting, and simulated daily investments integrating user views and confidence.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from pypfopt import EfficientFrontier, objective_functions

from server.db.database import get_db, get_default_user
from server.db.models import Transaction, User
from server.get_prices import get_ticker_prices
from server.m_V_o import calculate_mvo
from server.bl import compute_bl
from server.mc import run_monte_carlo, mcVaR, mcCVaR
from server.garch_model import forecast_garch_covariance
from server.arima_model import forecast_arima_returns

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])

# In-memory price cache to avoid Yahoo Finance rate limits
_PRICE_CACHE: Dict[str, tuple[float, pd.DataFrame]] = {}
CACHE_TTL = 300.0  # 5 minutes


def fetch_cached_prices_func(tickers: List[str], start: str = "2024-01-01") -> pd.DataFrame:
    """Pure functional cached price fetcher."""
    clean_tickers = sorted(list(set(tickers)))
    cache_key = f"{','.join(clean_tickers)}_{start}"
    now = datetime.utcnow().timestamp()

    if cache_key in _PRICE_CACHE:
        cache_time, df = _PRICE_CACHE[cache_key]
        if now - cache_time < CACHE_TTL:
            return df.copy()

    try:
        df = get_ticker_prices(clean_tickers, start=start)
        _PRICE_CACHE[cache_key] = (now, df)
        return df.copy()
    except Exception as exc:
        logger.warning("Error fetching prices via get_ticker_prices: %s", exc)
        if cache_key in _PRICE_CACHE:
            return _PRICE_CACHE[cache_key][1].copy()
        raise


def calculate_holdings_from_transactions(transactions: List[Transaction]) -> Dict[str, Dict[str, float]]:
    """Pure functional helper to compute net units and cost basis per ticker."""
    holdings: Dict[str, Dict[str, float]] = {}
    for tx in transactions:
        t = tx.ticker.upper()
        if t not in holdings:
            holdings[t] = {"units": 0.0, "total_cost": 0.0}

        if tx.position:  # Bought
            holdings[t]["units"] += tx.units
            holdings[t]["total_cost"] += tx.total_price
        else:  # Sold
            holdings[t]["units"] = max(0.0, holdings[t]["units"] - tx.units)
            holdings[t]["total_cost"] = max(0.0, holdings[t]["total_cost"] - tx.total_price)

    # Filter out closed positions
    return {t: h for t, h in holdings.items() if h["units"] > 1e-4}


@router.get("")
def get_portfolio(db: Session = Depends(get_db)):
    """
    Returns current portfolio value, total volatility, expected returns,
    holdings, and percentage allocations using yfinance final stock prices.
    """
    user = get_default_user(db)
    txs = db.query(Transaction).filter(Transaction.user_id == user.id).all()
    holdings_dict = calculate_holdings_from_transactions(txs)

    if not holdings_dict:
        return {
            "user": user.to_dict(),
            "portfolio_value": 0.0,
            "expected_annual_return": 0.0,
            "total_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "holdings": [],
            "allocations": {},
        }

    tickers = list(holdings_dict.keys())
    prices_df = fetch_cached_prices_func(tickers, start="2024-01-01")

    holdings_list = []
    total_portfolio_value = 0.0

    # Calculate current value using units and yfinance final stock price for that period
    for ticker, h_data in holdings_dict.items():
        units = h_data["units"]
        total_cost = h_data["total_cost"]
        avg_cost = total_cost / units if units > 0 else 0.0

        if ticker in prices_df.columns and len(prices_df[ticker]) > 0:
            final_price = float(prices_df[ticker].iloc[-1])
        else:
            final_price = avg_cost

        mkt_value = units * final_price
        total_portfolio_value += mkt_value

        pnl = mkt_value - total_cost
        pnl_pct = (pnl / total_cost * 100.0) if total_cost > 0 else 0.0

        holdings_list.append({
            "ticker": ticker,
            "units": round(units, 4),
            "avg_cost": round(avg_cost, 2),
            "current_price": round(final_price, 2),
            "market_value": round(mkt_value, 2),
            "total_cost": round(total_cost, 2),
            "unrealized_pnl": round(pnl, 2),
            "unrealized_pnl_pct": round(pnl_pct, 2),
        })

    # Compute percentage allocations
    allocations = {}
    for h in holdings_list:
        alloc = round(h["market_value"] / total_portfolio_value, 4) if total_portfolio_value > 0 else 0.0
        h["allocated"] = alloc
        allocations[h["ticker"]] = alloc

    # Compute expected return & total volatility using calculate_mvo from m_V_o.py
    exp_return = 0.12
    volatility = 0.15
    sharpe = 0.80

    try:
        available_tickers = [t for t in tickers if t in prices_df.columns]
        if len(available_tickers) >= 2:
            mvo_res = calculate_mvo(prices_df[available_tickers])
            cov_mat = mvo_res["cov_matrix"].loc[available_tickers, available_tickers].to_numpy()
            mean_ret = mvo_res["exp_returns_mean"].loc[available_tickers].to_numpy()

            w_vec = np.array([allocations.get(t, 0.0) for t in available_tickers])
            sum_w = np.sum(w_vec)
            if sum_w > 0:
                w_vec = w_vec / sum_w
                exp_return = float(np.dot(w_vec, mean_ret))
                port_var = float(w_vec.T @ cov_mat @ w_vec)
                volatility = float(np.sqrt(max(port_var, 1e-6)))
                sharpe = float((exp_return - 0.035) / max(volatility, 1e-4))
    except Exception as exc:
        logger.warning("Could not calculate MVO metrics: %s", exc)

    return {
        "user": user.to_dict(),
        "portfolio_value": round(total_portfolio_value, 2),
        "expected_annual_return": round(exp_return, 4),
        "total_volatility": round(volatility, 4),
        "sharpe_ratio": round(sharpe, 4),
        "holdings": holdings_list,
        "allocations": allocations,
    }


@router.get("/forecast")
def get_portfolio_forecast(
    horizon_days: int = Query(default=100, ge=10, le=504),
    sims: int = Query(default=300, ge=50, le=1000),
    alpha: float = Query(default=5.0, ge=1.0, le=20.0),
    db: Session = Depends(get_db),
):
    """
    Computes expected drift and runs Monte Carlo simulation using run_monte_carlo from mc.py.
    """
    user = get_default_user(db)
    txs = db.query(Transaction).filter(Transaction.user_id == user.id).all()
    holdings_dict = calculate_holdings_from_transactions(txs)

    if not holdings_dict:
        raise HTTPException(status_code=400, detail="Portfolio has no active holdings to simulate.")

    tickers = list(holdings_dict.keys())
    prices_df = fetch_cached_prices_func(tickers, start="2024-01-01")
    available_tickers = [t for t in tickers if t in prices_df.columns]

    if not available_tickers:
        raise HTTPException(status_code=400, detail="No price observations available for holdings.")

    # Calculate current valuation
    total_val = sum(holdings_dict[t]["units"] * float(prices_df[t].iloc[-1]) for t in available_tickers)
    weights = {t: (holdings_dict[t]["units"] * float(prices_df[t].iloc[-1])) / total_val for t in available_tickers}

    # Use calculate_mvo from m_V_o.py to get mean returns and covariance matrix
    sub_prices = prices_df[available_tickers]
    mvo_res = calculate_mvo(sub_prices)
    mean_returns = mvo_res["exp_returns_mean"]
    cov_matrix = mvo_res["cov_matrix"]

    # Convert to daily scale for daily step simulation in mc.py
    daily_mean = mean_returns / 252.0
    daily_cov = cov_matrix / 252.0

    # Invoke run_monte_carlo from mc.py
    portfolio_sims = run_monte_carlo(
        weights=weights,
        meanReturns=daily_mean,
        covMatrix=daily_cov,
        initial_value=total_val,
        mc_sims=sims,
        T=horizon_days,
        plot=False,
        tickers=available_tickers,
    )

    port_results = pd.Series(portfolio_sims[-1, :])

    # Value-at-Risk and CVaR from mc.py
    var_dollar = float(total_val - mcVaR(port_results, alpha=alpha))
    cvar_dollar = float(total_val - mcCVaR(port_results, alpha=alpha))

    expected_terminal_val = float(port_results.mean())
    median_terminal_val = float(port_results.median())
    expected_drift_pct = float((expected_terminal_val - total_val) / total_val * 100.0)

    # Sample time steps for cone of uncertainty chart
    time_points = []
    step = max(1, horizon_days // 30)
    indices = list(range(0, horizon_days, step))
    if indices[-1] != horizon_days - 1:
        indices.append(horizon_days - 1)

    now = datetime.utcnow()
    for idx in indices:
        slice_vals = portfolio_sims[idx, :]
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

    prob_profit = float(np.mean(port_results >= total_val) * 100.0)

    return {
        "portfolio_value": round(total_val, 2),
        "horizon_days": horizon_days,
        "simulations": sims,
        "expected_drift_pct": round(expected_drift_pct, 2),
        "expected_terminal_value": round(expected_terminal_val, 2),
        "median_terminal_value": round(median_terminal_val, 2),
        "var_dollar": round(var_dollar, 2),
        "var_pct": round(var_dollar / total_val * 100.0, 2) if total_val > 0 else 0.0,
        "cvar_dollar": round(cvar_dollar, 2),
        "cvar_pct": round(cvar_dollar / total_val * 100.0, 2) if total_val > 0 else 0.0,
        "prob_profit_pct": round(prob_profit, 1),
        "trajectory_cone": time_points,
    }


class ViewsRequest(BaseModel):
    views: Dict[str, float] = Field(..., description="Subjective return views, e.g. {'AAPL': 0.15}")
    confidence: Dict[str, float] = Field(..., description="Confidence levels, e.g. {'AAPL': 0.95}")
    min_alloc: Optional[float] = Field(0.05, description="Minimum allocation per stock/ETF for MVO")
    min_sharpe: Optional[float] = Field(0.5, description="Minimum Sharpe ratio target")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) model to project returns for views")


@router.post("/views")
def update_views_and_optimize(req: ViewsRequest, db: Session = Depends(get_db)):
    """
    Integrates user views and confidence into the Black-Litterman model and MVO.
    Directly calls compute_bl from bl.py and solves MVO max Sharpe ratio.
    Optionally projects expected return views using ARIMA(1,0,1).
    """
    user = get_default_user(db)

    # Update user settings in DB
    settings = dict(user.settings or {})
    settings["views"] = req.views
    settings["confidence"] = req.confidence
    if req.min_alloc is not None:
        settings["min_alloc"] = req.min_alloc
    if req.min_sharpe is not None:
        settings["min_sharpe"] = req.min_sharpe

    user.settings = settings
    db.commit()

    tickers = list(req.views.keys())
    if not tickers:
        raise HTTPException(status_code=400, detail="Views dictionary cannot be empty.")

    all_tickers = sorted(list(set(tickers + ["SPY"])))
    prices_df = fetch_cached_prices_func(all_tickers, start="2023-01-01")

    sub_prices = prices_df[[t for t in tickers if t in prices_df.columns]]
    market_prices = prices_df["SPY"] if "SPY" in prices_df.columns else sub_prices[sub_prices.columns[0]]

    views_ordered = {t: req.views[t] for t in sub_prices.columns}
    conf_ordered = [float(req.confidence.get(t, 0.75)) for t in sub_prices.columns]

    arima_rets_dict = None
    if req.use_arima:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                arima_rets = forecast_arima_returns(daily_rets, plot=False)
                views_ordered = {t: float(arima_rets.get(t, views_ordered[t])) for t in sub_prices.columns}
                arima_rets_dict = {t: round(float(arima_rets.get(t, 0.0)), 4) for t in sub_prices.columns}
        except Exception as exc:
            logger.warning("ARIMA view forecasting failed: %s", exc)

    # Directly invoke compute_bl from bl.py
    post_rets, post_cov, prior_rets = compute_bl(
        prices=sub_prices,
        market_prices=market_prices,
        views=views_ordered,
        views_confidence=conf_ordered,
        risk_free_rate=0.035,
        tau=0.05,
    )

    # Solve MVO using EfficientFrontier (as in m_V_o.py)
    ef = EfficientFrontier(post_rets, post_cov)
    ef.add_objective(objective_functions.L2_reg)

    min_alloc = req.min_alloc if req.min_alloc is not None else 0.02
    ef.add_constraint(lambda x: x >= min_alloc)
    ef.add_constraint(lambda x: x <= 0.45)

    try:
        opt_weights = ef.max_sharpe(risk_free_rate=0.035)
    except Exception:
        opt_weights = ef.min_volatility()

    perf = ef.portfolio_performance(risk_free_rate=0.035)
    clean_weights = {t: round(float(opt_weights.get(t, 0.0)), 4) for t in sub_prices.columns}

    # Normalize weights
    tot_w = sum(clean_weights.values())
    if tot_w > 0:
        clean_weights = {t: round(w / tot_w, 4) for t, w in clean_weights.items()}

    return {
        "user_settings": settings,
        "prior_returns": {t: round(float(prior_rets.get(t, 0.0)), 4) for t in sub_prices.columns},
        "posterior_returns": {t: round(float(post_rets.get(t, 0.0)), 4) for t in sub_prices.columns},
        "arima_projected_returns": arima_rets_dict,
        "optimal_allocations": clean_weights,
        "expected_annual_return": round(float(perf[0]), 4),
        "annual_volatility": round(float(perf[1]), 4),
        "sharpe_ratio": round(float(perf[2]), 4),
    }


class InvestRequest(BaseModel):
    daily_budget: Optional[float] = Field(None, description="Daily investment budget (defaults to monthly_budget / 21)")
    use_garch: Optional[bool] = Field(False, description="Use GARCH(1,1) conditional covariance for portfolio optimization")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) model to project expected returns rather than historical EMA/mean returns")


@router.post("/invest")
def execute_daily_investment(req: InvestRequest, db: Session = Depends(get_db)):
    """
    Simulates making daily investments using the financial instruments and user's monthly budget.
    Integrates the user config views and confidences for the Black-Litterman equation before
    passing it on to the Mean-Variance Optimization (MVO) model to calculate optimal allocations.
    Optionally forecasts dynamic next-day covariance using the GARCH(1,1) model
    and projected expected returns using the ARIMA(1,0,1) model.
    """
    user = get_default_user(db)
    settings = user.settings or {}
    monthly_budget = float(settings.get("monthly_budget", 5000.0))
    daily_budget = req.daily_budget if req.daily_budget is not None else (monthly_budget / 21.0)
    use_garch = req.use_garch if req.use_garch is not None else settings.get("use_garch", False)
    use_arima = req.use_arima if req.use_arima is not None else settings.get("use_arima", False)

    # 1. Read user config views and confidences
    user_views = settings.get("views", {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10})
    user_confidence = settings.get("confidence", {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80})
    min_alloc = float(settings.get("min_alloc", 0.05))

    tickers = list(user_views.keys())
    if not tickers:
        tickers = ["SPY", "QQQ", "TLT", "GLD"]

    all_tickers = sorted(list(set(tickers + ["SPY"])))
    prices_df = fetch_cached_prices_func(all_tickers, start="2023-01-01")
    available_tickers = [t for t in tickers if t in prices_df.columns]

    if len(available_tickers) < 2:
        raise HTTPException(status_code=400, detail="Insufficient price observations for investment allocation.")

    sub_prices = prices_df[available_tickers]
    market_prices = prices_df["SPY"] if "SPY" in prices_df.columns else sub_prices[sub_prices.columns[0]]

    views_ordered = {t: float(user_views.get(t, 0.10)) for t in available_tickers}
    conf_ordered = [float(user_confidence.get(t, 0.75)) for t in available_tickers]

    # Forecast ARIMA expected returns if requested
    projected_returns = None
    if use_arima:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                projected_returns = forecast_arima_returns(daily_rets, plot=False)
                views_ordered = {t: float(projected_returns.get(t, views_ordered.get(t, 0.10))) for t in available_tickers}
        except Exception as exc:
            logger.warning("ARIMA return forecasting failed in daily invest, falling back: %s", exc)

    # 2. Integrate user views & confidences into Black-Litterman model (compute_bl from bl.py)
    post_rets, post_cov, _ = compute_bl(
        prices=sub_prices,
        market_prices=market_prices,
        views=views_ordered,
        views_confidence=conf_ordered,
        risk_free_rate=0.035,
        tau=0.05,
    )

    # 3. Forecast GARCH conditional covariance if requested
    cov_to_use = post_cov
    conditional_vols = None
    if use_garch:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                garch_cov, vols = forecast_garch_covariance(daily_rets)
                cov_to_use = garch_cov
                conditional_vols = {t: round(float(vols.get(t, 0.0)), 4) for t in available_tickers}
        except Exception as exc:
            logger.warning("GARCH covariance computation failed during daily investment, falling back: %s", exc)

    # 4. Pass posterior returns & covariance into Mean-Variance Optimization (MVO)
    ef = EfficientFrontier(post_rets, cov_to_use)
    ef.add_objective(objective_functions.L2_reg)
    ef.add_constraint(lambda x: x >= min_alloc)
    ef.add_constraint(lambda x: x <= 0.45)

    try:
        opt_weights = ef.max_sharpe(risk_free_rate=0.035)
    except Exception:
        opt_weights = ef.min_volatility()

    clean_weights = {t: float(opt_weights.get(t, 0.0)) for t in available_tickers}
    tot_w = sum(clean_weights.values())
    norm_weights = {t: (clean_weights[t] / tot_w) if tot_w > 0 else (1.0 / len(available_tickers)) for t in available_tickers}

    # 5. Allocate daily budget and execute transactions
    executed = []
    now = datetime.utcnow()

    for ticker, alloc in norm_weights.items():
        if alloc <= 0.001:
            continue
        stock_price = float(prices_df[ticker].iloc[-1])
        allocated_dollar = daily_budget * alloc
        units = allocated_dollar / stock_price if stock_price > 0 else 0.0

        tx = Transaction(
            user_id=user.id,
            ticker=ticker,
            total_price=allocated_dollar,
            units=units,
            created=now,
            price=stock_price,
            allocated=alloc,
            position=True,  # bought
        )
        db.add(tx)
        executed.append({
            "ticker": ticker,
            "total_price": round(allocated_dollar, 2),
            "units": round(units, 4),
            "price": round(stock_price, 2),
            "allocated": round(alloc, 4),
            "position": True,
        })

    db.commit()
    return {
        "status": "success",
        "invested_today": round(daily_budget, 2),
        "use_garch": use_garch,
        "use_arima": use_arima,
        "conditional_volatilities": conditional_vols,
        "arima_projected_returns": {t: round(float(projected_returns[t]), 4) for t in available_tickers} if projected_returns is not None else None,
        "bl_weights_applied": {t: round(w, 4) for t, w in norm_weights.items()},
        "executed_transactions": executed,
    }


class InvestmentCalculationRequest(BaseModel):
    budget: Optional[float] = Field(None, description="Investment budget dollar amount (defaults to daily budget)")
    use_garch: Optional[bool] = Field(False, description="Use GARCH(1,1) conditional covariance")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) return projections")
    min_alloc: Optional[float] = Field(0.05, description="Minimum allocation per stock/ETF")
    tickers: Optional[List[str]] = Field(None, description="Optional custom tickers")


@router.post("/calculate")
def calculate_investment_allocation(req: InvestmentCalculationRequest, db: Session = Depends(get_db)):
    """
    Computes optimal target allocation weights, projected returns (ARIMA or historical),
    conditional volatility (GARCH or shrinkage), and suggested dollar/unit buys for a given budget
    without writing transactions to the database.
    """
    user = get_default_user(db)
    settings = user.settings or {}
    monthly_budget = float(settings.get("monthly_budget", 5000.0))
    budget = req.budget if req.budget is not None and req.budget > 0 else (monthly_budget / 21.0)

    user_views = settings.get("views", {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10})
    user_confidence = settings.get("confidence", {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80})
    min_alloc = req.min_alloc if req.min_alloc is not None else float(settings.get("min_alloc", 0.05))

    tickers = req.tickers if req.tickers and len(req.tickers) >= 2 else list(user_views.keys())
    if not tickers or len(tickers) < 2:
        tickers = ["SPY", "QQQ", "TLT", "GLD"]

    all_tickers = sorted(list(set(tickers + ["SPY"])))
    prices_df = fetch_cached_prices_func(all_tickers, start="2023-01-01")
    available_tickers = [t for t in tickers if t in prices_df.columns]

    if len(available_tickers) < 2:
        raise HTTPException(status_code=400, detail="Insufficient price observations for investment calculation.")

    sub_prices = prices_df[available_tickers]
    market_prices = prices_df["SPY"] if "SPY" in prices_df.columns else sub_prices[sub_prices.columns[0]]

    views_ordered = {t: float(user_views.get(t, 0.10)) for t in available_tickers}
    conf_ordered = [float(user_confidence.get(t, 0.75)) for t in available_tickers]

    # Forecast ARIMA expected returns if requested
    projected_returns = None
    if req.use_arima:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                projected_returns = forecast_arima_returns(daily_rets, plot=False)
                views_ordered = {t: float(projected_returns.get(t, views_ordered.get(t, 0.10))) for t in available_tickers}
        except Exception as exc:
            logger.warning("ARIMA forecasting failed in investment calculation: %s", exc)

    # Black-Litterman integration
    post_rets, post_cov, prior_rets = compute_bl(
        prices=sub_prices,
        market_prices=market_prices,
        views=views_ordered,
        views_confidence=conf_ordered,
        risk_free_rate=0.035,
        tau=0.05,
    )

    # Forecast GARCH conditional covariance if requested
    cov_to_use = post_cov
    conditional_vols = None
    if req.use_garch:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                garch_cov, vols = forecast_garch_covariance(daily_rets)
                cov_to_use = garch_cov
                conditional_vols = {t: round(float(vols.get(t, 0.0)), 4) for t in available_tickers}
        except Exception as exc:
            logger.warning("GARCH forecasting failed in calculation: %s", exc)

    # Solve MVO
    ef = EfficientFrontier(post_rets, cov_to_use)
    ef.add_objective(objective_functions.L2_reg)
    ef.add_constraint(lambda x: x >= min_alloc)
    ef.add_constraint(lambda x: x <= 0.45)

    try:
        opt_weights = ef.max_sharpe(risk_free_rate=0.035)
    except Exception:
        opt_weights = ef.min_volatility()

    perf = ef.portfolio_performance(risk_free_rate=0.035)
    clean_weights = {t: float(opt_weights.get(t, 0.0)) for t in available_tickers}
    tot_w = sum(clean_weights.values())
    norm_weights = {t: (clean_weights[t] / tot_w) if tot_w > 0 else (1.0 / len(available_tickers)) for t in available_tickers}

    allocation_breakdown = []
    for ticker, alloc in norm_weights.items():
        stock_price = float(prices_df[ticker].iloc[-1]) if len(prices_df[ticker]) > 0 else 0.0
        dollar_amt = budget * alloc
        units = (dollar_amt / stock_price) if stock_price > 0 else 0.0
        exp_ret = float(projected_returns[ticker]) if (projected_returns is not None and ticker in projected_returns) else float(post_rets.get(ticker, 0.10))

        allocation_breakdown.append({
            "ticker": ticker,
            "current_price": round(stock_price, 2),
            "allocated_weight": round(alloc, 4),
            "allocated_dollar": round(dollar_amt, 2),
            "shares_to_buy": round(units, 4),
            "projected_return": round(exp_ret, 4),
            "conditional_volatility": conditional_vols.get(ticker) if conditional_vols else None,
        })

    return {
        "budget": round(budget, 2),
        "use_garch": req.use_garch,
        "use_arima": req.use_arima,
        "expected_annual_return": round(float(perf[0]), 4),
        "annual_volatility": round(float(perf[1]), 4),
        "sharpe_ratio": round(float(perf[2]), 4),
        "allocations": allocation_breakdown,
    }


@router.get("/transactions")
def get_transactions(limit: int = 50, db: Session = Depends(get_db)):
    """Returns transaction history for the user."""
    user = get_default_user(db)
    txs = (
        db.query(Transaction)
        .filter(Transaction.user_id == user.id)
        .order_by(Transaction.created.desc())
        .limit(limit)
        .all()
    )
    return [tx.to_dict() for tx in txs]
