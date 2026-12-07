"""ETFs and Stock Ticker Router (FastAPI Blueprint).

Purely functional implementation for ETF search, historical pricing (1M to 5Y),
Monte Carlo forward price projections, and quantitative factors.
"""

from __future__ import annotations
import yfinance as yf
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from server.get_prices import get_ticker_prices
from server.mc import run_monte_carlo, mcVaR, mcCVaR

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/etfs", tags=["etfs"])

POPULAR_ETFS = [
    {"ticker": "SPY", "name": "SPDR S&P 500 ETF Trust", "category": "Large Cap Blend"},
    {"ticker": "QQQ", "name": "Invesco QQQ Trust (Nasdaq 100)", "category": "Large Cap Growth"},
    {"ticker": "VTI", "name": "Vanguard Total Stock Market ETF", "category": "Total Market"},
    {"ticker": "VOO", "name": "Vanguard S&P 500 ETF", "category": "Large Cap Blend"},
    {"ticker": "IVV", "name": "iShares Core S&P 500 ETF", "category": "Large Cap Blend"},
    {"ticker": "IWM", "name": "iShares Russell 200 Small-Cap ETF", "category": "Small Cap"},
    {"ticker": "TLT", "name": "iShares 20+ Year Treasury Bond ETF", "category": "Long-Term Treasury"},
    {"ticker": "GLD", "name": "SPDR Gold Shares ETF", "category": "Commodity / Gold"},
    {"ticker": "BND", "name": "Vanguard Total Bond Market ETF", "category": "Aggregate Bond"},
    {"ticker": "VNQ", "name": "Vanguard Real Estate Index Fund", "category": "Real Estate"},
    {"ticker": "EEM", "name": "iShares MSCI Emerging Markets ETF", "category": "Emerging Markets"},
    {"ticker": "XLF", "name": "Financial Select Sector SPDR Fund", "category": "Financials"},
    {"ticker": "XLK", "name": "Technology Select Sector SPDR Fund", "category": "Technology"},
    {"ticker": "XLE", "name": "Energy Select Sector SPDR Fund", "category": "Energy"},
    {"ticker": "AAPL", "name": "Apple Inc.", "category": "Mega-Cap Tech"},
    {"ticker": "MSFT", "name": "Microsoft Corporation", "category": "Mega-Cap Tech"},
    {"ticker": "NVDA", "name": "NVIDIA Corporation", "category": "Semiconductors"},
    {"ticker": "AMZN", "name": "Amazon.com Inc.", "category": "Consumer Cyclical"},
    {"ticker": "GOOGL", "name": "Alphabet Inc.", "category": "Communication"},
]


def resolve_date_range(range_str: str) -> str:
    """Pure functional helper to convert 1m, 3m, 6m, 1y, 5y into ISO start date."""
    now = datetime.utcnow()
    mapping = {
        "1m": now - timedelta(days=32),
        "3m": now - timedelta(days=93),
        "6m": now - timedelta(days=183),
        "1y": now - timedelta(days=366),
        "5y": now - timedelta(days=5 * 365 + 5),
    }
    target = mapping.get(range_str.lower(), now - timedelta(days=366))
    return target.strftime("%Y-%m-%d")


@router.get("/search")
def search_etfs(q: str = Query("", min_length=0)):
    """Search for ETFs and stocks matching query."""
    query = q.strip().upper()
    if not query:
        return POPULAR_ETFS[:10]
    search_results = yf.Search(query, max_results=5)
    logger.info(f"YF results {search_results}")
    results = []
    for item in search_results.quotes:
        # if item.get("quoteType") != "ETF":
        #     continue

        results.append({
            "ticker": item.get("symbol"),
            "name": item.get("shortname") or item.get("longname"),
            "category": item.get("typeDisp", "ETF")
        })
    return results


@router.get("/{ticker}")
def get_etf_details(
    ticker: str,
    time_range: str = Query("1y", alias="range", pattern="^(1m|3m|6m|1y|5y)$"),
):
    """
    Returns current price, historical price graph (1m to 5y),
    Monte Carlo prediction on where it is heading, and quantitative factors.
    """
    clean_ticker = ticker.strip().upper()
    start_date = resolve_date_range(time_range)

    try:
        prices_df = get_ticker_prices([clean_ticker], start=start_date)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Price data not found for ticker '{clean_ticker}': {exc}")

    if clean_ticker not in prices_df.columns or len(prices_df[clean_ticker]) < 5:
        raise HTTPException(status_code=404, detail=f"Insufficient observations for {clean_ticker}")

    series = prices_df[clean_ticker].dropna()
    current_price = float(series.iloc[-1])
    prev_price = float(series.iloc[-2]) if len(series) > 1 else current_price
    price_change_1d = float(current_price - prev_price)
    price_change_1d_pct = float((current_price / prev_price - 1.0) * 100.0) if prev_price > 0 else 0.0

    # Historical Graph Data
    graph_data = [
        {"date": dt.strftime("%Y-%m-%d"), "price": round(float(val), 2)}
        for dt, val in series.items()
    ]

    # Quantitative Factors
    returns_series = series.pct_change(fill_method=None).dropna()
    total_period_return = float((current_price / series.iloc[0] - 1.0) * 100.0)
    ann_volatility = float(returns_series.std() * np.sqrt(252)) if len(returns_series) > 5 else 0.15

    # Moving Averages
    sma_50 = float(series.tail(50).mean()) if len(series) >= 50 else current_price
    sma_200 = float(series.tail(200).mean()) if len(series) >= 200 else current_price

    # Period High & Low
    period_high = float(series.max())
    period_low = float(series.min())

    # Max Drawdown
    peak = series.cummax()
    drawdown = (series - peak) / peak
    max_drawdown = float(abs(drawdown.min()) * 100.0)

    # Sharpe ratio
    years = max(len(series) / 252.0, 0.08)
    cagr = float((current_price / series.iloc[0]) ** (1.0 / years) - 1.0) if current_price > 0 else 0.0
    sharpe_ratio = float((cagr - 0.035) / max(ann_volatility, 1e-4))

    # Monte Carlo Forward Prediction on where this ETF is heading
    # Uses run_monte_carlo from mc.py with T=60 trading days
    T_forecast = 60
    mc_sims = 250

    daily_mean = pd.Series([returns_series.mean()], index=[clean_ticker])
    daily_cov = pd.DataFrame([[returns_series.var()]], index=[clean_ticker], columns=[clean_ticker])
    weights = {clean_ticker: 1.0}

    # Invoke run_monte_carlo from mc.py
    sim_paths = run_monte_carlo(
        weights=weights,
        meanReturns=daily_mean,
        covMatrix=daily_cov,
        initial_value=current_price,
        mc_sims=mc_sims,
        T=T_forecast,
        plot=False,
        tickers=[clean_ticker],
    )

    terminal_prices = pd.Series(sim_paths[-1, :])
    var_dollar = float(current_price - mcVaR(terminal_prices, alpha=5))
    cvar_dollar = float(current_price - mcCVaR(terminal_prices, alpha=5))

    expected_future_price = float(terminal_prices.mean())
    median_future_price = float(terminal_prices.median())
    drift_pct = float((expected_future_price - current_price) / current_price * 100.0)

    # Forecast cone time series for forward chart
    forecast_cone = []
    now = datetime.utcnow()
    step = max(1, T_forecast // 20)
    for idx in range(0, T_forecast, step):
        slice_vals = sim_paths[idx, :]
        future_dt = (now + timedelta(days=int((idx + 1) * (365 / 252)))).strftime("%b %d")
        forecast_cone.append({
            "day": idx + 1,
            "date": future_dt,
            "p5": round(float(np.percentile(slice_vals, 5)), 2),
            "p25": round(float(np.percentile(slice_vals, 25)), 2),
            "median": round(float(np.percentile(slice_vals, 50)), 2),
            "p75": round(float(np.percentile(slice_vals, 75)), 2),
            "p95": round(float(np.percentile(slice_vals, 95)), 2),
        })

    name = next((item["name"] for item in POPULAR_ETFS if item["ticker"] == clean_ticker), f"{clean_ticker} Asset")
    category = next((item["category"] for item in POPULAR_ETFS if item["ticker"] == clean_ticker), "Exchange Traded Fund")

    return {
        "ticker": clean_ticker,
        "name": name,
        "category": category,
        "current_price": round(current_price, 2),
        "change_1d": round(price_change_1d, 2),
        "change_1d_pct": round(price_change_1d_pct, 2),
        "range_selected": time_range,
        "period_high": round(period_high, 2),
        "period_low": round(period_low, 2),
        "total_period_return_pct": round(total_period_return, 2),
        "factors": {
            "annualized_volatility_pct": round(ann_volatility * 100.0, 2),
            "sharpe_ratio": round(sharpe_ratio, 2),
            "cagr_pct": round(cagr * 100.0, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "sma_50": round(sma_50, 2),
            "sma_200": round(sma_200, 2),
            "above_sma_50": bool(current_price >= sma_50),
            "above_sma_200": bool(current_price >= sma_200),
        },
        "historical_prices": graph_data,
        "monte_carlo_prediction": {
            "horizon_days": T_forecast,
            "simulations": mc_sims,
            "expected_terminal_price": round(expected_future_price, 2),
            "median_terminal_price": round(median_future_price, 2),
            "drift_pct": round(drift_pct, 2),
            "var_95_dollar": round(var_dollar, 2),
            "cvar_95_dollar": round(cvar_dollar, 2),
            "forecast_cone": forecast_cone,
        },
    }
