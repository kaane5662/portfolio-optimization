"""Walk-Forward Strategy Backtesting Service.

Supports Black-Litterman, MVO Max Sharpe, and Equal Weight strategies with
optional GARCH(1,1) conditional covariance, ARIMA(1,0,1) return projections,
and per-rebalance AI sentiment news merging from server/sentiment.py.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from pypfopt import EfficientFrontier, objective_functions

from server.arima_model import forecast_arima_returns
from server.bl import compute_bl
from server.garch_model import forecast_garch_covariance
from server.get_prices import get_ticker_prices
from server.m_V_o import calculate_mvo
from server.services.sentiment import select_tickers_via_sentiment

logger = logging.getLogger(__name__)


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
    use_garch: bool = Field(False, description="Use GARCH(1,1) conditional covariance matrix")
    use_arima: bool = Field(False, description="Use ARIMA(1,0,1) model to project expected returns")
    use_sentiment: bool = Field(False, description="Toggle AI sentiment analysis during rebalance periods")
    sentiment_top_n: int = Field(5, ge=1, le=15, description="Top K bullish stocks from sentiment analysis per rebalance")
    sentiment_categories: Optional[List[str]] = Field(None, description="Optional news categories filter for sentiment.py")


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
    """Compute optimal allocation weights on a rebalance date."""
    n = len(active_tickers)
    if n == 0:
        return {}
    if strategy == "equal_weight":
        return {t: 1.0 / n for t in active_tickers}

    sub_prices = hist_prices[active_tickers]
    market_prices = hist_prices["SPY"] if "SPY" in hist_prices.columns else sub_prices[sub_prices.columns[0]]

    conditional_cov = None
    if use_garch:
        try:
            rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(rets) >= 20:
                garch_cov, _ = forecast_garch_covariance(rets)
                conditional_cov = garch_cov
        except Exception as exc:
            logger.warning("GARCH covariance calculation failed, falling back: %s", exc)

    projected_returns = None
    if use_arima:
        try:
            rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(rets) >= 20:
                projected_returns = forecast_arima_returns(rets, plot=False)
        except Exception as exc:
            logger.warning("ARIMA returns forecasting failed, falling back: %s", exc)

    if strategy == "black_litterman":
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


def run_backtest_service(settings: BacktestSettings) -> Dict[str, Any]:
    """
    Execute a walk-forward backtest using the configured parameters.
    Raises ValueError on validation/price gaps or RuntimeError on external sentiment errors.
    """
    base_tickers = list(dict.fromkeys([t.strip().upper() for t in settings.tickers if t.strip()]))
    if len(base_tickers) < 2:
        raise ValueError("Backtest requires at least 2 tickers.")

    initial_fetch_tickers = sorted(list(set(base_tickers + ["SPY"])))
    start_dt = datetime.strptime(settings.start_date, "%Y-%m-%d")
    lookback_start = (start_dt - timedelta(days=365)).strftime("%Y-%m-%d")

    try:
        all_prices = get_ticker_prices(initial_fetch_tickers, start=lookback_start, end=settings.end_date)
    except Exception as exc:
        raise ValueError(f"Price fetching failed for backtest: {exc}") from exc

    available_base_tickers = [t for t in base_tickers if t in all_prices.columns]
    if len(available_base_tickers) < 2:
        raise ValueError("Insufficient price history for chosen tickers.")

    eval_prices = all_prices.loc[all_prices.index >= settings.start_date]
    if len(eval_prices) < 10:
        raise ValueError("Not enough trading days in chosen date range.")

    daily_returns_all = all_prices.pct_change(fill_method=None)
    eval_dates = eval_prices[available_base_tickers].pct_change(fill_method=None).dropna().index

    rebalance_dates = set()
    if settings.trading_period.lower() == "daily":
        rebalance_dates = set(eval_dates)
    else:
        current_m = -1
        for dt in eval_dates:
            if dt.month != current_m:
                rebalance_dates.add(dt)
                current_m = dt.month

    rebalance_dates.add(eval_dates[0])

    has_spy = "SPY" in eval_prices.columns
    spy_units = (settings.initial_value / float(eval_prices["SPY"].iloc[0])) if has_spy else 0.0

    portfolio_equity = settings.initial_value
    total_capital_invested = settings.initial_value
    current_weights = {t: 1.0 / len(available_base_tickers) for t in available_base_tickers}

    equity_points: List[Dict[str, Any]] = []
    rebalance_log: List[Dict[str, Any]] = []

    running_max = portfolio_equity
    portfolio_daily_returns: List[float] = []

    failed_ai_tickers: set[str] = set()
    sentiment_scans: List[Dict[str, Any]] = []
    merged_ai_tickers_seen: List[str] = []
    aggregated_ai_assets: Dict[str, Dict[str, Any]] = {}
    prev_rebalance_dt: Optional[pd.Timestamp] = None

    for idx, dt in enumerate(eval_dates):
        if dt in rebalance_dates and idx > 0 and settings.budget > 0:
            portfolio_equity += settings.budget
            total_capital_invested += settings.budget
            if has_spy:
                spy_price_today = float(eval_prices["SPY"].loc[dt])
                spy_units += (settings.budget / spy_price_today)

        if dt in rebalance_dates:
            rebalance_tickers = list(available_base_tickers)
            rebalance_views = dict(settings.views)
            rebalance_confidence = dict(settings.confidence)
            ai_tickers_this_rebalance: List[str] = []

            if settings.use_sentiment:
                news_end_dt = dt.date()
                if prev_rebalance_dt is not None and (news_end_dt - prev_rebalance_dt.date()).days >= 5:
                    news_start_dt = max(prev_rebalance_dt.date(), news_end_dt - timedelta(days=30))
                else:
                    news_start_dt = news_end_dt - timedelta(days=7)

                try:
                    sentiment_res = select_tickers_via_sentiment(
                        start_date=news_start_dt.isoformat(),
                        end_date=news_end_dt.isoformat(),
                        top_n=settings.sentiment_top_n,
                        limit=5,
                        min_sentiment=0.2,
                        min_articles=3,
                        categories=settings.sentiment_categories,
                    )
                except ValueError:
                    raise
                except Exception as exc:
                    logger.warning("Sentiment analysis failed at rebalance %s: %s", dt.strftime("%Y-%m-%d"), exc)
                    raise RuntimeError(f"AI sentiment ticker selection failed: {exc}") from exc

                for cand in sentiment_res.get("selected_tickers", []):
                    if cand in failed_ai_tickers:
                        continue
                    if cand not in all_prices.columns:
                        try:
                            cand_df = get_ticker_prices([cand], start=lookback_start, end=settings.end_date)
                            if (
                                cand in cand_df.columns
                                and len(cand_df.loc[cand_df.index <= dt].dropna()) >= 30
                                and len(cand_df.loc[cand_df.index >= dt].dropna()) >= 2
                            ):
                                all_prices[cand] = cand_df[cand].reindex(all_prices.index).ffill()
                                daily_returns_all[cand] = all_prices[cand].pct_change(fill_method=None)
                            else:
                                failed_ai_tickers.add(cand)
                                continue
                        except Exception:
                            failed_ai_tickers.add(cand)
                            continue

                    if (
                        cand in all_prices.columns
                        and len(all_prices.loc[all_prices.index <= dt, cand].dropna()) >= 30
                        and len(all_prices.loc[all_prices.index >= dt, cand].dropna()) >= 2
                    ):
                        ai_tickers_this_rebalance.append(cand)
                        if cand not in merged_ai_tickers_seen:
                            merged_ai_tickers_seen.append(cand)
                    else:
                        failed_ai_tickers.add(cand)

                rebalance_tickers = list(dict.fromkeys(available_base_tickers + ai_tickers_this_rebalance))

                for t in ai_tickers_this_rebalance:
                    if t in sentiment_res.get("suggested_views", {}):
                        rebalance_views.setdefault(t, sentiment_res["suggested_views"][t])
                    if t in sentiment_res.get("suggested_confidence", {}):
                        rebalance_confidence.setdefault(t, sentiment_res["suggested_confidence"][t])

                valid_ai_set = set(ai_tickers_this_rebalance)
                for asset in sentiment_res.get("selected_assets", []):
                    if asset["ticker"] in valid_ai_set:
                        aggregated_ai_assets[asset["ticker"]] = asset

                sentiment_scans.append({
                    "rebalance_date": dt.strftime("%Y-%m-%d"),
                    "news_window": f"{news_start_dt.isoformat()} -> {news_end_dt.isoformat()}",
                    "headlines_processed": sentiment_res.get("headlines_processed", 0),
                    "tickers_discovered": sentiment_res.get("tickers_discovered", 0),
                    "ai_tickers_merged": ai_tickers_this_rebalance,
                })

            cols_needed = list(dict.fromkeys(rebalance_tickers + (["SPY"] if "SPY" in all_prices.columns else [])))
            hist_slice = all_prices.loc[all_prices.index <= dt, cols_needed].dropna()
            if len(hist_slice) >= 30:
                eff_min_alloc = min(settings.min_alloc, 0.85 / len(rebalance_tickers))
                eff_max_alloc = max(settings.max_alloc, 1.0 / len(rebalance_tickers) + 0.05)
                current_weights = calculate_rebalance_weights(
                    strategy=settings.strategy,
                    hist_prices=hist_slice,
                    active_tickers=rebalance_tickers,
                    views=rebalance_views,
                    confidence=rebalance_confidence,
                    min_alloc=eff_min_alloc,
                    max_alloc=eff_max_alloc,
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
                    "sentiment_applied": settings.use_sentiment,
                    "ai_tickers_merged": ai_tickers_this_rebalance,
                })

            prev_rebalance_dt = dt

        day_port_return = 0.0
        for t, w in current_weights.items():
            if w > 0 and t in daily_returns_all.columns:
                r_val = daily_returns_all.at[dt, t]
                if pd.notna(r_val):
                    day_port_return += float(w) * float(r_val)
        portfolio_daily_returns.append(day_port_return)
        portfolio_equity *= (1.0 + day_port_return)

        if has_spy:
            spy_curr = float(eval_prices["SPY"].loc[dt])
            benchmark_equity = spy_units * spy_curr
        else:
            benchmark_equity = total_capital_invested

        running_max = max(running_max, portfolio_equity)
        dd_pct = ((portfolio_equity - running_max) / running_max * 100.0) if running_max > 0 else 0.0

        equity_points.append({
            "date": dt.strftime("%Y-%m-%d"),
            "portfolio_value": round(portfolio_equity, 2),
            "benchmark_value": round(benchmark_equity, 2),
            "capital_invested": round(total_capital_invested, 2),
            "drawdown_pct": round(dd_pct, 2),
        })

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

    sentiment_report = None
    if settings.use_sentiment:
        sentiment_report = {
            "start_date": settings.start_date,
            "end_date": settings.end_date,
            "headlines_processed": sum(s["headlines_processed"] for s in sentiment_scans),
            "tickers_discovered": len({t for s in sentiment_scans for t in s["ai_tickers_merged"]}),
            "selected_tickers": merged_ai_tickers_seen,
            "selected_assets": list(aggregated_ai_assets.values()),
            "rebalance_scans": sentiment_scans,
        }

    tickers_used = list(dict.fromkeys(available_base_tickers + merged_ai_tickers_seen))

    return {
        "settings": settings.model_dump(),
        "tickers_used": tickers_used,
        "sentiment_report": sentiment_report,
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
            "use_sentiment": settings.use_sentiment,
            "benchmark_final_value": round(benchmark_final, 2),
            "benchmark_return_pct": round(benchmark_return_pct, 2),
        },
        "equity_curve": equity_points,
        "rebalance_log": rebalance_log[:30],
    }
