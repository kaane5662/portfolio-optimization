"""Portfolio Tracking, Optimization & Trading Service.

Encapsulates holdings calculation, valuation, Black-Litterman + MVO optimization,
ARIMA/GARCH projections, AI sentiment recommendations, investment calculation, and trade execution.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, objective_functions
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from server.arima_model import forecast_arima_returns
from server.bl import compute_bl
from server.db.database import get_default_user
from server.db.models import Transaction, User
from server.garch_model import forecast_garch_covariance
from server.get_prices import get_ticker_prices
from server.m_V_o import calculate_mvo
from server.services.monte_carlo import run_monte_carlo_from_prices
from server.services.sentiment import fetch_prices_resilient, select_tickers_via_sentiment

logger = logging.getLogger(__name__)

_PRICE_CACHE: Dict[str, tuple[float, pd.DataFrame]] = {}
CACHE_TTL = 300.0  # 5 minutes


def fetch_cached_prices_func(tickers: List[str], start: str = "2024-01-01") -> pd.DataFrame:
    """Cached price fetcher with resilient individual-ticker fallback."""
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
        try:
            df, _ = fetch_prices_resilient(clean_tickers, start=start, min_rows=5)
            _PRICE_CACHE[cache_key] = (now, df)
            return df.copy()
        except Exception:
            if cache_key in _PRICE_CACHE:
                return _PRICE_CACHE[cache_key][1].copy()
            raise exc


def calculate_holdings_from_transactions(transactions: List[Transaction]) -> Dict[str, Dict[str, float]]:
    """Compute net units and cost basis per ticker from transaction rows."""
    holdings: Dict[str, Dict[str, float]] = {}
    for tx in transactions:
        t = tx.ticker.upper()
        if t not in holdings:
            holdings[t] = {"units": 0.0, "total_cost": 0.0}

        if tx.position:
            holdings[t]["units"] += tx.units
            holdings[t]["total_cost"] += tx.total_price
        else:
            holdings[t]["units"] = max(0.0, holdings[t]["units"] - tx.units)
            holdings[t]["total_cost"] = max(0.0, holdings[t]["total_cost"] - tx.total_price)

    return {t: h for t, h in holdings.items() if h["units"] > 1e-4}


def get_portfolio_summary_service(db: Session) -> Dict[str, Any]:
    """Compute live portfolio valuation, MVO expected return/volatility/Sharpe, and holdings breakdown."""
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

    allocations = {}
    for h in holdings_list:
        alloc = round(h["market_value"] / total_portfolio_value, 4) if total_portfolio_value > 0 else 0.0
        h["allocated"] = alloc
        allocations[h["ticker"]] = alloc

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


def get_portfolio_forecast_service(
    db: Session,
    horizon_days: int = 100,
    sims: int = 300,
    alpha: float = 5.0,
) -> Dict[str, Any]:
    """Run Monte Carlo forecast on the user's current active portfolio holdings."""
    user = get_default_user(db)
    txs = db.query(Transaction).filter(Transaction.user_id == user.id).all()
    holdings_dict = calculate_holdings_from_transactions(txs)

    if not holdings_dict:
        raise ValueError("Portfolio has no active holdings to simulate.")

    tickers = list(holdings_dict.keys())
    prices_df = fetch_cached_prices_func(tickers, start="2024-01-01")
    available_tickers = [t for t in tickers if t in prices_df.columns]
    if not available_tickers:
        raise ValueError("No price observations available for holdings.")

    total_val = sum(holdings_dict[t]["units"] * float(prices_df[t].iloc[-1]) for t in available_tickers)
    weights = {t: (holdings_dict[t]["units"] * float(prices_df[t].iloc[-1])) / total_val for t in available_tickers}

    return run_monte_carlo_from_prices(
        prices_df=prices_df,
        weights=weights,
        initial_value=total_val,
        horizon_days=horizon_days,
        sims=sims,
        alpha=alpha,
    )


def update_views_and_optimize_service(
    db: Session,
    views: Dict[str, float],
    confidence: Dict[str, float],
    min_alloc: Optional[float] = 0.05,
    min_sharpe: Optional[float] = 0.5,
    use_arima: bool = False,
) -> Dict[str, Any]:
    """Persist user views/confidence, run Black-Litterman (with optional ARIMA views), and solve MVO."""
    user = get_default_user(db)
    settings = dict(user.settings or {})
    settings["views"] = views
    settings["confidence"] = confidence
    if min_alloc is not None:
        settings["min_alloc"] = min_alloc
    if min_sharpe is not None:
        settings["min_sharpe"] = min_sharpe

    user.settings = settings
    flag_modified(user, "settings")
    db.commit()

    tickers = list(views.keys())
    if not tickers:
        raise ValueError("Views dictionary cannot be empty.")

    all_tickers = sorted(list(set(tickers + ["SPY"])))
    prices_df = fetch_cached_prices_func(all_tickers, start="2023-01-01")

    sub_prices = prices_df[[t for t in tickers if t in prices_df.columns]]
    market_prices = prices_df["SPY"] if "SPY" in prices_df.columns else sub_prices[sub_prices.columns[0]]

    views_ordered = {t: views[t] for t in sub_prices.columns}
    conf_ordered = [float(confidence.get(t, 0.75)) for t in sub_prices.columns]

    arima_rets_dict = None
    if use_arima:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                arima_rets = forecast_arima_returns(daily_rets, plot=False)
                views_ordered = {t: float(arima_rets.get(t, views_ordered[t])) for t in sub_prices.columns}
                arima_rets_dict = {t: round(float(arima_rets.get(t, 0.0)), 4) for t in sub_prices.columns}
        except Exception as exc:
            logger.warning("ARIMA view forecasting failed: %s", exc)

    post_rets, post_cov, prior_rets = compute_bl(
        prices=sub_prices,
        market_prices=market_prices,
        views=views_ordered,
        views_confidence=conf_ordered,
        risk_free_rate=0.035,
        tau=0.05,
    )

    ef = EfficientFrontier(post_rets, post_cov)
    ef.add_objective(objective_functions.L2_reg)

    n_assets = max(1, len(sub_prices.columns))
    eff_min = float(min_alloc if min_alloc is not None else 0.02)
    effective_min_alloc = min(eff_min, 0.85 / n_assets)
    effective_max_alloc = max(0.45, 1.0 / n_assets + 0.05)
    ef.add_constraint(lambda x: x >= effective_min_alloc)
    ef.add_constraint(lambda x: x <= effective_max_alloc)

    try:
        opt_weights = ef.max_sharpe(risk_free_rate=0.035)
    except Exception:
        opt_weights = ef.min_volatility()

    perf = ef.portfolio_performance(risk_free_rate=0.035)
    clean_weights = {t: round(float(opt_weights.get(t, 0.0)), 4) for t in sub_prices.columns}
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


def recommend_tickers_service(
    db: Session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    lookback_days: int = 7,
    top_n: int = 7,
    limit: int = 5,
    min_sentiment: float = 0.2,
    min_articles: int = 3,
    categories: Optional[List[str]] = None,
    apply_to_user_views: bool = False,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Discover bullish tickers via server/sentiment.py, enrich with latest prices, and optionally persist views."""
    res = select_tickers_via_sentiment(
        start_date=start_date,
        end_date=end_date,
        lookback_days=lookback_days,
        top_n=top_n,
        limit=limit,
        min_sentiment=min_sentiment,
        min_articles=min_articles,
        categories=categories,
        force_refresh=force_refresh,
    )

    latest_prices: Dict[str, Optional[float]] = {}
    rec_tickers = res.get("selected_tickers", [])
    if rec_tickers:
        try:
            lookback_price_start = (datetime.now(timezone.utc).date() - timedelta(days=30)).isoformat()
            price_df, _ = fetch_prices_resilient(rec_tickers, start=lookback_price_start, min_rows=2)
            for t in rec_tickers:
                if t in price_df.columns and len(price_df[t]) > 0:
                    latest_prices[t] = round(float(price_df[t].iloc[-1]), 2)
                else:
                    latest_prices[t] = None
        except Exception as exc:
            logger.info("Could not enrich recommended tickers with live prices: %s", exc)

    for asset in res.get("selected_assets", []):
        asset["current_price"] = latest_prices.get(asset["ticker"])

    user = get_default_user(db)
    if apply_to_user_views and res.get("suggested_views"):
        settings = dict(user.settings or {})
        views = dict(settings.get("views") or {})
        confidence = dict(settings.get("confidence") or {})
        for t, v in res["suggested_views"].items():
            views[t] = v
        for t, c in res["suggested_confidence"].items():
            confidence[t] = c
        settings["views"] = views
        settings["confidence"] = confidence
        user.settings = settings
        flag_modified(user, "settings")
        db.commit()

    return {
        **res,
        "applied_to_user_views": apply_to_user_views,
    }


def prepare_and_optimize_allocation(
    user: User,
    use_garch: bool = False,
    use_arima: bool = False,
    use_sentiment: bool = False,
    min_alloc_override: Optional[float] = None,
    custom_tickers: Optional[List[str]] = None,
    sentiment_lookback_days: int = 7,
    sentiment_top_n: int = 7,
    sentiment_min_score: float = 0.2,
    sentiment_min_articles: int = 3,
    sentiment_categories: Optional[List[str]] = None,
    sentiment_mode: str = "merge",
) -> Dict[str, Any]:
    """Shared quantitative optimization pipeline for investment calculation and daily execution."""
    settings = user.settings or {}
    user_views = dict(settings.get("views", {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10}))
    user_confidence = dict(settings.get("confidence", {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80}))
    min_alloc = float(min_alloc_override if min_alloc_override is not None else settings.get("min_alloc", 0.05))

    tickers = list(custom_tickers) if (custom_tickers and len(custom_tickers) >= 2) else list(user_views.keys())
    if not tickers or len(tickers) < 2:
        tickers = ["SPY", "QQQ", "TLT", "GLD"]

    sentiment_report = None
    if use_sentiment:
        sentiment_res = select_tickers_via_sentiment(
            lookback_days=sentiment_lookback_days,
            top_n=sentiment_top_n,
            limit=5,
            min_sentiment=sentiment_min_score,
            min_articles=sentiment_min_articles,
            categories=sentiment_categories,
        )

        ai_tickers = sentiment_res.get("selected_tickers", [])
        if sentiment_mode == "replace" and len(ai_tickers) >= 2:
            tickers = ai_tickers
        else:
            tickers = list(dict.fromkeys(tickers + ai_tickers))

        for t, v in sentiment_res.get("suggested_views", {}).items():
            user_views.setdefault(t, v) if sentiment_mode == "merge" else user_views.__setitem__(t, v)
        for t, c in sentiment_res.get("suggested_confidence", {}).items():
            user_confidence.setdefault(t, c) if sentiment_mode == "merge" else user_confidence.__setitem__(t, c)

        sentiment_report = {
            "start_date": sentiment_res["start_date"],
            "end_date": sentiment_res["end_date"],
            "headlines_processed": sentiment_res["headlines_processed"],
            "tickers_discovered": sentiment_res["tickers_discovered"],
            "selected_tickers": ai_tickers,
            "selected_assets": sentiment_res["selected_assets"],
            "suggested_views": sentiment_res["suggested_views"],
            "suggested_confidence": sentiment_res["suggested_confidence"],
            "mode": sentiment_mode,
        }

    all_tickers = sorted(list(set(tickers + ["SPY"])))
    prices_df = fetch_cached_prices_func(all_tickers, start="2023-01-01")
    available_tickers = [t for t in tickers if t in prices_df.columns]

    if len(available_tickers) < 2:
        raise ValueError("Insufficient price observations for investment allocation.")

    sub_prices = prices_df[available_tickers]
    market_prices = prices_df["SPY"] if "SPY" in prices_df.columns else sub_prices[sub_prices.columns[0]]

    views_ordered = {t: float(user_views.get(t, 0.10)) for t in available_tickers}
    conf_ordered = [float(user_confidence.get(t, 0.75)) for t in available_tickers]

    projected_returns = None
    if use_arima:
        try:
            daily_rets = sub_prices.pct_change(fill_method=None).dropna()
            if len(daily_rets) >= 20:
                projected_returns = forecast_arima_returns(daily_rets, plot=False)
                views_ordered = {t: float(projected_returns.get(t, views_ordered.get(t, 0.10))) for t in available_tickers}
        except Exception as exc:
            logger.warning("ARIMA return forecasting failed, falling back: %s", exc)

    post_rets, post_cov, _ = compute_bl(
        prices=sub_prices,
        market_prices=market_prices,
        views=views_ordered,
        views_confidence=conf_ordered,
        risk_free_rate=0.035,
        tau=0.05,
    )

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
            logger.warning("GARCH covariance computation failed, falling back: %s", exc)

    n_assets = len(available_tickers)
    effective_min_alloc = min(min_alloc, 0.85 / n_assets)
    effective_max_alloc = max(0.45, 1.0 / n_assets + 0.05)

    ef = EfficientFrontier(post_rets, cov_to_use)
    ef.add_objective(objective_functions.L2_reg)
    ef.add_constraint(lambda x: x >= effective_min_alloc)
    ef.add_constraint(lambda x: x <= effective_max_alloc)

    try:
        opt_weights = ef.max_sharpe(risk_free_rate=0.035)
    except Exception:
        opt_weights = ef.min_volatility()

    perf = ef.portfolio_performance(risk_free_rate=0.035)
    clean_weights = {t: float(opt_weights.get(t, 0.0)) for t in available_tickers}
    tot_w = sum(clean_weights.values())
    norm_weights = {
        t: (clean_weights[t] / tot_w) if tot_w > 0 else (1.0 / n_assets)
        for t in available_tickers
    }

    return {
        "prices_df": prices_df,
        "available_tickers": available_tickers,
        "norm_weights": norm_weights,
        "post_rets": post_rets,
        "projected_returns": projected_returns,
        "conditional_vols": conditional_vols,
        "perf": perf,
        "sentiment_report": sentiment_report,
    }


def execute_daily_investment_service(
    db: Session,
    daily_budget: Optional[float] = None,
    use_garch: Optional[bool] = None,
    use_arima: Optional[bool] = None,
    use_sentiment: bool = False,
    sentiment_lookback_days: int = 7,
    sentiment_top_n: int = 7,
    sentiment_min_score: float = 0.2,
    sentiment_min_articles: int = 3,
    sentiment_categories: Optional[List[str]] = None,
    sentiment_mode: str = "merge",
) -> Dict[str, Any]:
    """Compute optimal allocations and persist executed Transaction rows to the database."""
    user = get_default_user(db)
    settings = user.settings or {}
    monthly_budget = float(settings.get("monthly_budget", 5000.0))
    eff_budget = daily_budget if daily_budget is not None else (monthly_budget / 21.0)
    eff_garch = use_garch if use_garch is not None else bool(settings.get("use_garch", False))
    eff_arima = use_arima if use_arima is not None else bool(settings.get("use_arima", False))

    opt = prepare_and_optimize_allocation(
        user=user,
        use_garch=eff_garch,
        use_arima=eff_arima,
        use_sentiment=use_sentiment,
        sentiment_lookback_days=sentiment_lookback_days,
        sentiment_top_n=sentiment_top_n,
        sentiment_min_score=sentiment_min_score,
        sentiment_min_articles=sentiment_min_articles,
        sentiment_categories=sentiment_categories,
        sentiment_mode=sentiment_mode,
    )

    prices_df = opt["prices_df"]
    available_tickers = opt["available_tickers"]
    norm_weights = opt["norm_weights"]
    projected_returns = opt["projected_returns"]
    conditional_vols = opt["conditional_vols"]

    executed = []
    now = datetime.utcnow()

    for ticker, alloc in norm_weights.items():
        if alloc <= 0.001:
            continue
        stock_price = float(prices_df[ticker].iloc[-1])
        allocated_dollar = eff_budget * alloc
        units = allocated_dollar / stock_price if stock_price > 0 else 0.0

        tx = Transaction(
            user_id=user.id,
            ticker=ticker,
            total_price=allocated_dollar,
            units=units,
            created=now,
            price=stock_price,
            allocated=alloc,
            position=True,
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
        "invested_today": round(eff_budget, 2),
        "use_garch": eff_garch,
        "use_arima": eff_arima,
        "use_sentiment": use_sentiment,
        "conditional_volatilities": conditional_vols,
        "arima_projected_returns": {t: round(float(projected_returns[t]), 4) for t in available_tickers} if projected_returns is not None else None,
        "sentiment_report": opt["sentiment_report"],
        "bl_weights_applied": {t: round(w, 4) for t, w in norm_weights.items()},
        "executed_transactions": executed,
    }


def calculate_investment_allocation_service(
    db: Session,
    budget: Optional[float] = None,
    use_garch: bool = False,
    use_arima: bool = False,
    use_sentiment: bool = False,
    min_alloc: Optional[float] = 0.05,
    custom_tickers: Optional[List[str]] = None,
    sentiment_lookback_days: int = 7,
    sentiment_top_n: int = 7,
    sentiment_min_score: float = 0.2,
    sentiment_min_articles: int = 3,
    sentiment_categories: Optional[List[str]] = None,
    sentiment_mode: str = "merge",
) -> Dict[str, Any]:
    """Dry-run optimal allocation calculation without persisting DB transactions."""
    user = get_default_user(db)
    settings = user.settings or {}
    monthly_budget = float(settings.get("monthly_budget", 5000.0))
    eff_budget = budget if budget is not None and budget > 0 else (monthly_budget / 21.0)

    opt = prepare_and_optimize_allocation(
        user=user,
        use_garch=use_garch,
        use_arima=use_arima,
        use_sentiment=use_sentiment,
        min_alloc_override=min_alloc,
        custom_tickers=custom_tickers,
        sentiment_lookback_days=sentiment_lookback_days,
        sentiment_top_n=sentiment_top_n,
        sentiment_min_score=sentiment_min_score,
        sentiment_min_articles=sentiment_min_articles,
        sentiment_categories=sentiment_categories,
        sentiment_mode=sentiment_mode,
    )

    prices_df = opt["prices_df"]
    norm_weights = opt["norm_weights"]
    post_rets = opt["post_rets"]
    projected_returns = opt["projected_returns"]
    conditional_vols = opt["conditional_vols"]
    perf = opt["perf"]
    ai_tickers_set = set((opt["sentiment_report"] or {}).get("selected_tickers", []))

    allocation_breakdown = []
    for ticker, alloc in norm_weights.items():
        stock_price = float(prices_df[ticker].iloc[-1]) if len(prices_df[ticker]) > 0 else 0.0
        dollar_amt = eff_budget * alloc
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
            "ai_recommended": ticker in ai_tickers_set,
        })

    return {
        "budget": round(eff_budget, 2),
        "use_garch": use_garch,
        "use_arima": use_arima,
        "use_sentiment": use_sentiment,
        "sentiment_report": opt["sentiment_report"],
        "expected_annual_return": round(float(perf[0]), 4),
        "annual_volatility": round(float(perf[1]), 4),
        "sharpe_ratio": round(float(perf[2]), 4),
        "allocations": allocation_breakdown,
    }


def get_transactions_service(db: Session, limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch recent Transaction records for the default user."""
    user = get_default_user(db)
    txs = (
        db.query(Transaction)
        .filter(Transaction.user_id == user.id)
        .order_by(Transaction.created.desc())
        .limit(limit)
        .all()
    )
    return [tx.to_dict() for tx in txs]
