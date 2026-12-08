"""Portfolio Router (FastAPI Blueprint).

Thin route handlers delegating portfolio tracking, Monte Carlo forecasting,
Black-Litterman optimization, sentiment recommendations, and daily trading to server.services.portfolio.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from server.db.database import get_db
from server.services.portfolio import (
    calculate_investment_allocation_service,
    execute_daily_investment_service,
    get_portfolio_forecast_service,
    get_portfolio_summary_service,
    get_transactions_service,
    recommend_tickers_service,
    update_views_and_optimize_service,
)

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


@router.get("")
def get_portfolio(db: Session = Depends(get_db)):
    """Returns current portfolio value, volatility, expected returns, holdings, and allocations."""
    return get_portfolio_summary_service(db)


@router.get("/forecast")
def get_portfolio_forecast(
    horizon_days: int = Query(default=100, ge=10, le=504),
    sims: int = Query(default=300, ge=50, le=1000),
    alpha: float = Query(default=5.0, ge=1.0, le=20.0),
    db: Session = Depends(get_db),
):
    """Computes expected drift and runs Monte Carlo simulation on active portfolio holdings."""
    try:
        return get_portfolio_forecast_service(db=db, horizon_days=horizon_days, sims=sims, alpha=alpha)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class ViewsRequest(BaseModel):
    views: Dict[str, float] = Field(..., description="Subjective return views, e.g. {'AAPL': 0.15}")
    confidence: Dict[str, float] = Field(..., description="Confidence levels, e.g. {'AAPL': 0.95}")
    min_alloc: Optional[float] = Field(0.05, description="Minimum allocation per stock/ETF for MVO")
    min_sharpe: Optional[float] = Field(0.5, description="Minimum Sharpe ratio target")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) model to project returns for views")


@router.post("/views")
def update_views_and_optimize(req: ViewsRequest, db: Session = Depends(get_db)):
    """Integrates user views and confidence into the Black-Litterman model and MVO."""
    try:
        return update_views_and_optimize_service(
            db=db,
            views=req.views,
            confidence=req.confidence,
            min_alloc=req.min_alloc,
            min_sharpe=req.min_sharpe,
            use_arima=bool(req.use_arima),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class SentimentRecommendationRequest(BaseModel):
    start_date: Optional[str] = Field(None, description="Optional ISO start date YYYY-MM-DD")
    end_date: Optional[str] = Field(None, description="Optional ISO end date YYYY-MM-DD (defaults to today UTC)")
    lookback_days: int = Field(7, ge=1, le=30, description="News lookback window in days")
    top_n: int = Field(7, ge=1, le=20, description="Number of bullish tickers to return")
    limit: int = Field(5, ge=1, le=20, description="Headlines per RSS search query")
    min_sentiment: float = Field(0.2, ge=-1.0, le=1.0, description="Minimum aggregated sentiment score")
    min_articles: int = Field(3, ge=1, le=20, description="Minimum article mentions required")
    categories: Optional[List[str]] = Field(None, description="Optional list of news categories")
    apply_to_user_views: bool = Field(False, description="Merge AI views & confidence into user.settings")
    force_refresh: bool = Field(False, description="Bypass sentiment cache")


@router.post("/recommendations")
def recommend_tickers(req: SentimentRecommendationRequest, db: Session = Depends(get_db)):
    """Discovers bullish stock opportunities via server/sentiment.py and suggests Black-Litterman views."""
    try:
        return recommend_tickers_service(
            db=db,
            start_date=req.start_date,
            end_date=req.end_date,
            lookback_days=req.lookback_days,
            top_n=req.top_n,
            limit=req.limit,
            min_sentiment=req.min_sentiment,
            min_articles=req.min_articles,
            categories=req.categories,
            apply_to_user_views=req.apply_to_user_views,
            force_refresh=req.force_refresh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"AI sentiment ticker recommendation failed: {exc}")


class InvestRequest(BaseModel):
    daily_budget: Optional[float] = Field(None, description="Daily investment budget (defaults to monthly_budget / 21)")
    use_garch: Optional[bool] = Field(False, description="Use GARCH(1,1) conditional covariance for portfolio optimization")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) model to project expected returns")
    use_sentiment: Optional[bool] = Field(False, description="Use AI sentiment analysis (sentiment.py) for bullish picks")
    sentiment_lookback_days: int = Field(7, ge=1, le=30)
    sentiment_top_n: int = Field(7, ge=2, le=15)
    sentiment_min_score: float = Field(0.2, ge=-1.0, le=1.0)
    sentiment_min_articles: int = Field(3, ge=1, le=20)
    sentiment_categories: Optional[List[str]] = Field(None)
    sentiment_mode: str = Field("merge", description="'merge' AI tickers with user portfolio or 'replace'")


@router.post("/invest")
def execute_daily_investment(req: InvestRequest, db: Session = Depends(get_db)):
    """Optimizes daily budget allocation and persists Transaction rows."""
    try:
        return execute_daily_investment_service(
            db=db,
            daily_budget=req.daily_budget,
            use_garch=req.use_garch,
            use_arima=req.use_arima,
            use_sentiment=bool(req.use_sentiment),
            sentiment_lookback_days=req.sentiment_lookback_days,
            sentiment_top_n=req.sentiment_top_n,
            sentiment_min_score=req.sentiment_min_score,
            sentiment_min_articles=req.sentiment_min_articles,
            sentiment_categories=req.sentiment_categories,
            sentiment_mode=req.sentiment_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Investment execution failed: {exc}")


class InvestmentCalculationRequest(BaseModel):
    budget: Optional[float] = Field(None, description="Investment budget dollar amount (defaults to daily budget)")
    use_garch: Optional[bool] = Field(False, description="Use GARCH(1,1) conditional covariance")
    use_arima: Optional[bool] = Field(False, description="Use ARIMA(1,0,1) return projections")
    use_sentiment: Optional[bool] = Field(False, description="Use AI sentiment analysis (sentiment.py) for bullish picks")
    min_alloc: Optional[float] = Field(0.05, description="Minimum allocation per stock/ETF")
    tickers: Optional[List[str]] = Field(None, description="Optional custom tickers")
    sentiment_lookback_days: int = Field(7, ge=1, le=30)
    sentiment_top_n: int = Field(7, ge=2, le=15)
    sentiment_min_score: float = Field(0.2, ge=-1.0, le=1.0)
    sentiment_min_articles: int = Field(3, ge=1, le=20)
    sentiment_categories: Optional[List[str]] = Field(None)
    sentiment_mode: str = Field("merge", description="'merge' AI tickers with user portfolio or 'replace'")


@router.post("/calculate")
def calculate_investment_allocation(req: InvestmentCalculationRequest, db: Session = Depends(get_db)):
    """Dry-run optimal allocation calculation without writing transactions to the database."""
    try:
        return calculate_investment_allocation_service(
            db=db,
            budget=req.budget,
            use_garch=bool(req.use_garch),
            use_arima=bool(req.use_arima),
            use_sentiment=bool(req.use_sentiment),
            min_alloc=req.min_alloc,
            custom_tickers=req.tickers,
            sentiment_lookback_days=req.sentiment_lookback_days,
            sentiment_top_n=req.sentiment_top_n,
            sentiment_min_score=req.sentiment_min_score,
            sentiment_min_articles=req.sentiment_min_articles,
            sentiment_categories=req.sentiment_categories,
            sentiment_mode=req.sentiment_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Investment calculation failed: {exc}")


@router.get("/transactions")
def get_transactions(limit: int = 50, db: Session = Depends(get_db)):
    """Returns transaction history for the user."""
    return get_transactions_service(db=db, limit=limit)
