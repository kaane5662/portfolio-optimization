"""ETFs and Stock Ticker Router (FastAPI Blueprint).

Thin route handlers delegating business logic to server.services.etfs.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from server.services.etfs import get_etf_details_service, search_etfs_service

router = APIRouter(prefix="/api/etfs", tags=["etfs"])


@router.get("/search")
def search_etfs(q: str = Query("", min_length=0)):
    """Search for ETFs and stocks matching query."""
    return search_etfs_service(q=q)


@router.get("/{ticker}")
def get_etf_details(
    ticker: str,
    time_range: str = Query("1y", alias="range", pattern="^(1m|3m|6m|1y|5y)$"),
):
    """Returns current price, historical price graph, quantitative factors, and Monte Carlo prediction."""
    try:
        return get_etf_details_service(ticker=ticker, time_range=time_range)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Price data not found for ticker '{ticker.upper()}': {exc}")
