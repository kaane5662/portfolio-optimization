"""Backtest Router (FastAPI Blueprint).

Thin route handler delegating walk-forward backtest simulation to server.services.backtest.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from server.services.backtest import (
    BacktestSettings,
    calculate_rebalance_weights,
    run_backtest_service,
)

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


@router.post("")
def run_backtest(settings: BacktestSettings):
    """Execute a walk-forward backtest using configured strategy, quantitative toggles, and AI sentiment picks."""
    try:
        return run_backtest_service(settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
