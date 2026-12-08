"""Main FastAPI Application Entrypoint.

Organized into modular sections using the FastAPI blueprint module (APIRouter).
Purely functional architecture avoiding class-based inheritance or services.
"""

from __future__ import annotations

import os
import sys

# Ensure server directory is on sys.path so modules like mc.py can import get_prices directly
_server_dir = os.path.dirname(os.path.abspath(__file__))
if _server_dir not in sys.path:
    sys.path.insert(0, _server_dir)
_root_dir = os.path.dirname(_server_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv(os.path.join(_server_dir, ".env"))

from server.db.database import init_db
from server.routers.portfolio import router as portfolio_router
from server.routers.etfs import router as etfs_router
from server.routers.backtest import router as backtest_router
from server.routers.agent import router as agent_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("quant_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pure functional startup and shutdown lifespan."""
    logger.info("Initializing database schema and seed user...")
    init_db()
    logger.info("Database initialized successfully.")
    yield
    logger.info("Application shutting down.")


app = FastAPI(
    title="Portfolio Tracking & Backtesting API",
    description="Modern Portfolio Theory, Monte Carlo Drift Forecasting, and Black-Litterman Reallocation.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular blueprints (APIRouter)
app.include_router(portfolio_router)
app.include_router(etfs_router)
app.include_router(backtest_router)
app.include_router(agent_router)


@app.get("/api/health")
def health_check():
    """Service health check endpoint."""
    return {"status": "healthy", "service": "portfolio-tracking-engine"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.main:app", host="127.0.0.1", port=8000, reload=True)
