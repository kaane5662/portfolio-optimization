"""Database connection boilerplate, session management, and initialization.

Pure functional design supporting PostgreSQL with seamless SQLite fallback.
"""

from __future__ import annotations

import os
import logging
from typing import Generator
from datetime import datetime, timedelta
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from server.db.models import Base, User, Transaction

logger = logging.getLogger(__name__)

# Configurable PostgreSQL database URL
# e.g.: postgresql+psycopg2://postgres:postgres@localhost:5432/portfolio_db
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/portfolio_db")
SQLITE_FALLBACK_URL = "sqlite:///./portfolio.db"

_engine = None
_SessionLocal = None


def create_db_engine():
    """Pure functional helper to create database engine with postgres/fallback handling."""
    global _engine, _SessionLocal
    if _engine is not None:
        return _engine

    try:
        # Attempt PostgreSQL connection
        engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
        # Test connection
        with engine.connect():
            logger.info("Successfully connected to PostgreSQL database at %s", DATABASE_URL.split("@")[-1])
        _engine = engine
    except Exception as exc:
        logger.warning(
            "Could not connect to PostgreSQL (%s). Falling back to local SQLite engine (%s) for local execution.",
            exc,
            SQLITE_FALLBACK_URL,
        )
        _engine = create_engine(
            SQLITE_FALLBACK_URL,
            connect_args={"check_same_thread": False},
        )

    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    return _engine


def get_db() -> Generator[Session, None, None]:
    """Pure functional dependency for FastAPI routes yielding database session."""
    if _SessionLocal is None:
        create_db_engine()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_default_user(db: Session) -> User:
    """Pure functional getter for the single reference user (unauthenticated default)."""
    user = db.query(User).first()
    if not user:
        user = seed_default_user(db)
    return user


def seed_default_user(db: Session) -> User:
    """Pure functional seeder for base user account and initial transactions."""
    default_settings = {
        "min_sharpe": 0.5,
        "min_alloc": 0.05,
        "monthly_budget": 5000.0,
        "views": {
            "SPY": 0.12,
            "QQQ": 0.16,
            "TLT": 0.04,
            "GLD": 0.10,
            "AAPL": 0.15,
            "NVDA": 0.25,
        },
        "confidence": {
            "SPY": 0.90,
            "QQQ": 0.85,
            "TLT": 0.70,
            "GLD": 0.80,
            "AAPL": 0.75,
            "NVDA": 0.70,
        },
    }

    user = User(
        email="fund_manager@quantport.io",
        name="Quantitative Portfolio Manager",
        password="pbkdf2:sha256:default_hash_key",
        settings=default_settings,
        created_at=datetime.utcnow() - timedelta(days=60),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    # Seed initial portfolio transactions (simulated daily investments)
    allocations = [
        {"ticker": "SPY", "allocated": 0.30, "price": 540.0, "total_price": 30000.0},
        {"ticker": "QQQ", "allocated": 0.25, "price": 460.0, "total_price": 25000.0},
        {"ticker": "TLT", "allocated": 0.15, "price": 92.0, "total_price": 15000.0},
        {"ticker": "GLD", "allocated": 0.15, "price": 240.0, "total_price": 15000.0},
        {"ticker": "AAPL", "allocated": 0.15, "price": 225.0, "total_price": 15000.0},
    ]

    base_date = datetime.utcnow() - timedelta(days=45)
    for i, alloc in enumerate(allocations):
        units = alloc["total_price"] / alloc["price"]
        tx = Transaction(
            user_id=user.id,
            ticker=alloc["ticker"],
            total_price=alloc["total_price"],
            units=units,
            created=base_date + timedelta(days=i * 3),
            price=alloc["price"],
            allocated=alloc["allocated"],
            position=True,  # bought
        )
        db.add(tx)

    db.commit()
    logger.info("Seeded default user and %d initial transactions.", len(allocations))
    return user


def init_db():
    """Pure functional schema creator and database initializer."""
    engine = create_db_engine()
    Base.metadata.create_all(bind=engine)
    with _SessionLocal() as db:
        if not db.query(User).first():
            seed_default_user(db)
