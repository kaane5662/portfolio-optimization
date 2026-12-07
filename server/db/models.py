"""SQLAlchemy database models for User and Transaction."""

from __future__ import annotations

import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import JSON
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password = Column(String(255), nullable=False)
    name = Column(String(255), nullable=False)
    # Use JSONB for PostgreSQL; JSON fallback for generic compatibility
    settings = Column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
        default=lambda: {
            "min_sharpe": 0.5,
            "min_alloc": 0.05,
            "monthly_budget": 5000.0,
            "views": {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10},
            "confidence": {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80},
        },
    )
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    transactions = relationship("Transaction", back_populates="user", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "settings": self.settings,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    ticker = Column(String(20), nullable=False, index=True)
    total_price = Column(Float, nullable=False)
    units = Column(Float, nullable=False)
    created = Column(DateTime, default=datetime.datetime.utcnow, nullable=False, index=True)
    price = Column(Float, nullable=False)  # per stock price
    allocated = Column(Float, nullable=False)  # percentage float, e.g. 0.40
    position = Column(Boolean, nullable=False, default=True)  # True = bought, False = sold

    user = relationship("User", back_populates="transactions")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "ticker": self.ticker,
            "total_price": round(float(self.total_price), 2),
            "units": round(float(self.units), 4),
            "created": self.created.isoformat() if self.created else None,
            "price": round(float(self.price), 2),
            "allocated": round(float(self.allocated), 4),
            "position": bool(self.position),
        }
