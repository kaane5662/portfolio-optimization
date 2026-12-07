-- Migration 001: Initial Schema for PostgreSQL
-- Creates users and transactions tables with JSONB settings and indexes

BEGIN;

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    name VARCHAR(255) NOT NULL,
    settings JSONB NOT NULL DEFAULT '{
        "min_sharpe": 0.5,
        "min_alloc": 0.05,
        "monthly_budget": 5000.0,
        "views": {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10},
        "confidence": {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80}
    }'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS transactions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    ticker VARCHAR(20) NOT NULL,
    total_price DOUBLE PRECISION NOT NULL,
    units DOUBLE PRECISION NOT NULL,
    created TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    allocated DOUBLE PRECISION NOT NULL,
    position BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS idx_transactions_user_id ON transactions(user_id);
CREATE INDEX IF NOT EXISTS idx_transactions_ticker ON transactions(ticker);
CREATE INDEX IF NOT EXISTS idx_transactions_created ON transactions(created);

-- Seed initial reference user if none exists
INSERT INTO users (email, password, name, settings)
VALUES (
    'fund_manager@quantport.io',
    'pbkdf2:sha256:default_hash_key',
    'Quantitative Portfolio Manager',
    '{
        "min_sharpe": 0.5,
        "min_alloc": 0.05,
        "monthly_budget": 5000.0,
        "views": {"SPY": 0.12, "QQQ": 0.16, "TLT": 0.04, "GLD": 0.10, "AAPL": 0.15, "NVDA": 0.25},
        "confidence": {"SPY": 0.90, "QQQ": 0.85, "TLT": 0.70, "GLD": 0.80, "AAPL": 0.75, "NVDA": 0.70}
    }'::jsonb
)
ON CONFLICT (email) DO NOTHING;

COMMIT;
