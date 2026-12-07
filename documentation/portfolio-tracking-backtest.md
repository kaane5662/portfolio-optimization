# Quantitative Portfolio Tracking & Backtesting Platform Documentation

Comprehensive architecture, API specifications, database schemas, financial instruments, and frontend routing for the institutional portfolio management platform.

---

## 1. System Overview

The platform is designed for quantitative strategy backtesting and portfolio tracking. It operates on Modern Portfolio Theory (MPT), Monte Carlo simulations, and the Black-Litterman model, leveraging existing financial modeling code in `server/`.

### Core Capabilities
1. **Live Portfolio Tracking**:
   - Real-time portfolio valuation calculated using active unit holdings and final closing prices fetched via Yahoo Finance (`get_prices.py`).
   - Dynamic asset percentage allocations ($w_i = \text{Market Value}_i / \text{Total Portfolio Value}$).
   - Annualized expected return, total portfolio volatility, and Sharpe ratio derived via Mean-Variance Optimization (`m_V_o.py`).

2. **Expected Drift & Monte Carlo Simulation**:
   - Projects future portfolio trajectory using correlated Geometric Brownian Motion with Cholesky decomposition (`mc.py`).
   - Generates confidence cone uncertainty percentiles (5th, 25th, Median 50th, 75th, and 95th percentiles).
   - Computes Value-at-Risk (`VaR 95%`) and Conditional Value-at-Risk (`CVaR 95%` Expected Shortfall).

3. **Black-Litterman Integration into MVO**:
   - Allows users to insert subjective expected return views and custom confidence levels per stock/ETF.
   - Blends market equilibrium priors ($\Pi = \delta \Sigma w_{mkt}$) with subjective views via Idzorek's method (`bl.py`).
   - Directly feeds the posterior returns and covariance matrix into Mean-Variance Optimization to maximize the Sharpe ratio subject to minimum and maximum allocation constraints.

4. **Simulated Daily Investments**:
   - Automatically distributes the user's monthly budget on a daily basis (e.g. $\text{Monthly Budget} / 21$ trading days).
   - **Integrates user config views and confidences into the Black-Litterman equation before passing on to the MVO model** to calculate optimal daily allocation weights.
   - Supports optional **GARCH(1,1) dynamic conditional covariance forecasting** (`use_garch: bool = False`) for next-day volatility responsiveness.
   - Records discrete `Transaction` records with executed units, price, allocated percentage, and position flags.

5. **ETF Search & Drilldown (`/etfs/:ticker`)**:
   - Typeahead search for liquid ETFs and equities (e.g., SPY, QQQ, VTI, TLT, GLD).
   - Historical closing price area charts across selectable horizons: `1M`, `3M`, `6M`, `1Y`, and `5Y`.
   - Forward Monte Carlo prediction cone on where the ETF is heading (60 trading days forecast, expected future price, VaR, CVaR).
   - Quantitative factor cards: Annualized Volatility, Sharpe Ratio, CAGR, Max Drawdown, 50-day SMA, and 200-day SMA.

6. **Strategy Backtesting Studio (`/backtest`)**:
   - Driven by **settings on the page** (independent of user profile config):
     - Start Date and End Date.
     - Trading Period (`daily` or `monthly`).
     - `initial_value`: starting capital at inception.
     - `budget`: investment contributed per trading period.
     - Optimization Strategy: Black-Litterman MVO, MVO Max Sharpe, or Equal Weight.
     - Multi-asset universe selector chips.
     - Page-specific subjective return views and confidence sliders.
     - **GARCH(1,1) Dynamic Conditional Covariance Toggle** (`use_garch: bool = False`).
   - Simulates walk-forward rolling rebalancing over historical price feeds.
   - Visualizes Active Strategy Equity Growth vs SPY Benchmark (with identical periodic dollar contributions) and underwater drawdown curve.
   - Displays summary performance metrics (CAGR, Sharpe ratio, Volatility, Max Drawdown, Win Rate, Benchmark Return).

7. **GARCH(1,1) Conditional Covariance Engine (`garch_model.py`)**:
   - Replaces static historical sample/shrinkage covariance with dynamic conditional covariance matrix forecasts $\Sigma_{t+1} = D_t R D_t$.
   - Fits univariate GARCH(1,1) models per asset: $\sigma_{i, t+1}^2 = \omega_i + \alpha_i \epsilon_{i, t}^2 + \beta_i \sigma_{i, t}^2$.
   - Combines dynamic conditional volatility diagonals $D_t$ with Ledoit-Wolf correlation shrinkage matrix $R$.
   - Directly feeds the resulting annualized conditional covariance matrix into `calculate_mvo(prices, conditional_volatilty=...)` and Black-Litterman `EfficientFrontier(post_rets, conditional_cov)`.

8. **ARIMA(1,0,1) Time-Series Return Projection Engine (`arima_model.py`)**:
   - Replaces historical EMA or mean returns with dynamic forward return forecasts $\hat{\mu}_i$.
   - Fits ARIMA(1,0,1) models to daily returns: $r_{i,t} = c_i + \phi_1 r_{i,t-1} + \theta_1 \epsilon_{i,t-1} + \epsilon_{i,t}$.
   - Forecasts the next 21 trading days (1 trading month) and computes annualized arithmetic expected returns: $\mu_i = \bar{r}_{forecast} \times 252$.
   - Directly feeds the projected returns into `calculate_mvo(prices, projected_returns=...)` and Black-Litterman quantitative views.
   - Integrated into walk-forward backtesting (`use_arima: bool = False`) and daily investment calculations on the home page.

---

## 2. Database Models & Schema (PostgreSQL)

Located in `server/db/models.py`, `server/db/database.py`, and `server/db/migrations/001_initial_schema.sql`.

### Table: `users`
Represents user accounts and strategy configuration.

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `SERIAL PRIMARY KEY` | Unique user identifier |
| `email` | `VARCHAR(255) UNIQUE NOT NULL` | User email address |
| `password` | `VARCHAR(255) NOT NULL` | Hashed password credential |
| `name` | `VARCHAR(255) NOT NULL` | User full name |
| `settings` | `JSONB NOT NULL` | Strategy config: `{ min_sharpe, min_alloc, monthly_budget, views, confidence }` |
| `created_at` | `TIMESTAMP WITH TIME ZONE` | Account creation timestamp |

#### `settings` JSONB Schema Example:
```json
{
  "min_sharpe": 0.5,
  "min_alloc": 0.05,
  "monthly_budget": 5000.0,
  "views": {
    "SPY": 0.12,
    "QQQ": 0.16,
    "TLT": 0.04,
    "GLD": 0.10,
    "AAPL": 0.15,
    "NVDA": 0.25
  },
  "confidence": {
    "SPY": 0.90,
    "QQQ": 0.85,
    "TLT": 0.70,
    "GLD": 0.80,
    "AAPL": 0.75,
    "NVDA": 0.70
  }
}
```

### Table: `transactions`
Represents individual asset purchases and sales.

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `SERIAL PRIMARY KEY` | Transaction identifier |
| `user_id` | `INTEGER REFERENCES users(id)` | Foreign key to user account (on delete cascade) |
| `ticker` | `VARCHAR(20) NOT NULL` | Stock or ETF ticker symbol |
| `total_price` | `DOUBLE PRECISION NOT NULL` | Total dollar consideration of the trade |
| `units` | `DOUBLE PRECISION NOT NULL` | Quantity of shares / units executed |
| `created` | `TIMESTAMP WITH TIME ZONE` | Timestamp of execution |
| `price` | `DOUBLE PRECISION NOT NULL` | Execution price per share |
| `allocated` | `DOUBLE PRECISION NOT NULL` | Percentage weight allocation (e.g. `0.40`) |
| `position` | `BOOLEAN NOT NULL` | Position direction: `TRUE` = Bought, `FALSE` = Sold |

### Database Connection Boilerplate
- Pure functional connection manager in `server/db/database.py`.
- Configured via `DATABASE_URL` environment variable (defaults to `postgresql+psycopg2://postgres:postgres@localhost:5432/portfolio_db`).
- Features automated SQLite engine fallback (`sqlite:///./portfolio.db`) if PostgreSQL is unreachable during offline development.
- Provides pure functional `get_db()` dependency generator for FastAPI routes.
- Seed function `seed_default_user()` creates an unauthenticated default reference user with initial portfolio transactions across SPY, QQQ, TLT, GLD, and AAPL.

---

## 3. Purely Functional FastAPI Blueprint Architecture

Organized into modular routers (`APIRouter`) in `server/routers/` without class-based inheritance:

```text
server/
├── db/
│   ├── models.py                # SQLAlchemy User and Transaction models
│   ├── database.py              # Pure functional connection & session boilerplate
│   └── migrations/
│       └── 001_initial_schema.sql # PostgreSQL DDL with JSONB and indexes
├── routers/
│   ├── portfolio.py             # Portfolio valuation, drift forecast, views, daily investment
│   ├── etfs.py                  # ETF search, 1m-5y price history, forward MC prediction
│   └── backtest.py              # Walk-forward rolling backtest engine driven by page settings
├── get_prices.py                # Historical price extraction via yfinance
├── m_V_o.py                     # Modern Portfolio Theory MVO (calculate_mvo)
├── bl.py                        # Black-Litterman model (compute_bl)
├── mc.py                        # Monte Carlo simulation (run_monte_carlo, mcVaR, mcCVaR)
├── garch_model.py               # GARCH(1,1) dynamic conditional covariance (forecast_garch_covariance)
├── arima_model.py               # ARIMA(1,0,1) time series return forecasting (forecast_arima_returns)
├── macro_data.py                # FRED macroeconomic indicator extraction
└── main.py                      # FastAPI app entrypoint registering routers
```

### API Endpoints Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/portfolio` | Live portfolio value, volatility, return, and holdings with current weights |
| `GET` | `/api/portfolio/forecast` | Monte Carlo expected drift, cone percentiles, VaR, CVaR |
| `POST` | `/api/portfolio/views` | Updates user return views & confidence, runs Black-Litterman MVO (optional `use_arima`) |
| `POST` | `/api/portfolio/calculate` | **Investment calculation endpoint: previews allocation weights, projected returns (ARIMA), covariance, and shares to buy** |
| `POST` | `/api/portfolio/invest` | **Executes daily investment using monthly budget, integrating BL views/confidence, optional GARCH covariance & ARIMA returns into MVO** |
| `GET` | `/api/portfolio/transactions`| Historical transaction ledger |
| `GET` | `/api/etfs/search?q={query}` | Search liquid ETFs and equities |
| `GET` | `/api/etfs/{ticker}?range={1m-5y}` | ETF price, 1M-5Y chart series, factors, and 60d Monte Carlo prediction cone |
| `POST` | `/api/backtest` | Walk-forward backtester driven by page settings (`initial_value`, `budget`, date range, `use_garch`, and `use_arima` toggles) |

---

## 4. Frontend Application (Next.js, Tailwind CSS, Lucide React)

Located in `frontend/src/app/`.

### Routes
1. **Home Page (`/`)**:
   - Header with live portfolio valuation, annualized return, volatility, and monthly budget rate.
   - Search bar with typeahead suggestions linking to `/etfs/:ticker`.
   - Monte Carlo Expected Drift area chart with 5th to 95th percentile confidence cone.
   - Black-Litterman Matrix: Interactive return view and confidence sliders per ETF.
   - Daily investment execution button allocating funds into ETFs via Black-Litterman MVO (with optional GARCH dynamic covariance toggle).
   - Link to Backtesting Studio (`/backtest`).

2. **ETF Detail Page (`/etfs/[ticker]`)**:
   - Live price, 1D dollar change, 1D percent change.
   - Horizon selector (`1M`, `3M`, `6M`, `1Y`, `5Y`) displaying responsive closing price area chart.
   - Monte Carlo forward prediction cone detailing where the ETF is heading (expected future price, median, VaR 95%, CVaR 95%).
   - Quantitative factor cards: Volatility, Sharpe Ratio, CAGR, Max Drawdown, SMA 50, and SMA 200.

3. **Backtest Page (`/backtest`)**:
   - Interactive configuration panel driven entirely by page settings:
     - Date pickers (`start_date`, `end_date`).
     - Trading period dropdown (`monthly`, `daily`).
     - `initial_value`: starting portfolio capital.
     - `budget`: periodic contribution invested on each trading period.
     - Strategy: Black-Litterman MVO, MVO Max Sharpe, Equal Weight.
     - Multi-asset universe selector chips.
     - Page-specific Black-Litterman return views and confidence sliders.
     - **GARCH(1,1) Dynamic Conditional Covariance Toggle**: Interactive switch to activate next-day dynamic conditional covariance estimation.
   - Visualization:
     - Recharts line chart comparing Strategy Portfolio Growth vs SPY Benchmark (receiving identical periodic contributions).
     - Underwater drawdown area chart.
   - Metrics cards: Final Portfolio Value, Total Capital Invested, Total Profit, Return %, CAGR %, Volatility, Sharpe Ratio, Max Drawdown %, Win Rate %, and Covariance Model badge.
   - Periodic rebalancing log table recording asset allocations and GARCH usage per date.

---

## 5. How to Run the System

### 1. Start the FastAPI Server (Port 8000)
```powershell
.\.venv\Scripts\python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```
Interactive API documentation is accessible at `http://127.0.0.1:8000/docs`.

### 2. Start the Next.js Frontend (Port 3000)
```powershell
npm --prefix frontend run dev -- -p 3000
```
- Dashboard: `http://localhost:3000/`
- Backtest Studio: `http://localhost:3000/backtest`
- ETF Detail: `http://localhost:3000/etfs/SPY`

### 3. Verify System End-to-End
Run the verification test script in PowerShell:
```powershell
.\.venv\Scripts\python -c "
import requests
base = 'http://localhost:3000'
p = requests.get(f'{base}/api/portfolio').json()
print('Portfolio Value: $', p.get('portfolio_value'))
etf = requests.get(f'{base}/api/etfs/SPY?range=1y').json()
print('SPY Current Price: $', etf.get('current_price'))
bt = requests.post(f'{base}/api/backtest', json={
    'start_date': '2023-01-01', 'end_date': '2023-08-01',
    'trading_period': 'monthly', 'initial_value': 10000.0,
    'budget': 500.0, 'strategy': 'black_litterman',
    'tickers': ['SPY', 'QQQ', 'TLT', 'GLD']
}).json()
print('Backtest Total Profit: $', bt.get('summary', {}).get('total_profit'))
"
```
