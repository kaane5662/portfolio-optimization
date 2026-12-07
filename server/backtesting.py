"""Walk-forward backtesting module for portfolio strategies.

Pure functional implementation for rolling rebalancing, performance attribution,
cumulative return tracking, drawdown calculation, and strategy comparison.
"""

from __future__ import annotations

from typing import TypedDict, Sequence, Optional, Callable
import numpy as np
import pandas as pd

from server.mvo import (
    estimate_returns,
    estimate_covariance,
    optimize_sharpe_ratio,
    optimize_minimum_variance,
    PortfolioStats,
)


class BacktestMetrics(TypedDict):
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate_pct: float
    average_turnover: float


class BacktestResult(TypedDict):
    strategy_name: str
    equity_curve: pd.Series
    daily_returns: pd.Series
    drawdown_series: pd.Series
    rebalance_dates: list[str]
    rebalance_weights: list[dict[str, float]]
    metrics: BacktestMetrics


def calculate_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """Compute drawdown time series from an equity curve."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown


def calculate_performance_metrics(
    daily_returns: pd.Series,
    equity_curve: pd.Series,
    turnovers: Sequence[float],
    risk_free_rate: float = 0.03,
) -> BacktestMetrics:
    """Compute comprehensive risk and return metrics from daily returns."""
    total_days = len(daily_returns)
    if total_days == 0:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "calmar_ratio": 0.0,
            "win_rate_pct": 0.0,
            "average_turnover": 0.0,
        }

    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)
    years = total_days / 252.0
    cagr = float((1.0 + total_return) ** (1.0 / max(years, 0.01)) - 1.0) if total_return > -1.0 else -1.0

    ann_vol = float(daily_returns.std() * np.sqrt(252))
    rf_daily = risk_free_rate / 252.0

    excess_returns = daily_returns - rf_daily
    sharpe = float(np.sqrt(252) * excess_returns.mean() / (daily_returns.std() + 1e-10))

    # Sortino ratio (downside deviation)
    downside_returns = daily_returns[daily_returns < 0]
    downside_std = float(downside_returns.std() * np.sqrt(252)) if len(downside_returns) > 0 else 1e-6
    sortino = float((cagr - risk_free_rate) / (downside_std + 1e-10))

    # Maximum Drawdown
    dd_series = calculate_drawdown_series(equity_curve)
    max_dd = float(abs(dd_series.min()))

    # Calmar Ratio
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0

    # Win rate
    win_rate = float((daily_returns > 0).mean() * 100.0)
    avg_turnover = float(np.mean(turnovers)) if turnovers else 0.0

    return {
        "total_return": total_return,
        "annualized_return": cagr,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate,
        "average_turnover": avg_turnover,
    }


def run_walk_forward_mvo(
    prices: pd.DataFrame,
    strategy_type: str = "max_sharpe",
    lookback_window: int = 252,
    rebalance_frequency: int = 21,
    max_weight: Optional[float] = None,
    risk_free_rate: float = 0.03,
    transaction_cost_bps: float = 10.0,
) -> BacktestResult:
    """Pure walk-forward rolling backtest for MVO allocations.

    Parameters:
    - prices: T x N DataFrame of daily adjusted close prices.
    - strategy_type: 'max_sharpe', 'min_variance', or 'equal_weight'.
    - lookback_window: In-sample estimation window (e.g. 252 trading days = 1 year).
    - rebalance_frequency: Rebalancing step size in trading days (e.g. 21 days = 1 month).
    - max_weight: Cap on individual asset weight.
    - transaction_cost_bps: Proportional cost in basis points (10 bps = 0.10%).
    """
    returns_all = prices.pct_change().dropna()
    tickers = list(prices.columns)
    n_assets = len(tickers)
    total_days = len(returns_all)

    effective_max = max(max_weight, 1.0 / n_assets) if max_weight is not None else max(0.05, 3.0 / n_assets)

    if total_days <= lookback_window + rebalance_frequency:
        raise ValueError(
            f"Insufficient data for walk-forward backtest. Need at least {lookback_window + rebalance_frequency} days."
        )

    portfolio_daily_returns: list[float] = []
    portfolio_dates: list[pd.Timestamp] = []
    rebalance_dates: list[str] = []
    rebalance_weights_list: list[dict[str, float]] = []
    turnovers: list[float] = []

    current_weights = np.zeros(n_assets)
    cost_fraction = transaction_cost_bps / 10000.0

    # Iterate over rebalance periods
    for start_idx in range(lookback_window, total_days, rebalance_frequency):
        end_idx = min(start_idx + rebalance_frequency, total_days)

        # In-sample window for parameter estimation
        in_sample_prices = prices.iloc[start_idx - lookback_window : start_idx]
        rebalance_date = returns_all.index[start_idx]
        rebalance_dates.append(str(rebalance_date)[:10])

        # Estimate parameters
        mu = estimate_returns(in_sample_prices, method="mean")
        sigma = estimate_covariance(in_sample_prices, method="ledoit_wolf")

        # Solve optimization based on chosen strategy
        if strategy_type == "max_sharpe":
            stats = optimize_sharpe_ratio(
                mu=mu,
                cov=sigma,
                risk_free_rate=risk_free_rate,
                max_weight=effective_max,
            )
        elif strategy_type == "min_variance":
            stats = optimize_minimum_variance(
                cov=sigma,
                mu=mu,
                risk_free_rate=risk_free_rate,
                max_weight=effective_max,
            )
        elif strategy_type == "equal_weight":
            w_eq = np.ones(n_assets) / n_assets
            stats = {
                "weights": {tickers[i]: float(w_eq[i]) for i in range(n_assets)},
            }
        else:
            raise ValueError(f"Unknown strategy_type: {strategy_type}")

        # Form target weight vector
        target_weights = np.zeros(n_assets)
        for ticker, w in stats["weights"].items():
            if ticker in tickers:
                target_weights[tickers.index(ticker)] = w

        rebalance_weights_list.append(stats["weights"])

        # Compute turnover and transaction costs
        turnover = float(np.sum(np.abs(target_weights - current_weights)))
        turnovers.append(turnover)
        rebalance_cost = turnover * cost_fraction
        current_weights = target_weights.copy()

        # Out-of-sample forward holding period
        out_sample_returns = returns_all.iloc[start_idx:end_idx]
        for t_idx, (date, row) in enumerate(out_sample_returns.iterrows()):
            day_return = float(np.dot(current_weights, row.to_numpy()))
            # Deduct rebalance cost on first day of period
            if t_idx == 0:
                day_return -= rebalance_cost

            portfolio_daily_returns.append(day_return)
            portfolio_dates.append(date)

    daily_ret_series = pd.Series(portfolio_daily_returns, index=portfolio_dates, name=strategy_type)
    equity_curve = (1.0 + daily_ret_series).cumprod()
    dd_series = calculate_drawdown_series(equity_curve)

    metrics = calculate_performance_metrics(
        daily_returns=daily_ret_series,
        equity_curve=equity_curve,
        turnovers=turnovers,
        risk_free_rate=risk_free_rate,
    )

    return {
        "strategy_name": strategy_type,
        "equity_curve": equity_curve,
        "daily_returns": daily_ret_series,
        "drawdown_series": dd_series,
        "rebalance_dates": rebalance_dates,
        "rebalance_weights": rebalance_weights_list,
        "metrics": metrics,
    }
