"""Simplified Mean-Variance Optimization module leveraging PyPortfolioOpt.

Pure functional interfaces for expected return estimation, covariance shrinkage,
Sharpe ratio maximization, minimum volatility, and efficient frontier computation.
"""

from __future__ import annotations

from typing import TypedDict, Sequence, Optional
import numpy as np
import pandas as pd
from pypfopt import expected_returns, risk_models, EfficientFrontier


class PortfolioStats(TypedDict):
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    diversification_ratio: float
    effective_n_assets: float


class EfficientFrontierResult(TypedDict):
    returns: list[float]
    volatilities: list[float]
    sharpe_ratios: list[float]
    weights_list: list[dict[str, float]]


def estimate_returns(
    prices: pd.DataFrame,
    method: str = "mean",
    frequency: int = 252,
) -> pd.Series:
    """Pure functional estimation of annualized expected returns using PyPortfolioOpt.

    Methods: 'mean', 'ema', 'capm'
    """
    if method == "mean":
        return expected_returns.mean_historical_return(prices, frequency=frequency)
    elif method == "ema":
        return expected_returns.ema_historical_return(prices, frequency=frequency)
    elif method == "capm":
        return expected_returns.capm_return(prices, frequency=frequency)
    else:
        raise ValueError(f"Unknown return method: {method}. Use 'mean', 'ema', or 'capm'.")


def estimate_covariance(
    prices: pd.DataFrame,
    method: str = "ledoit_wolf",
    frequency: int = 252,
) -> pd.DataFrame:
    """Pure functional estimation of annualized covariance matrix using PyPortfolioOpt.

    Methods:
    - 'ledoit_wolf': Analytical shrinkage towards constant correlation (avoids singularity when N is large).
    - 'sample': Standard sample covariance.
    - 'exp_cov': Exponentially weighted covariance.
    """
    if method == "ledoit_wolf":
        cs = risk_models.CovarianceShrinkage(prices, frequency=frequency)
        return cs.ledoit_wolf()
    elif method == "sample":
        return risk_models.sample_cov(prices, frequency=frequency)
    elif method == "exp_cov":
        return risk_models.exp_cov(prices, frequency=frequency)
    else:
        raise ValueError(f"Unknown covariance method: {method}")


def calculate_diversification_ratio(weights: dict[str, float], cov: pd.DataFrame) -> float:
    """Compute Choueifaty & Coignard Diversification Ratio:

    DR = (w^T * individual_volatilities) / portfolio_volatility
    """
    tickers = list(cov.columns)
    w_vec = np.array([weights.get(t, 0.0) for t in tickers])
    vol_vec = np.sqrt(np.diag(cov.to_numpy()))

    weighted_vol = float(np.dot(w_vec, vol_vec))
    port_var = float(w_vec.T @ cov.to_numpy() @ w_vec)
    port_vol = np.sqrt(max(port_var, 1e-10))

    return weighted_vol / port_vol if port_vol > 1e-6 else 1.0


def calculate_effective_n_assets(weights: dict[str, float]) -> float:
    """Compute Inverse Herfindahl-Hirschman Index: 1 / sum(w_i^2)."""
    hhi = sum(w ** 2 for w in weights.values() if w > 1e-6)
    return float(1.0 / hhi) if hhi > 1e-6 else 0.0


def optimize_sharpe_ratio(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.03,
    max_weight: Optional[float] = None,
    weight_cutoff: float = 1e-4,
) -> PortfolioStats:
    """Compute Tangency portfolio maximizing Sharpe ratio via PyPortfolioOpt."""
    n_assets = len(mu)
    effective_max = max(max_weight, 1.0 / n_assets) if max_weight is not None else max(0.05, 3.0 / n_assets)
    bounds = (0.0, effective_max)

    ef = EfficientFrontier(mu, cov, weight_bounds=bounds)
    try:
        ef.max_sharpe(risk_free_rate=risk_free_rate)
    except Exception:
        # When all/most assets underperform the risk-free rate, max_sharpe is infeasible.
        # Fallback to the Global Minimum Volatility portfolio.
        ef = EfficientFrontier(mu, cov, weight_bounds=bounds)
        ef.min_volatility()

    cleaned_weights = ef.clean_weights(cutoff=weight_cutoff)
    ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate, verbose=False)

    # Sort weights descending
    sorted_weights = dict(sorted(cleaned_weights.items(), key=lambda item: item[1], reverse=True))
    dr = calculate_diversification_ratio(sorted_weights, cov)
    eff_n = calculate_effective_n_assets(sorted_weights)

    return {
        "weights": sorted_weights,
        "expected_return": float(ret),
        "volatility": float(vol),
        "sharpe_ratio": float(sharpe),
        "diversification_ratio": float(dr),
        "effective_n_assets": float(eff_n),
    }


def optimize_minimum_variance(
    cov: pd.DataFrame,
    mu: Optional[pd.Series] = None,
    risk_free_rate: float = 0.03,
    max_weight: Optional[float] = None,
    weight_cutoff: float = 1e-4,
) -> PortfolioStats:
    """Compute Global Minimum Volatility portfolio via PyPortfolioOpt."""
    n_assets = len(cov)
    # Default to zero expected returns if not supplied, since min vol only requires cov
    mu_series = mu if mu is not None else pd.Series(0.0, index=cov.columns)
    effective_max = max(max_weight, 1.0 / n_assets) if max_weight is not None else max(0.05, 3.0 / n_assets)
    bounds = (0.0, effective_max)

    ef = EfficientFrontier(mu_series, cov, weight_bounds=bounds)
    ef.min_volatility()
    cleaned_weights = ef.clean_weights(cutoff=weight_cutoff)
    ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate, verbose=False)

    sorted_weights = dict(sorted(cleaned_weights.items(), key=lambda item: item[1], reverse=True))
    dr = calculate_diversification_ratio(sorted_weights, cov)
    eff_n = calculate_effective_n_assets(sorted_weights)

    return {
        "weights": sorted_weights,
        "expected_return": float(ret),
        "volatility": float(vol),
        "sharpe_ratio": float(sharpe),
        "diversification_ratio": float(dr),
        "effective_n_assets": float(eff_n),
    }


def compute_equal_weighted_portfolio(
    tickers: Sequence[str],
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.03,
) -> PortfolioStats:
    """Pure functional computation of equal-weighted (1/N) benchmark stats."""
    n = len(tickers)
    w_val = 1.0 / n
    weights = {t: w_val for t in tickers}

    w_vec = np.ones(n) / n
    mu_vec = mu.to_numpy()
    cov_mat = cov.to_numpy()

    ret = float(np.dot(w_vec, mu_vec))
    vol = float(np.sqrt(w_vec.T @ cov_mat @ w_vec))
    sharpe = float((ret - risk_free_rate) / vol if vol > 1e-6 else 0.0)
    dr = calculate_diversification_ratio(weights, cov)
    eff_n = float(n)

    return {
        "weights": weights,
        "expected_return": ret,
        "volatility": vol,
        "sharpe_ratio": sharpe,
        "diversification_ratio": dr,
        "effective_n_assets": eff_n,
    }


def compute_efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    num_points: int = 30,
    risk_free_rate: float = 0.03,
    max_weight: Optional[float] = None,
) -> EfficientFrontierResult:
    """Compute points along the Markowitz Efficient Frontier via PyPortfolioOpt."""
    n_assets = len(mu)
    effective_max = max(max_weight, 1.0 / n_assets) if max_weight is not None else max(0.05, 3.0 / n_assets)
    bounds = (0.0, effective_max)

    # 1. Determine min volatility portfolio to find base return
    min_stats = optimize_minimum_variance(cov, mu, risk_free_rate=risk_free_rate, max_weight=effective_max)
    min_ret = min_stats["expected_return"]

    # 2. Approximate theoretical max return with weight cap
    sorted_mu = mu.sort_values(ascending=False).to_numpy()
    top_k = int(np.ceil(1.0 / effective_max))
    max_ret = float(np.mean(sorted_mu[:top_k]))

    target_returns = np.linspace(min_ret, max_ret * 0.99, num_points)

    frontier_returns: list[float] = []
    frontier_vols: list[float] = []
    frontier_sharpes: list[float] = []
    frontier_weights: list[dict[str, float]] = []

    for target_ret in target_returns:
        try:
            ef = EfficientFrontier(mu, cov, weight_bounds=bounds)
            ef.efficient_return(target_return=target_ret)
            w = ef.clean_weights(cutoff=1e-4)
            ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate, verbose=False)

            frontier_returns.append(float(ret))
            frontier_vols.append(float(vol))
            frontier_sharpes.append(float(sharpe))
            frontier_weights.append(dict(sorted(w.items(), key=lambda x: x[1], reverse=True)))
        except Exception:
            continue

    return {
        "returns": frontier_returns,
        "volatilities": frontier_vols,
        "sharpe_ratios": frontier_sharpes,
        "weights_list": frontier_weights,
    }
