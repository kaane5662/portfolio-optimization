"""Black-Litterman Model with Investor Insights and Confidence Levels.

Pure functional module integrating market-implied equilibrium returns,
subjective investor views, and confidence weighting into Mean-Variance Optimization.
"""

from __future__ import annotations

from typing import TypedDict, Sequence, Optional, Union
import numpy as np
import pandas as pd
from pypfopt import black_litterman, risk_models
from pypfopt.black_litterman import BlackLittermanModel

from server.mvo import (
    optimize_sharpe_ratio,
    optimize_minimum_variance,
    compute_efficient_frontier,
    PortfolioStats,
    EfficientFrontierResult,
)


class InvestorView(TypedDict, total=False):
    # Absolute view: ticker -> expected return (e.g. {'NVDA': 0.25})
    ticker: str
    return_target: float
    confidence: float  # Value in (0.0, 1.0], e.g. 0.80 = 80% confident
    # For relative views (e.g. asset_a outperforms asset_b by margin)
    asset_a: str
    asset_b: str
    relative_margin: float


class BlackLittermanResult(TypedDict):
    prior_returns: pd.Series
    posterior_returns: pd.Series
    posterior_cov: pd.DataFrame
    delta_returns: pd.Series  # Posterior - Prior
    views_applied: list[dict]
    optimal_portfolio: PortfolioStats
    allocation_tilts: dict[str, float]  # BL Weight - Prior Weight


def compute_market_implied_prior(
    cov: pd.DataFrame,
    market_caps: Optional[Union[pd.Series, dict[str, float]]] = None,
    risk_aversion: Optional[float] = None,
    market_prices: Optional[pd.Series] = None,
    risk_free_rate: float = 0.03,
) -> tuple[pd.Series, float]:
    """Pure functional estimation of market equilibrium prior returns Pi:

    Pi = delta * Sigma * w_mkt

    If market_caps are not supplied, defaults to equal-weighted market portfolio.
    If risk_aversion (delta) is not supplied, estimates it from market_prices or defaults to 2.5.
    """
    tickers = list(cov.columns)
    n = len(tickers)

    # 1. Estimate risk aversion parameter delta
    if risk_aversion is not None:
        delta = float(risk_aversion)
    elif market_prices is not None and len(market_prices) > 20:
        try:
            delta = float(
                black_litterman.market_implied_risk_aversion(
                    market_prices,
                    risk_free_rate=risk_free_rate,
                )
            )
        except Exception:
            delta = 2.5
    else:
        # Standard financial economics benchmark delta ~ 2.5 - 3.0
        delta = 2.5

    # 2. Market weights
    if market_caps is not None:
        if isinstance(market_caps, dict):
            mc_series = pd.Series(market_caps)
        else:
            mc_series = market_caps
        mc_sub = mc_series.reindex(tickers).fillna(0.0)
        total_cap = mc_sub.sum()
        if total_cap > 0:
            w_mkt = (mc_sub / total_cap).to_numpy()
        else:
            w_mkt = np.ones(n) / n
    else:
        # Equal-weight proxy for market equilibrium
        w_mkt = np.ones(n) / n

    # 3. Equilibrium returns: Pi = delta * Cov * w_mkt
    pi_vec = delta * (cov.to_numpy() @ w_mkt)
    pi = pd.Series(pi_vec, index=tickers, name="Market_Prior_Returns")

    return pi, delta


def format_investor_views(
    views: Sequence[InvestorView],
    tickers: Sequence[str],
) -> tuple[dict[str, float], Optional[pd.DataFrame], Optional[np.ndarray], list[float], list[dict]]:
    """Pure functional parser for investor views and confidence levels.

    Separates absolute views and relative views into:
    - absolute_views dict {ticker: return}
    - P matrix, Q vector for relative views
    - confidences list
    """
    absolute_views: dict[str, float] = {}
    abs_confidences: list[float] = []
    applied_views_log: list[dict] = []

    rel_p_rows: list[np.ndarray] = []
    rel_q_vals: list[float] = []
    rel_confidences: list[float] = []

    ticker_to_idx = {t: i for i, t in enumerate(tickers)}

    for v in views:
        conf = float(v.get("confidence", 0.60))
        conf = max(0.01, min(0.99, conf))

        # Absolute view
        if "ticker" in v and "return_target" in v:
            t = v["ticker"]
            if t in ticker_to_idx:
                ret = float(v["return_target"])
                absolute_views[t] = ret
                abs_confidences.append(conf)
                applied_views_log.append({
                    "type": "absolute",
                    "description": f"{t} expected return = {ret*100:.1f}%",
                    "confidence": f"{conf*100:.0f}%",
                })

        # Relative view: asset_a outperforms asset_b by margin
        elif "asset_a" in v and "asset_b" in v and "relative_margin" in v:
            a = v["asset_a"]
            b = v["asset_b"]
            if a in ticker_to_idx and b in ticker_to_idx:
                row = np.zeros(len(tickers))
                row[ticker_to_idx[a]] = 1.0
                row[ticker_to_idx[b]] = -1.0
                margin = float(v["relative_margin"])

                rel_p_rows.append(row)
                rel_q_vals.append(margin)
                rel_confidences.append(conf)
                applied_views_log.append({
                    "type": "relative",
                    "description": f"{a} outperforms {b} by {margin*100:+.1f}%",
                    "confidence": f"{conf*100:.0f}%",
                })

    P = pd.DataFrame(rel_p_rows, columns=tickers) if rel_p_rows else None
    Q = np.array(rel_q_vals).reshape(-1, 1) if rel_q_vals else None
    confidences = abs_confidences + rel_confidences

    return absolute_views, P, Q, confidences, applied_views_log


def compute_black_litterman_estimates(
    cov: pd.DataFrame,
    views: Sequence[InvestorView],
    market_caps: Optional[Union[pd.Series, dict[str, float]]] = None,
    risk_aversion: Optional[float] = None,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
) -> tuple[pd.Series, pd.DataFrame, pd.Series, list[dict]]:
    """Compute the Black-Litterman posterior expected returns and covariance matrix.

    Master equation:
    E[R]_BL = [(tau*Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau*Sigma)^-1 Pi + P^T Omega^-1 Q]
    """
    tickers = list(cov.columns)
    pi, delta = compute_market_implied_prior(
        cov=cov,
        market_caps=market_caps,
        risk_aversion=risk_aversion,
        risk_free_rate=risk_free_rate,
    )

    if not views:
        # No views provided: posterior equals equilibrium prior
        return pi, cov, pd.Series(0.0, index=tickers), []

    abs_views, P, Q, confidences, view_logs = format_investor_views(views, tickers)

    # Instantiate BlackLittermanModel from PyPortfolioOpt
    if abs_views and P is None:
        bl = BlackLittermanModel(
            cov_matrix=cov,
            pi=pi,
            absolute_views=abs_views,
            view_confidences=confidences if confidences else None,
            tau=tau,
            risk_aversion=delta,
        )
    elif P is not None and not abs_views:
        bl = BlackLittermanModel(
            cov_matrix=cov,
            pi=pi,
            P=P.to_numpy(),
            Q=Q,
            view_confidences=confidences if confidences else None,
            tau=tau,
            risk_aversion=delta,
        )
    else:
        # Both absolute and relative: merge absolute into P, Q
        merged_p_rows = []
        merged_q_vals = []
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}
        for t, val in abs_views.items():
            row = np.zeros(len(tickers))
            row[ticker_to_idx[t]] = 1.0
            merged_p_rows.append(row)
            merged_q_vals.append(val)

        if P is not None:
            merged_p_rows.extend(P.to_numpy())
            merged_q_vals.extend(Q.flatten())

        bl = BlackLittermanModel(
            cov_matrix=cov,
            pi=pi,
            P=np.array(merged_p_rows),
            Q=np.array(merged_q_vals).reshape(-1, 1),
            view_confidences=confidences if confidences else None,
            tau=tau,
            risk_aversion=delta,
        )

    posterior_returns = bl.bl_returns()
    posterior_cov = bl.bl_cov()
    delta_returns = posterior_returns - pi

    return posterior_returns, posterior_cov, delta_returns, view_logs


def optimize_black_litterman_mvo(
    cov: pd.DataFrame,
    views: Sequence[InvestorView],
    market_caps: Optional[Union[pd.Series, dict[str, float]]] = None,
    risk_aversion: Optional[float] = None,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
    max_weight: Optional[float] = None,
    strategy: str = "max_sharpe",
) -> BlackLittermanResult:
    """End-to-end integration of Black-Litterman with Mean-Variance Optimization.

    1. Computes market prior returns Pi.
    2. Blends investor views & confidences with the prior via the BL formula.
    3. Feeds posterior returns E[R]_BL and posterior covariance Sigma_BL into MVO.
    4. Computes allocation tilts (BL optimal weights vs. Prior optimal weights).
    """
    pi, delta = compute_market_implied_prior(
        cov=cov,
        market_caps=market_caps,
        risk_aversion=risk_aversion,
        risk_free_rate=risk_free_rate,
    )

    posterior_returns, posterior_cov, delta_returns, view_logs = compute_black_litterman_estimates(
        cov=cov,
        views=views,
        market_caps=market_caps,
        risk_aversion=delta,
        tau=tau,
        risk_free_rate=risk_free_rate,
    )

    # 1. Optimize baseline prior portfolio (market-implied equilibrium)
    if strategy == "max_sharpe":
        prior_portfolio = optimize_sharpe_ratio(
            mu=pi,
            cov=cov,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
        )
        # 2. Optimize Black-Litterman tilted portfolio
        bl_portfolio = optimize_sharpe_ratio(
            mu=posterior_returns,
            cov=posterior_cov,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
        )
    elif strategy == "min_variance":
        prior_portfolio = optimize_minimum_variance(
            cov=cov,
            mu=pi,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
        )
        bl_portfolio = optimize_minimum_variance(
            cov=posterior_cov,
            mu=posterior_returns,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
        )
    else:
        raise ValueError(f"Unknown optimization strategy: {strategy}")

    # Compute allocation tilt (shift in weights due to investor views)
    tickers = list(cov.columns)
    prior_weights = prior_portfolio["weights"]
    bl_weights = bl_portfolio["weights"]

    tilts: dict[str, float] = {}
    for t in tickers:
        tilt = bl_weights.get(t, 0.0) - prior_weights.get(t, 0.0)
        if abs(tilt) > 1e-4:
            tilts[t] = float(tilt)

    # Sort tilts by magnitude of change
    sorted_tilts = dict(sorted(tilts.items(), key=lambda x: abs(x[1]), reverse=True))

    return {
        "prior_returns": pi,
        "posterior_returns": posterior_returns,
        "posterior_cov": posterior_cov,
        "delta_returns": delta_returns,
        "views_applied": view_logs,
        "optimal_portfolio": bl_portfolio,
        "allocation_tilts": sorted_tilts,
    }
