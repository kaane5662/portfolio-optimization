import pandas as pd
from typing import Optional, Union
from pypfopt import BlackLittermanModel, black_litterman, risk_models


def compute_bl(
    prices: pd.DataFrame,
    market_prices: pd.Series,
    views: dict[str, float],
    views_confidence: Optional[list[float]] = None,
    market_caps: Optional[Union[pd.Series, dict[str, float]]] = None,
    risk_free_rate: float = 0.03,
    tau: float = 0.05,
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """
    Computes Black-Litterman market-implied prior and posterior returns.

    :param prices: pd.DataFrame of historical asset close prices.
    :param market_prices: pd.Series of market benchmark prices (e.g. SPY).
    :param views: dict mapping ticker to expected annual return (e.g. {'AAPL': 0.15}).
    :param views_confidence: list of confidence levels between 0.0 and 1.0.
    :param market_caps: dict or pd.Series of asset market caps. Defaults to equal-weight proxy.
    :param risk_free_rate: Annualized risk-free rate.
    :param tau: Weight on prior uncertainty (typically 0.025 to 0.05).
    :return: (posterior_returns, posterior_cov, prior_returns)
    """
    # 1. Covariance matrix from ticker prices
    cov_matrix = risk_models.CovarianceShrinkage(prices, log_returns=True).ledoit_wolf()
    cov_matrix_normal = risk_models.CovarianceShrinkage(prices, log_returns=True).ledoit_wolf()

    # 2. Market-implied risk aversion (delta)
    try:
        delta = black_litterman.market_implied_risk_aversion(
            market_prices,
            risk_free_rate=risk_free_rate,
            frequency=252,
        )
        if delta is None or delta <= 0:
            delta = 2.5
    except Exception:
        delta = 2.5

    # 3. Market equilibrium prior returns (Pi)
    if market_caps is None:
        market_caps = pd.Series(1.0, index=prices.columns)

    market_prior = black_litterman.market_implied_prior_returns(
        market_caps=market_caps,
        risk_aversion=delta,
        cov_matrix=cov_matrix,
        risk_free_rate=risk_free_rate,
    )

    # 4. Posterior returns blending prior and views
    use_idzorek = views_confidence is not None and len(views_confidence) == len(views)
    bl = BlackLittermanModel(
        cov_matrix=cov_matrix,
        pi=market_prior,
        absolute_views=views,
        view_confidences=views_confidence if use_idzorek else None,
        omega="idzorek" if use_idzorek else "default",
        tau=tau,
        risk_aversion=delta,
    )

    posterior_rets = bl.bl_returns()
    posterior_cov = bl.bl_cov()

    return posterior_rets, posterior_cov, market_prior
    
