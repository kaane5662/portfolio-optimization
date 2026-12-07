"""Vector Autoregressive (VAR) Modeling and Diebold-Yilmaz Connectedness.

Pure functional implementation leveraging VAR modeling, SciPy linear regression
for CAPM benchmarking, and GFEVD matrix calculations for:
1. Feature extraction: Returns, Momentum, and Volatility.
2. VAR(p) multivariate forecasting across assets.
3. Diebold-Yilmaz (2012) Volatility Spillover Index (Total, Directional, Net).
4. CAPM benchmarking and predicted alpha decomposition.
5. Integration with Black-Litterman and Mean-Variance Optimization.
"""

from __future__ import annotations

import os
from typing import TypedDict, Sequence, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
import scipy.stats as stats
import scipy.linalg as la

from server.black_litterman import (
    optimize_black_litterman_mvo,
    InvestorView,
    BlackLittermanResult,
)
from server.mvo import PortfolioStats


class DieboldYilmazSummary(TypedDict):
    total_spillover_index: float
    gfevd_matrix: pd.DataFrame  # K x K table (rows: receiver i, cols: transmitter j)
    to_spillovers: pd.Series     # Directional shock transmitted to others
    from_spillovers: pd.Series   # Directional shock received from others
    net_spillovers: pd.Series    # To - From (Positive = Transmitter, Negative = Receiver)
    top_transmitters: list[str]
    top_receivers: list[str]


class VARForecastResult(TypedDict):
    asset_predictions: pd.DataFrame  # Columns: var_return, var_vol, var_mom, confidence, capm_expected_return, var_alpha
    forecast_horizon_days: int


class VARBlackLittermanIntegration(TypedDict):
    var_forecasts: VARForecastResult
    diebold_yilmaz: DieboldYilmazSummary
    capm_metrics: pd.DataFrame
    bl_result: BlackLittermanResult
    views_generated: list[InvestorView]


# ---------------------------------------------------------------------------
# 1. Feature Engineering: Returns, Momentum, and Volatility
# ---------------------------------------------------------------------------

def compute_asset_features(
    prices: pd.DataFrame,
    momentum_window: int = 21,
    volatility_window: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pure functional feature extraction for every asset in the price matrix:

    1. Daily Returns: r_t = P_t / P_{t-1} - 1
    2. Momentum: P_t / P_{t-k} - 1 (rolling cumulative return over k days)
    3. Realized Volatility: rolling standard deviation of returns annualized by sqrt(252)
    """
    returns = prices.pct_change().dropna()
    momentum = (prices / prices.shift(momentum_window) - 1.0).dropna()
    volatility = (returns.rolling(window=volatility_window).std() * np.sqrt(252)).dropna()

    common_idx = returns.index.intersection(momentum.index).intersection(volatility.index)
    return returns.loc[common_idx], momentum.loc[common_idx], volatility.loc[common_idx]


# ---------------------------------------------------------------------------
# 2. Vector Autoregressive (VAR) Modeling and Multi-Step Forecasting
# ---------------------------------------------------------------------------

def predict_asset_dynamics_var(
    prices: pd.DataFrame,
    lags: int = 2,
    forecast_horizon_days: int = 21,
) -> VARForecastResult:
    """Pure functional estimation of VAR systems on [Return, Momentum, Volatility].

    Forecasts forward expected returns, projected volatility, and statistical confidence.
    """
    returns_df, mom_df, vol_df = compute_asset_features(prices)
    tickers = list(prices.columns)

    predictions_records = []

    for ticker in tickers:
        # Construct multivariate DataFrame for this asset
        asset_df = pd.DataFrame({
            "return": returns_df[ticker],
            "momentum": mom_df[ticker],
            "volatility": vol_df[ticker],
        }).dropna()

        # Fit VAR model on values (avoids frequency warnings)
        model = VAR(asset_df.values)
        fitted = model.fit(maxlags=lags, ic=None)

        # Multi-step ahead forecast
        k_ar = fitted.k_ar
        history_values = asset_df.values[-k_ar:]
        forecast_steps = fitted.forecast(history_values, steps=forecast_horizon_days)

        # Annualized projected return
        pred_daily_returns = forecast_steps[:, 0]
        pred_period_return = float(np.sum(pred_daily_returns))
        annualized_return = pred_period_return * (252.0 / forecast_horizon_days)

        # Projected average volatility and terminal momentum
        pred_volatility = float(np.mean(forecast_steps[:, 2]))
        pred_momentum = float(forecast_steps[-1, 1])

        # Confidence: derived from return residual variance
        ret_residual_var = float(np.asarray(fitted.sigma_u)[0, 0])
        ann_res_std = np.sqrt(ret_residual_var * 252.0)
        raw_confidence = 1.0 / (1.0 + 3.0 * ann_res_std)
        confidence = float(np.clip(raw_confidence, 0.20, 0.95))

        predictions_records.append({
            "ticker": ticker,
            "var_expected_return": annualized_return,
            "var_projected_volatility": pred_volatility,
            "var_momentum": pred_momentum,
            "confidence": confidence,
            "residual_std": ann_res_std,
        })

    pred_df = pd.DataFrame(predictions_records).set_index("ticker")

    return {
        "asset_predictions": pred_df,
        "forecast_horizon_days": forecast_horizon_days,
    }


# ---------------------------------------------------------------------------
# 3. Diebold-Yilmaz (2012) Volatility Connectedness via GFEVD
# ---------------------------------------------------------------------------

def compute_gfevd(
    phi_coefs: np.ndarray,
    sigma_eps: np.ndarray,
    horizon: int = 10,
) -> np.ndarray:
    """Order-invariant Generalized Forecast Error Variance Decomposition (GFEVD)

    following Pesaran & Shin (1998) and Diebold & Yilmaz (2012).

    Parameters:
    - phi_coefs: (p, K, K) VAR lag coefficients.
    - sigma_eps: (K, K) residual covariance matrix.
    - horizon: Forecast horizon H (default: 10 days).

    Returns:
    - theta_tilde: (K, K) normalized matrix where row i sums to 1.0.
      Entry (i, j) is the percentage of asset i's variance explained by shocks to asset j.
    """
    p_lags, k_vars, _ = phi_coefs.shape

    # 1. Compute VMA coefficients A_h for h = 0 .. horizon-1
    a_matrices = np.zeros((horizon, k_vars, k_vars))
    a_matrices[0] = np.eye(k_vars)

    for h in range(1, horizon):
        a_h = np.zeros((k_vars, k_vars))
        for j in range(min(h, p_lags)):
            a_h += phi_coefs[j] @ a_matrices[h - 1 - j]
        a_matrices[h] = a_h

    # 2. Compute Generalized FEVD
    diag_sigma = np.diag(sigma_eps)
    theta = np.zeros((k_vars, k_vars))

    for i in range(k_vars):
        denom = 0.0
        for h in range(horizon):
            row_i = a_matrices[h][i, :]
            denom += float(row_i @ sigma_eps @ row_i.T)

        denom = max(denom, 1e-12)

        for j in range(k_vars):
            sigma_jj = max(diag_sigma[j], 1e-12)

            num_sum = 0.0
            for h in range(horizon):
                val = float(a_matrices[h][i, :] @ sigma_eps[:, j])
                num_sum += val ** 2

            theta[i, j] = (1.0 / sigma_jj) * (num_sum / denom)

    # 3. Normalize each row to sum to 1.0
    row_sums = theta.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    theta_normalized = theta / row_sums

    return theta_normalized


def compute_diebold_yilmaz_index(
    realized_vols: pd.DataFrame,
    lags: int = 2,
    horizon: int = 10,
    max_assets: int = 20,
) -> DieboldYilmazSummary:
    """Calculate the Diebold-Yilmaz (2012) Volatility Spillover Index.

    Measures total market connectedness, directional spillover TO others,
    directional spillover FROM others, and NET transmitters vs receivers.
    """
    if realized_vols.shape[1] > max_assets:
        selected_tickers = realized_vols.var().sort_values(ascending=False).index[:max_assets].tolist()
        vols_sub = realized_vols[selected_tickers]
    else:
        vols_sub = realized_vols

    tickers = list(vols_sub.columns)
    k_vars = len(tickers)

    # Fit VAR on volatility series values
    model = VAR(vols_sub.values)
    fitted = model.fit(maxlags=lags, ic=None)

    phi_coefs = np.asarray(fitted.coefs)  # shape: (p, K, K)
    sigma_eps = np.asarray(fitted.sigma_u)

    gfevd = compute_gfevd(phi_coefs, sigma_eps, horizon=horizon)
    gfevd_pct = gfevd * 100.0

    # Total Spillover Index (TSI)
    off_diag_sum = float(np.sum(gfevd_pct) - np.trace(gfevd_pct))
    total_spillover = off_diag_sum / k_vars

    # Directional Spillovers
    from_spillover = pd.Series(
        [float(np.sum(gfevd_pct[i, :]) - gfevd_pct[i, i]) for i in range(k_vars)],
        index=tickers,
        name="From_Spillover",
    )

    to_spillover = pd.Series(
        [float(np.sum(gfevd_pct[:, j]) - gfevd_pct[j, j]) for j in range(k_vars)],
        index=tickers,
        name="To_Spillover",
    )

    net_spillover = pd.Series(
        to_spillover - from_spillover,
        index=tickers,
        name="Net_Spillover",
    )

    gfevd_df = pd.DataFrame(gfevd_pct, index=tickers, columns=tickers)

    top_transmitters = list(net_spillover.sort_values(ascending=False).index[:5])
    top_receivers = list(net_spillover.sort_values(ascending=True).index[:5])

    return {
        "total_spillover_index": total_spillover,
        "gfevd_matrix": gfevd_df,
        "to_spillovers": to_spillover,
        "from_spillovers": from_spillover,
        "net_spillovers": net_spillover,
        "top_transmitters": top_transmitters,
        "top_receivers": top_receivers,
    }


# ---------------------------------------------------------------------------
# 4. CAPM Market Benchmarking & Alpha Decomposition via SciPy
# ---------------------------------------------------------------------------

def calculate_capm_metrics(
    asset_returns: pd.DataFrame,
    market_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.03,
) -> pd.DataFrame:
    """Pure functional linear regression of asset excess returns on market excess returns

    using scipy.stats.linregress:
    R_i - R_f = alpha_i + beta_i * (R_m - R_f) + eps_i
    """
    if market_returns is None:
        mkt_ret = asset_returns.mean(axis=1)
    else:
        mkt_ret = market_returns.reindex(asset_returns.index).dropna()

    rf_daily = risk_free_rate / 252.0
    mkt_excess = (mkt_ret - rf_daily).to_numpy()
    mkt_mean_annual = float(mkt_ret.mean() * 252.0)
    mkt_equity_premium = mkt_mean_annual - risk_free_rate

    capm_records = []
    for ticker in asset_returns.columns:
        asset_excess = (asset_returns[ticker] - rf_daily).to_numpy()

        res = stats.linregress(mkt_excess, asset_excess)
        beta = float(res.slope)
        alpha_daily = float(res.intercept)
        alpha_annual = alpha_daily * 252.0
        r_squared = float(res.rvalue ** 2)

        capm_expected = risk_free_rate + beta * mkt_equity_premium

        capm_records.append({
            "ticker": ticker,
            "beta": beta,
            "historical_alpha": alpha_annual,
            "r_squared": r_squared,
            "capm_expected_return": capm_expected,
        })

    return pd.DataFrame(capm_records).set_index("ticker")


# ---------------------------------------------------------------------------
# 5. Integration: VAR -> Diebold-Yilmaz -> Black-Litterman -> MVO
# ---------------------------------------------------------------------------

def generate_bl_views_from_var(
    var_predictions: pd.DataFrame,
    capm_metrics: pd.DataFrame,
    dy_summary: Optional[DieboldYilmazSummary] = None,
    top_k_views: int = 10,
    confidence_scale: float = 1.0,
) -> list[InvestorView]:
    """Pure transformation of VAR forecasts and Diebold-Yilmaz network metrics

    into structured Black-Litterman InvestorView inputs.
    """
    if "capm_expected_return" in var_predictions.columns:
        merged = var_predictions.copy()
    else:
        merged = var_predictions.join(capm_metrics[["capm_expected_return", "beta"]])

    if "var_alpha" not in merged.columns:
        merged["var_alpha"] = merged["var_expected_return"] - merged["capm_expected_return"]

    # Select assets with highest absolute forecast alpha
    ranked = merged.sort_values(by="var_alpha", key=abs, ascending=False).iloc[:top_k_views]

    views: list[InvestorView] = []
    for ticker, row in ranked.iterrows():
        base_conf = float(row["confidence"]) * confidence_scale

        if dy_summary is not None and ticker in dy_summary["net_spillovers"]:
            net_spill = dy_summary["net_spillovers"][ticker]
            # Shock absorber (negative spillover) -> boost confidence
            # Systemic transmitter (positive spillover) -> reduce confidence
            spill_adj = -0.10 * (net_spill / 100.0)
            base_conf += spill_adj

        final_conf = float(np.clip(base_conf, 0.15, 0.90))

        views.append({
            "ticker": str(ticker),
            "return_target": float(row["var_expected_return"]),
            "confidence": final_conf,
        })

    return views


def run_var_black_litterman_pipeline(
    prices: pd.DataFrame,
    cov: pd.DataFrame,
    lags: int = 2,
    forecast_horizon_days: int = 21,
    top_k_views: int = 8,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
    max_weight: Optional[float] = None,
    strategy: str = "max_sharpe",
) -> VARBlackLittermanIntegration:
    """Master pure functional pipeline integrating:

    1. Multi-feature VAR(p) modeling (Returns, Momentum, Volatility).
    2. Diebold-Yilmaz Volatility Connectedness (GFEVD).
    3. CAPM market regression and expected return benchmark.
    4. Black-Litterman optimization driven by VAR insights.
    5. Mean-Variance Optimization (MVO) portfolio weights.
    """
    # 1. VAR Predictions
    var_res = predict_asset_dynamics_var(
        prices=prices,
        lags=lags,
        forecast_horizon_days=forecast_horizon_days,
    )

    # 2. Realized volatilities & Diebold-Yilmaz
    returns_df, _, vol_df = compute_asset_features(prices)
    dy_res = compute_diebold_yilmaz_index(vol_df, lags=lags, horizon=10)

    # 3. CAPM Metrics
    capm_df = calculate_capm_metrics(returns_df, risk_free_rate=risk_free_rate)

    # 4. Synthesize predictions and alphas
    combined_preds = var_res["asset_predictions"].join(capm_df[["capm_expected_return", "beta"]])
    combined_preds["var_alpha"] = combined_preds["var_expected_return"] - combined_preds["capm_expected_return"]
    var_res["asset_predictions"] = combined_preds

    # 5. Generate Black-Litterman Views from VAR + DY
    views = generate_bl_views_from_var(
        var_predictions=combined_preds,
        capm_metrics=capm_df,
        dy_summary=dy_res,
        top_k_views=top_k_views,
    )

    # 6. Optimize Black-Litterman MVO
    bl_res = optimize_black_litterman_mvo(
        cov=cov,
        views=views,
        tau=tau,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        strategy=strategy,
    )

    return {
        "var_forecasts": var_res,
        "diebold_yilmaz": dy_res,
        "capm_metrics": capm_df,
        "bl_result": bl_res,
        "views_generated": views,
    }
