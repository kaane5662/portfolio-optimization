import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR


def fit_stock_var(stock_prices: pd.DataFrame, max_lags: int = 10):
    """
    Fit a VAR model using historical stock prices.

    Parameters
    ----------
    stock_prices : pd.DataFrame
        Historical adjusted prices. Each column represents a ticker,
        and each row represents a trading date.
    max_lags : int
        Maximum number of lags to consider using AIC.

    Returns
    -------
    dict
        daily_returns: Historical daily log returns.
        model: Fitted VAR model.
        lag_order: Selected number of lags.
        daily_forecast: One-step-ahead daily return forecast.
        annualized_returns: Annualized expected log returns.
        annualized_cov: Annualized covariance matrix.
    """

    # 1. Clean prices
    stock_prices = stock_prices.sort_index().dropna()

    if stock_prices.empty or len(stock_prices) < 3:
        raise ValueError("Insufficient price history.")

    if (stock_prices <= 0).any().any():
        raise ValueError("Stock prices must be positive.")

    # 2. Calculate daily log returns
    daily_returns = np.log(stock_prices / stock_prices.shift(1))
    daily_returns = daily_returns.dropna()

    # 3. Fit VAR model and select lag order using AIC
    model = VAR(daily_returns)

    max_lags = min(max_lags, max(1, len(daily_returns) // 5))
    selection = model.select_order(maxlags=max_lags)

    lag_order = selection.selected_orders["aic"]

    if lag_order is None:
        lag_order = 1

    # 4. Fit model
    fitted_model = model.fit(lag_order)

    # 5. Forecast the next trading day's log returns
    daily_forecast_values = fitted_model.forecast(
        daily_returns.values[-lag_order:],
        steps=1
    )

    daily_forecast = pd.Series(
        daily_forecast_values[0],
        index=daily_returns.columns,
        name="Daily Forecast"
    )

    # 6. Annualize expected log returns
    annualized_returns = daily_forecast * 252

    # 7. Annualize covariance matrix
    annualized_cov = daily_returns.cov() * 252

    return {
        "daily_returns": daily_returns,
        "model": fitted_model,
        "lag_order": lag_order,
        "daily_forecast": daily_forecast,
        "annualized_returns": annualized_returns,
        "annualized_cov": annualized_cov,
    }