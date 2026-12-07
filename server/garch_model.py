
import numpy as np
import pandas as pd
import yfinance as yf

from arch import arch_model
from sklearn.covariance import LedoitWolf
from pypfopt import EfficientFrontier
try:
    from get_prices import get_ticker_prices
    from m_V_o import calculate_mvo
except ImportError:
    from server.get_prices import get_ticker_prices
    from server.m_V_o import calculate_mvo
def forecast_garch_covariance(returns: pd.DataFrame):
    """
    Forecast next trading day's covariance matrix.

    returns: Daily decimal returns, with stocks as columns.
    """
    tickers = returns.columns
    daily_vols = {}

    # 1. Fit a GARCH(1,1) model for each stock
    for ticker in tickers:
        stock_returns = returns[ticker] * 100

        model = arch_model(
            stock_returns,
            mean="Constant",
            vol="GARCH",
            p=1,
            q=2,
            dist="normal"
        )

        result = model.fit(disp="off")

        # 2. Forecast next day's conditional variance
        forecast = result.forecast(horizon=1)
        variance = forecast.variance.iloc[-1, 0]

        # Convert percentage-point variance to decimal volatility
        daily_vols[ticker] = np.sqrt(variance) / 100

    volatility = pd.Series(daily_vols)

    # 3. Estimate historical correlations with shrinkage
    lw = LedoitWolf().fit(returns.values)
    historical_cov = pd.DataFrame(
        lw.covariance_,
        index=tickers,
        columns=tickers
    )

    std = np.sqrt(np.diag(historical_cov))
    corr = historical_cov.div(std, axis=0).div(std, axis=1)

    # 4. Build forecast covariance: Sigma = D @ R @ D
    D = np.diag(volatility.loc[tickers].values)

    covariance = pd.DataFrame(
        D @ corr.values @ D,
        index=tickers,
        columns=tickers
    )

    return covariance*252, volatility


if __name__ == "__main__":
    test_tickers = [
        "COIN",
        "MSTR",
        "HOOD",
        "SMCI",
        "AMD",
        "PLTR",
        "TSLA",
        "NVDA",
        "AAPL",
        "KO",
        "GPRO"
    ]
    prices=  get_ticker_prices(test_tickers)
    returns = prices.pct_change(fill_method=None).dropna()
    cov_matrix, volatility  = forecast_garch_covariance(returns)
    calculate_mvo(prices)
    print("Conditional volatility: ",volatility)
    print("Volatility", returns.std())