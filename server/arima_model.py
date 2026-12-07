
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
try:
    from get_prices import get_ticker_prices
    from m_V_o import calculate_mvo
except ImportError:
    from server.get_prices import get_ticker_prices
    from server.m_V_o import calculate_mvo
import numpy as np
import matplotlib.pyplot as plt
def plot_arima_forecast(returns, ticker, forecast, steps=21):
    series = returns[ticker].dropna().reset_index(drop=True)

    

    historical_x = np.arange(len(series))
    forecast_x = np.arange(len(series), len(series) + steps)

    plt.figure(figsize=(12, 5))

    plt.plot(historical_x, series, label="Historical Returns")
    plt.plot(forecast_x, forecast, label="ARIMA Forecast", color="orange")

    plt.axvline(
        x=len(series) - 1,
        color="red",
        linestyle="--",
        label="Forecast Start"
    )

    plt.title(f"{ticker} - ARIMA(1,0,1) Return Forecast")
    plt.xlabel("Trading Days")
    plt.ylabel("Daily Returns")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return forecast

def forecast_arima_returns(returns:pd.DataFrame, plot=False):
    expected_returns = {}

    for ticker in returns.columns:
        series = returns[ticker].reset_index(drop=True)
        print(ticker)

        # Fit ARIMA to daily returns
        model = ARIMA(series, order=(1, 0, 1))
        fitted = model.fit()
        steps = 21
        # Forecast the next 21 trading days
        forecast = fitted.forecast(steps=steps)
        if plot:
            plot_arima_forecast(returns, ticker, forecast, steps)
        print(fitted.params)
        # Estimate annualized arithmetic expected return
        expected_returns[ticker] = forecast.mean() * 252

    mu = pd.Series(expected_returns)
    print(mu)
    
    return mu

if __name__ == "__main__":
    tickers = ["JPM", "V", "WMT", "XOM", "CVX"]
    prices = get_ticker_prices(tickers)
    returns = prices.pct_change(fill_method=None).dropna()
    projected_returns = forecast_arima_returns(returns, plot=False)
    calculate_mvo(prices, projected_returns=projected_returns)
