import re
import pandas
from pypfopt.cla import np
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt import expected_returns, objective_functions, risk_models
import yfinance as yf

def get_top_25_stocks():
    """
    Fetches the current top 25 US stocks by market cap using yfinance Tickers.
    Note: yfinance does not directly provide a top market cap list; this uses a popular S&P 500 proxy.
    """
    # Common set of 25 largest US companies (tickers can be updated as needed)
    top_25_tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "LLY",
        "UNH", "JPM", "V", "XOM", "MA", "AVGO", "JNJ", "PG", "HD", "MRK", "COST", 
        "ABBV", "ADBE", "PEP", "KO", "WMT"
    ]
    data = yf.download(top_25_tickers, period="1y", group_by='ticker', auto_adjust=True, progress=False)
    # Return closing prices in DataFrame: columns -> tickers, rows -> date
    close_prices = {}
    for ticker in top_25_tickers:
        if (ticker in data) and ('Close' in data[ticker]):
            close_prices[ticker] = data[ticker]['Close']
        else:
            # fallback for single column format (yfinance may return flat columns in some cases)
            close_prices[ticker] = data['Close'][ticker]
    prices_df = pandas.DataFrame(close_prices)
    return prices_df


def calculate_mvo(prices:pandas.DataFrame, conditional_volatilty=None, projected_returns=None):
  if projected_returns is not None:
     exp_returns = projected_returns
     exp_returns_mean = projected_returns
  else:
    exp_returns = expected_returns.ema_historical_return(prices, frequency=252)
    exp_returns_mean = expected_returns.mean_historical_return(prices, frequency=252)
  if conditional_volatilty is not None:
    cov_matrix = conditional_volatilty
  else:
    cov_matrix = risk_models.CovarianceShrinkage(prices, log_returns=True).ledoit_wolf()
      
  
  ef = EfficientFrontier(exp_returns, cov_matrix)
  ef.add_objective(objective_functions.L2_reg)
  # ef.add_constraint(lambda x : x >= 0.05)
  ef.add_constraint(lambda x: x <= .4)
  port = ef.max_sharpe()
  
  performance = ef.portfolio_performance()

  print(port)
  # Print all values and their meaning from performance tuple
  perf_keys = ["Expected Annual Return", "Annual Volatility", "Sharpe Ratio"]
  for key, val in zip(perf_keys, performance):
      print(f"{key}: {val:.4f}")
  return {
    'cov_matrix':cov_matrix,
    'weights':port,
    'performance':performance,
    'exp_returns': exp_returns,
    'exp_returns_mean': exp_returns_mean,

  }



if __name__ == "__main__":
    prices=  get_top_25_stocks()
    returns = prices.pct_change(fill_method=None).dropna()
    
    
    calculate_mvo(prices)


