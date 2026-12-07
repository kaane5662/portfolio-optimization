import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
try:
    from get_prices import get_ticker_prices
    from m_V_o import calculate_mvo
except ImportError:
    from server.get_prices import get_ticker_prices
    from server.m_V_o import calculate_mvo


def run_monte_carlo(weights,meanReturns, covMatrix, initial_value=1000,mc_sims=400, T=100, plot=True, tickers=None):
  if tickers is None:
    tickers = [t for t in weights.keys() if t in meanReturns.index and t in covMatrix.index] if isinstance(weights, dict) else list(meanReturns.index)
  weights = np.array([weights[ticker] for ticker in tickers])

  meanReturns = meanReturns.loc[tickers].to_numpy()
  covMatrix = covMatrix.loc[tickers, tickers].to_numpy()
  meanM = np.full(shape=(T, len(weights)), fill_value=meanReturns)
  meanM = meanM.T

  portfolio_sims = np.full(shape=(T, mc_sims), fill_value=0.0)

  initialPortfolio = initial_value

  for m in range(0, mc_sims):
      # MC loops
      Z = np.random.normal(size=(T, len(weights)))
      L = np.linalg.cholesky(covMatrix)
      dailyReturns = meanM + np.inner(L, Z)
      portfolio_sims[:,m] = np.cumprod(np.inner(weights, dailyReturns.T)+1)*initialPortfolio
  if plot:
    plt.plot(portfolio_sims)
    plt.ylabel('Portfolio Value ($)')
    plt.xlabel('Days')
    plt.title('MC simulation of a stock portfolio')
    plt.show()

  return portfolio_sims
     
def mcVaR(returns, alpha=5):
    """ Input: pandas series of returns
        Output: percentile on return distribution to a given confidence level alpha
    """
    if isinstance(returns, pd.Series):
        return np.percentile(returns, alpha)
    else:
        raise TypeError("Expected a pandas data series.")

def mcCVaR(returns, alpha=5):
    """ Input: pandas series of returns
        Output: CVaR or Expected Shortfall to a given confidence level alpha
    """
    if isinstance(returns, pd.Series):
        belowVaR = returns <= mcVaR(returns, alpha=alpha)
        return returns[belowVaR].mean()
    else:
        raise TypeError("Expected a pandas data series.")

if __name__ == "__main__":
    tickers = ["SPY", "QQQ", "TLT", "GLD"]

    prices = get_ticker_prices(
    tickers,
    start="2026-01-01",
    )

    initial_portfolio = 10000
    mvo_results = calculate_mvo(prices)
    print(mvo_results['exp_returns'])
    portfolio_sims = run_monte_carlo(mvo_results['weights'], mvo_results['exp_returns_mean'], mvo_results['cov_matrix'],initial_portfolio,T=50)
    portResults = pd.Series(portfolio_sims[-1,:])

    VaR = initial_portfolio - mcVaR(portResults, alpha=5)
    CVaR = initial_portfolio - mcCVaR(portResults, alpha=5)
    print('VaR ${}'.format(round(VaR,2)))
    print('CVaR ${}'.format(round(CVaR,2)))
