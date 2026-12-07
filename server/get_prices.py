import yfinance as yf
import pandas as pd


def get_ticker_prices(
    tickers: list[str],
    start: str = "2020-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """
    Fetch adjusted closing prices for multiple tickers.

    Returns:
        DataFrame indexed by date, with one column per ticker.
    """
    if not tickers:
        raise ValueError("tickers cannot be empty")

    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError("No price data returned. Check ticker symbols and dates.")

    # auto_adjust=True adjusts OHLC prices, so use Close.
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        # Handles a single ticker's non-MultiIndex response.
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})

    # Keep requested ticker order and remove dates with missing prices.
    available = [ticker for ticker in tickers if ticker in prices.columns]
    prices = prices.reindex(columns=available).dropna()

    if prices.empty:
        raise ValueError("No complete price observations available.")

    return prices