"""Data loading and preprocessing module for portfolio optimization.

Pure functional implementations for fetching, cleaning, caching, and
transforming historical price and return series.
"""

from __future__ import annotations

import os
import json
import logging
from datetime import datetime, timedelta
from typing import TypedDict, Sequence, Optional
import pandas as pd
import numpy as np
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class PriceDataset(TypedDict):
    prices: pd.DataFrame
    returns: pd.DataFrame
    tickers: list[str]
    start_date: str
    end_date: str


def get_sp500_tickers(limit: int = 500) -> list[str]:
    """Retrieve top S&P 500 tickers, falling back to a curated top liquid universe

    if remote fetching fails.
    """
    tickers: list[str] = []
    try:
        import requests
        import io
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            tables = pd.read_html(io.StringIO(resp.text))
            sp500_table = tables[0]
            tickers = sp500_table["Symbol"].str.replace(".", "-", regex=False).tolist()
    except Exception as exc:
        logging.warning("Failed to fetch S&P 500 from Wikipedia: %s. Using curated universe.", exc)

    if not tickers:
        # High liquidity fallback universe across all 11 GICS sectors
        tickers = [
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V",
            "UNH", "XOM", "PG", "MA", "AVGO", "HD", "CVX", "MRK", "ABBV", "COST",
            "PEP", "KO", "ADBE", "WMT", "MCD", "CSCO", "CRM", "BAC", "PFE", "ACN",
            "TMO", "NFLX", "LIN", "AMD", "ABT", "DIS", "ORCL", "INTC", "TXN", "CMCSA",
            "WFC", "VZ", "COP", "PM", "NEE", "QCOM", "DHR", "BMY", "NKE", "HON",
            "UNP", "AMGN", "IBM", "LOW", "SPGI", "RTX", "BA", "GE", "INTU", "CAT",
            "AMAT", "DE", "NOW", "GS", "MS", "ELV", "SBUX", "PLD", "BLK", "MDLZ",
            "ISRG", "LMT", "TJX", "BKNG", "GILD", "AXP", "ADI", "SYK", "VRTX", "CVS",
            "REGN", "CI", "ZTS", "MMC", "CB", "SCHW", "MO", "EOG", "SLB", "PGR",
            "LRCX", "BDX", "SO", "DUK", "BSX", "C", "ITW", "CL", "EQIX", "WM"
        ]

    # Prioritize market leaders at the front of the list
    priority_order = [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V",
        "UNH", "XOM", "PG", "MA", "AVGO", "HD", "CVX", "MRK", "ABBV", "COST",
        "PEP", "KO", "ADBE", "WMT", "MCD", "CSCO", "CRM", "BAC", "PFE", "ACN",
        "TMO", "NFLX", "LIN", "AMD", "ABT", "DIS", "ORCL", "INTC", "TXN", "CMCSA",
        "WFC", "VZ", "COP", "PM", "NEE", "QCOM", "DHR", "BMY", "NKE", "HON"
    ]

    seen = set()
    cleaned = []
    # Add priority tickers first if in universe
    for t in priority_order:
        t_clean = t.strip().upper().replace(".", "-")
        if t_clean in tickers and t_clean not in seen:
            seen.add(t_clean)
            cleaned.append(t_clean)

    for t in tickers:
        t_clean = t.strip().upper().replace(".", "-")
        if t_clean and t_clean not in seen:
            seen.add(t_clean)
            cleaned.append(t_clean)

    return cleaned[:limit]


def fetch_historical_prices(
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
    cache_path: Optional[str] = "server/cache/prices_cache.csv.gz",
    batch_size: int = 50,
) -> pd.DataFrame:
    """Download historical adjusted close prices with local disk caching.

    Returns a DataFrame indexed by Date with tickers as columns.
    """
    if cache_path and os.path.exists(cache_path):
        logging.info("Loading cached prices from %s", cache_path)
        try:
            cached_df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            matching_cols = [c for c in tickers if c in cached_df.columns]
            if len(matching_cols) >= min(len(tickers), 30) or len(matching_cols) == len(tickers):
                logging.info("Found %d matching tickers in cache.", len(matching_cols))
                return cached_df[matching_cols].dropna(how="all")
        except Exception as exc:
            logging.warning("Could not read cache: %s. Fetching fresh data.", exc)

    logging.info("Downloading historical prices for %d tickers from %s to %s...", len(tickers), start_date, end_date)
    ticker_chunks = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    collected_dfs: list[pd.DataFrame] = []

    for idx, chunk in enumerate(ticker_chunks):
        chunk_str = " ".join(chunk)
        logging.info("Downloading batch %d/%d (%d tickers)...", idx + 1, len(ticker_chunks), len(chunk))
        try:
            data = yf.download(
                tickers=chunk_str,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if not data.empty:
                if "Close" in data.columns:
                    close_df = data["Close"]
                else:
                    close_df = data
                if isinstance(close_df, pd.Series):
                    close_df = close_df.to_frame(name=chunk[0])
                collected_dfs.append(close_df)
        except Exception as exc:
            logging.error("Failed batch %d: %s", idx + 1, exc)

    if not collected_dfs:
        raise RuntimeError("No price data could be downloaded.")

    combined = pd.concat(collected_dfs, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        try:
            combined.to_csv(cache_path, compression="gzip")
            logging.info("Cached %d assets to %s", combined.shape[1], cache_path)
        except Exception as exc:
            logging.warning("Failed to save cache: %s", exc)

    return combined


def clean_price_data(
    prices: pd.DataFrame,
    min_history_pct: float = 0.90,
) -> pd.DataFrame:
    """Clean raw price matrix:

    1. Drop tickers missing more than (1 - min_history_pct) of observations.
    2. Forward-fill remaining small missing patches (e.g. trading halts).
    3. Backward-fill any leading edge.
    4. Drop any remaining NaN rows.
    """
    total_rows = len(prices)
    if total_rows == 0:
        return prices

    valid_threshold = int(total_rows * min_history_pct)
    filtered = prices.dropna(axis=1, thresh=valid_threshold)
    cleaned = filtered.ffill().bfill().dropna()
    logging.info("Cleaned prices: retained %d/%d tickers over %d trading days.", cleaned.shape[1], prices.shape[1], len(cleaned))
    return cleaned


def calculate_returns(
    prices: pd.DataFrame,
    method: str = "log",
) -> pd.DataFrame:
    """Pure transformation of price matrix into return series.

    Supports 'log' and 'simple' returns.
    """
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    elif method == "simple":
        return prices.pct_change().dropna()
    else:
        raise ValueError(f"Unsupported return method: {method}. Use 'log' or 'simple'.")


def load_dataset(
    num_stocks: int = 500,
    lookback_years: int = 3,
    end_date_str: Optional[str] = None,
    cache_dir: str = "server/cache",
) -> PriceDataset:
    """Top-level pipeline function to fetch, clean, and compute returns

    for the top N stocks over the designated lookback period.
    """
    end_dt = datetime.strptime(end_date_str, "%Y-%m-%d") if end_date_str else datetime.now()
    start_dt = end_dt - timedelta(days=int(lookback_years * 365.25))

    start_date = start_dt.strftime("%Y-%m-%d")
    end_date = end_dt.strftime("%Y-%m-%d")

    tickers = get_sp500_tickers(limit=num_stocks)
    cache_file = os.path.join(cache_dir, f"prices_{num_stocks}_{start_date}_{end_date}.csv.gz")

    raw_prices = fetch_historical_prices(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        cache_path=cache_file,
    )
    cleaned_prices = clean_price_data(raw_prices)
    returns = calculate_returns(cleaned_prices, method="simple")

    return {
        "prices": cleaned_prices,
        "returns": returns,
        "tickers": list(cleaned_prices.columns),
        "start_date": start_date,
        "end_date": end_date,
    }
