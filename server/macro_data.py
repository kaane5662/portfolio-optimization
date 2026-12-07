import os
import pandas as pd
import yfinance as yf
from fredapi import Fred


def get_macro_data(
    start: str = "2010-01-01",
) -> pd.DataFrame:
    fred = Fred(api_key='')

    series = {
        "CPI": "CPIAUCSL",
        "UNEMPLOYMENT": "UNRATE",
        "FED_RATE": "FEDFUNDS",
        "10Y_YIELD": "GS10",
        "INDUSTRIAL_PRODUCTION": "INDPRO",
    }

    data = {}

    for name, series_id in series.items():
        data[name] = fred.get_series(
            series_id,
            observation_start=start,
        )

    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()

def prepare_macro_var_data(
    prices: pd.DataFrame,
    start: str = "2010-01-01",
) -> pd.DataFrame:
    macro = get_macro_data(start)

    



    # Convert ETF prices to monthly end-of-period prices.
    monthly_prices = prices.resample("ME").last()
    monthly_returns = monthly_prices.pct_change(fill_method=None)

    # Convert macro data to month-end observations.
    macro_monthly = macro.resample("ME").last()

    # Use changes for macro variables to improve stationarity.
    macro_changes = macro_monthly.copy()
    macro_changes["CPI"] = macro_monthly["CPI"].pct_change()
    macro_changes["INDUSTRIAL_PRODUCTION"] = (
        macro_monthly["INDUSTRIAL_PRODUCTION"].pct_change()
    )

    # Combine all series at monthly frequency.
    combined = pd.concat(
        [monthly_returns, macro_changes],
        axis=1,
    ).dropna()

    return combined