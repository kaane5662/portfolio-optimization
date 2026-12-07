
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR

from get_prices import get_ticker_prices
from macro_data import prepare_macro_var_data


def vector_autoregression(
    data: pd.DataFrame,
    max_lags: int = 6,
    forecast_steps: int = 3,
    criterion: str = "aic",
    plot: bool = True,
) -> dict:
    """
    Fit a VAR model to multiple time series and forecast future values.

    Args:
        data: DataFrame of stationary time series, e.g. ETF returns
              and macroeconomic changes, indexed by date.
        max_lags: Maximum lag order to test.
        forecast_steps: Number of periods to forecast.
        criterion: "aic", "bic", "hqic", or "fpe".
        plot: Whether to plot forecasts and 95% forecast intervals.

    Returns:
        Dictionary with fitted model, selected lag, forecasts,
        forecast intervals, and lag-selection results.
    """
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty DataFrame")
    if data.shape[1] < 2:
        raise ValueError("VAR requires at least two time series")
    if max_lags < 1 or forecast_steps < 1:
        raise ValueError("max_lags and forecast_steps must be >= 1")
    if criterion.lower() not in {"aic", "bic", "hqic", "fpe"}:
        raise ValueError("criterion must be aic, bic, hqic, or fpe")

    # Clean and validate input.
    data = data.sort_index().replace([float("inf"), -float("inf")], float("nan"))
    data = data.dropna()

    if data.empty:
        raise ValueError("No complete observations remain after cleaning")

    # VAR requires numeric input.
    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in data.columns):
        raise ValueError("All columns must be numeric")

    # Select a feasible maximum lag based on sample size and variable count.
    n_obs, n_vars = data.shape
    feasible_max = min(max_lags, max(1, (n_obs - 1) // (n_vars + 1)))

    model = VAR(data)
    selection = model.select_order(maxlags=feasible_max)
    selected_lags = getattr(selection, criterion.lower())

    if selected_lags is None:
        selected_lags = 1

    selected_lags = int(selected_lags)

    # Fit model.
    results = model.fit(selected_lags)

    # Forecast future observations.
    if results.k_ar > 0:
        history = data.values[-results.k_ar:]
        forecast_values, lower_values, upper_values = (
            results.forecast_interval(
                y=history,
                steps=forecast_steps,
                alpha=0.05,
            )
        )
    else:
        # VAR(0): forecasts are the model's intercept/mean.
        forecast_values = results.forecast(
            y=data.values[-1:],
            steps=forecast_steps,
        )
        lower_values = upper_values = None

    # Create forecast index.
    if isinstance(data.index, pd.DatetimeIndex):
        freq = pd.infer_freq(data.index)
        if freq:
            forecast_index = pd.date_range(
                start=data.index[-1], periods=forecast_steps + 1,
                freq=freq
            )[1:]
        else:
            # Fallback for regular business-day or monthly data.
            forecast_index = pd.bdate_range(
                start=data.index[-1] + pd.offsets.BDay(1),
                periods=forecast_steps,
            )
    else:
        forecast_index = pd.RangeIndex(
            start=len(data), stop=len(data) + forecast_steps
        )

    forecast = pd.DataFrame(
        forecast_values, index=forecast_index, columns=data.columns
    )

    lower = upper = None
    if lower_values is not None:
        lower = pd.DataFrame(
            lower_values, index=forecast_index, columns=data.columns
        )
        upper = pd.DataFrame(
            upper_values, index=forecast_index, columns=data.columns
        )

    # Plot each series.
    if plot:
        for column in data.columns:
            fig, ax = plt.subplots(figsize=(10, 4))

            recent = data[column].tail(max(30, selected_lags + 5))
            ax.plot(recent.index, recent, label="Historical")

            ax.plot(
                forecast.index, forecast[column],
                marker="o", label="Forecast"
            )

            if lower is not None:
                ax.fill_between(
                    forecast.index,
                    lower[column].to_numpy(),
                    upper[column].to_numpy(),
                    alpha=0.2,
                    label="95% forecast interval",
                )

            ax.set_title(f"VAR Forecast: {column}")
            ax.legend()
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            plt.show()

    return {
        "model": results,
        "selected_lags": selected_lags,
        "lag_selection": selection,
        "forecast": forecast,
        "lower_interval": lower,
        "upper_interval": upper,
    }
if __name__ == "__main__":
    tickers = ["SPY", "QQQ", "TLT", "GLD"]

    prices = get_ticker_prices(
    tickers,
    start="2020-01-01",
    )

    comb = prepare_macro_var_data(prices)
    vector_autoregression(comb, max_lags=5, plot=True)
