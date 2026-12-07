import pandas as pd
import matplotlib.pyplot as plt

from get_prices import get_ticker_prices


def moving_average(
    prices: pd.Series | pd.DataFrame,
    window: int = 20,
    method: str = "simple",
    input_type: str = "prices",
    plot: bool = True,
) -> pd.Series | pd.DataFrame:
    """
    Calculate and optionally plot a simple or exponential moving average.

    Args:
        prices: Price history as a Series or DataFrame.
        window: Number of periods in the moving average.
        method: "simple" or "exponential".
        input_type: "prices" or "returns".
        plot: Whether to plot the original data and moving average.

    Returns:
        Moving average as a Series or DataFrame.
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer")

    if method not in {"simple", "exponential"}:
        raise ValueError("method must be 'simple' or 'exponential'")

    if input_type == "prices":
        data = prices
    elif input_type == "returns":
        data = prices.pct_change(fill_method=None)
    else:
        raise ValueError("input_type must be 'prices' or 'returns'")

    if method == "simple":
        ma = data.rolling(window=window).mean()
        label = f"{window}-Period SMA"
    else:
        ma = data.ewm(span=window, adjust=False, min_periods=window).mean()
        label = f"{window}-Period EMA"

    if plot:
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot original data first, preserving each ticker's assigned color.
        original_lines = {}

        for column in data.columns if isinstance(data, pd.DataFrame) else [data.name or "Series"]:
            series = data[column] if isinstance(data, pd.DataFrame) else data
            line, = ax.plot(
                series.index,
                series.values,
                alpha=0.35,
                linewidth=1.2,
                label=f"{column} Original",
            )
            original_lines[column] = line.get_color()

        # Overlay the moving average in the same color, more opaque.
        for column in ma.columns if isinstance(ma, pd.DataFrame) else [ma.name or "Series"]:
            series = ma[column] if isinstance(ma, pd.DataFrame) else ma
            ax.plot(
                series.index,
                series.values,
                color=original_lines[column],
                alpha=1.0,
                linewidth=2.2,
                label=f"{column} {label}",
            )

        ax.set_title(f"{label} — {input_type.title()}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price" if input_type == "prices" else "Return")
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        plt.show()

    return ma

def backtest_buy_sell(
    prices: pd.DataFrame,
    ma:pd.DataFrame,
    window: int = 20,
    method: str = "simple",
    threshold: float = 0.02,
    plot: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Backtest long-only buy/sell signals for each ticker.

    Buy conditions:
      1. MA is rising and price is at least `threshold` above MA.
      2. Price crosses above MA after being below it, while MA
         was falling or flat in the previous period.

    Sell condition:
      Price falls at least `threshold` below MA while MA is falling.

    Args:
        prices: DataFrame of ticker prices, indexed by date.
        window: Moving-average window.
        method: "simple" or "exponential".
        threshold: Percentage threshold; 0.02 means 2%.
        plot: Plot prices, moving averages, and signals.

    Returns:
        signals: DataFrame of signals per ticker (1 = buy, -1 = sell, 0 = hold).
        positions: DataFrame of position status per ticker (1 = invested, 0 = cash).
    """
    if prices.empty:
        raise ValueError("prices cannot be empty")
    if not 0 <= threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if method not in {"simple", "exponential"}:
        raise ValueError("method must be 'simple' or 'exponential'")

    

    signals = pd.DataFrame(0, index=prices.index, columns=prices.columns)
    positions = pd.DataFrame(0, index=prices.index, columns=prices.columns)

    for ticker in prices.columns:
        price = prices[ticker]
        avg = ma[ticker]

        # Moving-average direction.
        # Moving average is increasing
        ma_rising = avg > avg.shift(1)

        # Previous price was below (or at) MA; current price breaks above it
        price_crosses_above = (
            (price.shift(1) <= avg.shift(1))
            & (price > avg)
        )
        
        previous_below = price.shift(1) < avg.shift(1)

        touching_ma = price >= avg * (1 - threshold)

        price_turning_down = price < price.shift(1)
        
        bounce_sell = (
            previous_below
            & touching_ma
            & price_turning_down
        )
        # Price was above the MA
        previous_above = price.shift(1) > avg.shift(1)

        # Price comes down to the MA (within the threshold)
        touches_ma = price <= avg * (1 + threshold)

        # Price starts moving back up
        price_turning_up = price > price.shift(1)

        # Buy on the bounce
        bounce_buy = (
            previous_above
            & touches_ma
            & price_turning_up
        )
        trend_buy = ma_rising & price_crosses_above

        # Sell when price drops sufficiently below a falling MA.
        trend_sell = bounce_sell

        holding = False

        for i in range(len(prices)):
            if pd.isna(avg.iloc[i]) or pd.isna(avg.shift(1).iloc[i]):
                continue

            if not holding:
                if bool(trend_buy.iloc[i]) or bool(bounce_buy.iloc[i]):
                    signals.iloc[i, signals.columns.get_loc(ticker)] = 1
                    holding = True
            else:
                if bool(trend_sell.iloc[i]):
                    signals.iloc[i, signals.columns.get_loc(ticker)] = -1
                    holding = False

            positions.iloc[i, positions.columns.get_loc(ticker)] = int(holding)

    if plot:
        for ticker in prices.columns:
            fig, ax = plt.subplots(figsize=(12, 6))

            color = ax.plot(
                prices.index, prices[ticker],
                alpha=0.4, linewidth=1.2, label=f"{ticker} Price"
            )[0].get_color()

            ax.plot(
                ma.index, ma[ticker],
                color=color, alpha=1.0, linewidth=2,
                label=f"{window}-period {method.upper()}",
            )

            buy_dates = signals.index[signals[ticker] == 1]
            sell_dates = signals.index[signals[ticker] == -1]

            ax.scatter(
                buy_dates, prices.loc[buy_dates, ticker],
                marker="^", color="green", s=80, label="Buy", zorder=3,
            )
            ax.scatter(
                sell_dates, prices.loc[sell_dates, ticker],
                marker="v", color="red", s=80, label="Sell", zorder=3,
            )

            ax.set_title(f"{ticker}: Buy/Sell Backtest Signals")
            ax.set_xlabel("Date")
            ax.set_ylabel("Adjusted price")
            ax.legend()
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            plt.show()

tickers = ["SPY", "QQQ", "TLT", "GLD"]

prices = get_ticker_prices(
    tickers,
    start="2020-01-01",
)


sma = moving_average(prices, window=90, method="exponential", plot=False)
signals, positions = backtest_buy_sell(
    prices,
    sma,
    window=20,
    method="exponential",
    threshold=0.02,  # 2%
    plot=True,
)


