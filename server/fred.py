import os
import json
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
import requests
from pathlib import Path
from fredapi import Fred
from dotenv import load_dotenv

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

FRED_SERIES = {
    "gdp": "GDPC1",
    "cpi": "CPIAUCSL",
    "core_cpi": "CPILFESL",
    "unemployment": "UNRATE",
    "fed_rate": "FEDFUNDS",
    "treasury_10y": "GS10",
    "treasury_2y": "GS2",
    "industrial_production": "INDPRO",
    "retail_sales": "RSAFS",
    "consumer_sentiment": "UMCSENT",
    "vix": "VIXCLS",
    "money_supply": "M2SL",
    "oil_price": "MCOILWTICO",
    "credit_spread": "BAMLH0A0HYM2"
}

CACHE_DIR = Path("fred_cache")
MODEL_DIR = Path("models")

CACHE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

MARKET_BENCHMARK = "SPY"


# ==========================================
# FETCH HISTORICAL FRED DATA
# ==========================================

def fetch_fred_data(start_date, end_date, refresh=False):

    fred = Fred(
        api_key=os.environ["FRED_API_KEY"]
    )

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if start > end:
        raise ValueError("Invalid date range")

    # Extra history for YoY feature calculations.
    observation_start = (
        start - pd.DateOffset(months=18)
    ).strftime("%Y-%m-%d")

    observation_end = end.strftime("%Y-%m-%d")

    data = {}

    for name, series_id in FRED_SERIES.items():

        cache_path = CACHE_DIR / (
            f"{series_id}_{observation_start}_{observation_end}.csv"
        )

        if cache_path.exists() and not refresh:

            series = pd.read_csv(
                cache_path,
                index_col=0,
                parse_dates=True
            )["value"]

        else:

            print(
                f"Fetching {name}: "
                f"{observation_start} to {observation_end}"
            )

            series = fred.get_series(
                series_id,
                observation_start=observation_start,
                observation_end=observation_end
            )

            series.name = "value"
            series.to_csv(cache_path)

        series = pd.to_numeric(series, errors="coerce")
        series.index = pd.to_datetime(series.index)

        data[name] = series.sort_index()
    # print(data)
    return data


# ==========================================
# POINT-IN-TIME DATA
# ==========================================

def get_as_of_series(series, cutoff):

    cutoff = pd.Timestamp(cutoff)

    return series.loc[
        series.index < cutoff
    ].dropna()


# ==========================================
# FEATURE ENGINEERING HELPERS
# ==========================================

def latest(series):

    if series.empty:
        return np.nan

    return float(series.iloc[-1])


def percentage_change(series, periods=1):

    if len(series) <= periods:
        return np.nan

    previous = series.iloc[-periods - 1]

    if previous == 0:
        return np.nan

    return float(
        (series.iloc[-1] / previous - 1) * 100
    )


def absolute_change(series, periods=1):

    if len(series) <= periods:
        return np.nan

    return float(
        series.iloc[-1] - series.iloc[-periods - 1]
    )


# ==========================================
# CREATE MACROECONOMIC FEATURES
# ==========================================

def create_features(fred_data, cutoff):

    series = {
        name: get_as_of_series(releases, cutoff)
        for name, releases in fred_data.items()
    }

    gdp = series["gdp"]

    gdp_growth = np.nan

    if len(gdp) >= 2 and gdp.iloc[-2] > 0:

        # Annualized quarterly GDP growth.
        gdp_growth = (
            (gdp.iloc[-1] / gdp.iloc[-2]) ** 4 - 1
        ) * 100

    inflation = percentage_change(
        series["cpi"], 12
    )

    fed_rate = latest(series["fed_rate"])

    treasury_10y = latest(series["treasury_10y"])
    treasury_2y = latest(series["treasury_2y"])

    return {
        "gdp_growth": gdp_growth,

        "inflation_yoy": inflation,

        "inflation_mom": percentage_change(
            series["cpi"]
        ),

        "core_inflation_yoy": percentage_change(
            series["core_cpi"], 12
        ),

        "unemployment": latest(
            series["unemployment"]
        ),

        "unemployment_change": absolute_change(
            series["unemployment"]
        ),

        "fed_rate": fed_rate,

        "fed_rate_change": absolute_change(
            series["fed_rate"]
        ),

        "treasury_10y": treasury_10y,

        "treasury_2y": treasury_2y,

        "yield_curve": treasury_10y - treasury_2y,

        "real_rate_proxy": fed_rate - inflation,

        "industrial_growth": percentage_change(
            series["industrial_production"], 12
        ),

        "retail_growth": percentage_change(
            series["retail_sales"], 12
        ),

        "consumer_sentiment": latest(
            series["consumer_sentiment"]
        ),

        "consumer_sentiment_change": absolute_change(
            series["consumer_sentiment"]
        ),

        "vix": latest(series["vix"]),

        "money_supply_growth": percentage_change(
            series["money_supply"], 12
        ),

        "oil_return": percentage_change(
            series["oil_price"]
        ),

        "credit_spread": latest(
            series["credit_spread"]
        )
    }


# ==========================================
# BUILD MONTHLY MACROECONOMIC DATASET
# ==========================================

def build_macro_dataset(
    fred_data,
    start_date,
    end_date
):

    dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="ME"
    )

    records = []

    for date in dates:

        features = create_features(
            fred_data,
            date
        )

        records.append({
            "date": date,
            **features
        })

    return (
        pd.DataFrame(records)
        .set_index("date")
        .replace([np.inf, -np.inf], np.nan)
    )


# ==========================================
# FETCH HISTORICAL MARKET RETURNS
# ==========================================

def fetch_market_returns(start_date, end_date):

    exclusive_end = (
        pd.Timestamp(end_date)
        + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    prices = yf.download(
        MARKET_BENCHMARK,
        start=start_date,
        end=exclusive_end,
        auto_adjust=True,
        progress=False
    )

    if prices.empty:
        raise ValueError("No market prices returned")

    prices = prices["Close"]

    if isinstance(prices, pd.DataFrame):
        prices = prices.squeeze(axis=1)

    # Last adjusted closing price of each month.
    monthly_prices = prices.resample("ME").last()

    # Exclude incomplete months.
    monthly_prices = monthly_prices.loc[
        monthly_prices.index <= pd.Timestamp(end_date)
    ]

    # Cumulative monthly returns.
    monthly_returns = monthly_prices.pct_change(
        fill_method=None
    )

    # Features at month t predict returns
    # from month t to month t+1.
    forward_returns = monthly_returns.shift(-1)

    return forward_returns.rename("target")


# ==========================================
# BUILD TRAINING DATASET
# ==========================================

def build_training_dataset(
    start_date,
    end_date,
    refresh=False
):

    fred_data = fetch_fred_data(
        start_date=start_date,
        end_date=end_date,
        refresh=refresh
    )

    macro = build_macro_dataset(
        fred_data,
        start_date,
        end_date
    )

    returns = fetch_market_returns(
        start_date,
        end_date
    )

    dataset = macro.join(returns)

    # Remove observations without realized
    # forward returns.
    dataset = dataset.dropna(
        subset=["target"]
    )

    # Require at least 80% feature availability.
    dataset = dataset.loc[
        dataset[macro.columns].notna().mean(axis=1)
        >= 0.8
    ]

    dataset = dataset.sort_index()

    dataset.to_csv("fred_training_data.csv")

    return dataset


# ==========================================
# EVALUATION METRICS
# ==========================================

def evaluate(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred

    return {
        "mae": float(
            np.mean(np.abs(errors))
        ),

        "rmse": float(
            np.sqrt(np.mean(errors ** 2))
        ),

        "directional_accuracy": float(
            np.mean(
                np.sign(y_true) == np.sign(y_pred)
            )
        ),

        "r_squared": float(
            1 - np.sum(errors ** 2)
            / np.sum((y_true - y_true.mean()) ** 2)
        ) if np.var(y_true) > 0 else None
    }


# ==========================================
# TRAIN XGBOOST MODEL
# ==========================================

def train_model(dataset):
    print(len(dataset))
    if len(dataset) < 20:
        raise ValueError(
            "Insufficient historical observations"
        )

    feature_columns = [
        column
        for column in dataset.columns
        if column != "target"
    ]

    n = len(dataset)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # Chronological split with a one-row gap
    # to prevent forward-return leakage.
    train = dataset.iloc[:train_end - 1]

    validation = dataset.iloc[
        train_end:val_end - 1
    ]

    test = dataset.iloc[val_end:]

    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Testing rows: {len(test)}")

    dtrain = xgb.DMatrix(
        train[feature_columns],
        label=train["target"]
    )

    dval = xgb.DMatrix(
        validation[feature_columns],
        label=validation["target"]
    )

    dtest = xgb.DMatrix(
        test[feature_columns],
        label=test["target"]
    )

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",

        "max_depth": 2,
        "eta": 0.03,

        "min_child_weight": 10,

        "subsample": 0.8,
        "colsample_bytree": 0.8,

        "reg_lambda": 10,
        "reg_alpha": 0.1,

        "seed": 42
    }

    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=300,

        evals=[
            (dtrain, "train"),
            (dval, "validation")
        ],

        early_stopping_rounds=20,
        verbose_eval=10
    )

    # Retain only the best-performing trees.
    model = model[:model.best_iteration + 1]

    predictions = model.predict(dtest)

    metrics = evaluate(
        test["target"],
        predictions
    )

    # Compare against historical mean returns.
    baseline_predictions = np.full(
        len(test),
        train["target"].mean()
    )

    baseline_metrics = evaluate(
        test["target"],
        baseline_predictions
    )

    print("\nXGBoost metrics:")
    print(json.dumps(metrics, indent=2))

    print("\nHistorical mean baseline:")
    print(json.dumps(baseline_metrics, indent=2))

    # Save out-of-sample predictions.
    results = pd.DataFrame(
        {
            "actual": test["target"],
            "prediction": predictions,
            "baseline": baseline_predictions
        },
        index=test.index
    )

    results.to_csv("fred_test_predictions.csv")

    # Save trained model.
    model.save_model(
        str(MODEL_DIR / "fred_xgboost.json")
    )

    # Save feature ordering for inference.
    with open(
        MODEL_DIR / "fred_features.json", "w"
    ) as file:

        json.dump(feature_columns, file)

    return model, metrics, baseline_metrics


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

def get_feature_importance(model):

    importance = model.get_score(
        importance_type="gain"
    )

    return dict(
        sorted(
            importance.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )


# ==========================================
# PREDICT FORWARD MARKET RETURN
# ==========================================

def predict_market_return(
    as_of_date=None,
    refresh=True
):

    if as_of_date is None:

        as_of_date = (
            pd.Timestamp.today().normalize()
            - pd.offsets.MonthEnd(1)
        )

    as_of_date = pd.Timestamp(as_of_date)

    if not as_of_date.is_month_end:
        raise ValueError(
            "Prediction date must be a month-end"
        )

    fred_data = fetch_fred_data(
        start_date=as_of_date,
        end_date=as_of_date,
        refresh=refresh
    )

    features = create_features(
        fred_data,
        as_of_date
    )

    model = xgb.Booster()

    model.load_model(
        str(MODEL_DIR / "fred_xgboost.json")
    )

    with open(
        MODEL_DIR / "fred_features.json"
    ) as file:

        feature_columns = json.load(file)

    frame = pd.DataFrame([features])

    frame = frame.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if frame[feature_columns].notna().mean(axis=1).iloc[0] < 0.8:

        raise ValueError(
            "Insufficient macroeconomic feature coverage"
        )

    dmatrix = xgb.DMatrix(
        frame[feature_columns]
    )

    prediction = float(
        model.predict(dmatrix)[0]
    )

    return {
        "as_of_date": str(as_of_date.date()),

        "benchmark": MARKET_BENCHMARK,

        "expected_return": prediction,

        "expected_return_pct": round(
            prediction * 100, 4
        ),

        "outlook": (
            "bullish" if prediction > 0
            else "bearish" if prediction < 0
            else "neutral"
        ),

        "horizon": "1 month"
    }


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    start_date = "1994-01-01"

    end_date = (
        pd.Timestamp.today().normalize()
        - pd.offsets.MonthEnd(1)
    ).strftime("%Y-%m-%d")

    # 1. Build historical training dataset.
    dataset = build_training_dataset(
        start_date="2020-01-01",
        end_date="2025-12-31",
        refresh=False
    )

    print("\nTraining dataset:")
    print(dataset.head())

    print(f"\nDataset shape: {dataset.shape}")

    # 2. Train and evaluate XGBoost.
    model, metrics, baseline = train_model(
        dataset
    )

    # 3. Display feature importance.
    importance = get_feature_importance(model)

    print("\nFeature importance:")
    print(json.dumps(importance, indent=2))

    # 4. Forecast next month's market return.
    prediction = predict_market_return(
        as_of_date=end_date,
        refresh=False
    )

    print("\nMarket forecast:")
    print(json.dumps(prediction, indent=2))