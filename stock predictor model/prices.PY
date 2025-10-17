import os
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


def prepare_data(df, forecast_col, forecast_out, test_size):
    label = df[forecast_col].shift(-forecast_out)
    X = np.array(df[[forecast_col]], dtype=np.float32)
    X = preprocessing.scale(X)
    X_lately = X[-forecast_out:]
    X = X[:-forecast_out]
    label = label.dropna()
    y = np.array(label, dtype=np.float32)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, y, test_size=test_size, random_state=0
    )
    return [X_train, X_test, Y_train, Y_test, X_lately]


try:
    header_cols = pd.read_csv("prices.csv", nrows=0).columns
except Exception as e:
    raise SystemExit(f"Failed to read CSV header: {e}")

header_lower = {c.lower(): c for c in header_cols}

date_key = header_lower.get("date")
ticker_key = header_lower.get("ticker")
symbol_key = header_lower.get("symbol")
close_key = header_lower.get("close")

if close_key is None:
    raise SystemExit("CSV must contain 'close' column (case-insensitive).")

filter_col_key = ticker_key or symbol_key
if filter_col_key is None:
    raise SystemExit("CSV must contain either 'Ticker' or 'symbol' column for filtering.")

usecols = [close_key, filter_col_key]
if date_key is not None:
    usecols.append(date_key)

try:
    df = pd.read_csv(
        "prices.csv",
        usecols=usecols,
        dtype={filter_col_key: "category", close_key: "float32"},
        low_memory=True,
        parse_dates=[date_key] if date_key is not None else False,
    )
except Exception as e:
    raise SystemExit(f"Failed to read required columns from CSV: {e}")


df.columns = df.columns.str.lower()

filter_col = "ticker" if ticker_key is not None else "symbol"


env_target = os.getenv("TARGET_SYMBOL")
env_forecast_out = os.getenv("FORECAST_OUT")

target_symbol = (env_target or "GOOG").strip()
try:
    forecast_out = int(env_forecast_out) if env_forecast_out else 5
except ValueError:
    forecast_out = 5

df_all = df.copy()

def apply_filter(frame: pd.DataFrame, col: str, value: str) -> pd.DataFrame:
    return frame[
        frame[col].astype(str).str.strip().str.upper() == value.strip().upper()
    ]

df = apply_filter(df, filter_col, target_symbol)


if len(df) <= forecast_out:
    counts = (
        df_all[filter_col]
        .astype(str)
        .str.strip()
        .str.upper()
        .value_counts()
    )
   
    fallback_symbol = None
    for symbol_value, count in counts.items():
        if count > forecast_out:
            fallback_symbol = symbol_value
            break
    if fallback_symbol is not None and fallback_symbol != target_symbol.upper():
        df = apply_filter(df_all, filter_col, fallback_symbol)
        target_symbol = fallback_symbol 

if df.empty:
    available_counts = (
        df_all[filter_col].astype(str).str.strip().str.upper().value_counts().head(10)
    )
    raise SystemExit(
        f"No rows found where {filter_col} == '{target_symbol}'. "
        f"Top values in {filter_col}:\n{available_counts}"
    )


if date_key is not None and "date" in df.columns:
    df = df.sort_values("date").reset_index(drop=True)

forecast_col = "close"
test_size = 0.2

if len(df) <= forecast_out:
   
    raise SystemExit(
        f"Not enough rows for forecasting: have {len(df)}, need > {forecast_out}."
    )

X_train, X_test, Y_train, Y_test, X_lately = prepare_data(
    df, forecast_col, forecast_out, test_size
)

learner = LinearRegression()
learner.fit(X_train, Y_train)

score = learner.score(X_test, Y_test)
forecast = learner.predict(X_lately)

response = {
    "test_score": float(score),
    "forecast_set": forecast.tolist(),
}

print(response)

