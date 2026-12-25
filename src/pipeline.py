"""Data preparation, models and metrics for the seven-day temperature forecast.

Every fitted transformation (scalers, climatology, ridge) learns from the training
period only. Splits are chronological and are never shuffled.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

SEED = 42
HORIZON = 7
TARGET = "max_temp"
WEATHER = ["max_temp", "min_temp", "daily_rain", "vp", "radiation",
           "rh_tmax", "rh_tmin", "mslp", "evap_pan"]
FEATURES = WEATHER + ["season_sin", "season_cos"]
TARGET_INDEX = FEATURES.index(TARGET)

SPLITS = {
    "train": ("2010-01-01", "2021-12-31"),
    "validation": ("2022-01-01", "2023-12-31"),
    "development": ("2010-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2026-07-31"),
}

# Each row changes exactly one setting from its family's baseline.
EXPERIMENTS = [
    {"id": "L1", "family": "LSTM", "factor": "Baseline", "window": 30, "units": 64, "layers": 1, "dropout": 0.0},
    {"id": "L2", "family": "LSTM", "factor": "Window length", "window": 60, "units": 64, "layers": 1, "dropout": 0.0},
    {"id": "L3", "family": "LSTM", "factor": "Width", "window": 30, "units": 128, "layers": 1, "dropout": 0.0},
    {"id": "L4", "family": "LSTM", "factor": "Depth", "window": 30, "units": 64, "layers": 2, "dropout": 0.0},
    {"id": "L5", "family": "LSTM", "factor": "Dropout", "window": 30, "units": 64, "layers": 1, "dropout": 0.2},
    {"id": "G1", "family": "GRU", "factor": "Baseline", "window": 30, "units": 64, "layers": 1, "dropout": 0.0},
    {"id": "G2", "family": "GRU", "factor": "Window length", "window": 60, "units": 64, "layers": 1, "dropout": 0.0},
    {"id": "G3", "family": "GRU", "factor": "Width", "window": 30, "units": 128, "layers": 1, "dropout": 0.0},
    {"id": "G4", "family": "GRU", "factor": "Depth", "window": 30, "units": 64, "layers": 2, "dropout": 0.0},
    {"id": "G5", "family": "GRU", "factor": "Dropout", "window": 30, "units": 64, "layers": 1, "dropout": 0.2},
]


def load_weather(path) -> pd.DataFrame:
    """Read the daily file, check it, and add calendar features."""
    df = pd.read_csv(path, parse_dates=["Date"])
    missing = [c for c in ["Date", *WEATHER] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[["Date", *WEATHER]].sort_values("Date").reset_index(drop=True)
    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates found")
    if len(pd.date_range(df["Date"].min(), df["Date"].max())) != len(df):
        raise ValueError("Calendar gaps found; windows would span a discontinuity")
    if df[WEATHER].isna().any().any():
        raise ValueError("Missing values found; this pipeline does not impute")
    doy = df["Date"].dt.dayofyear
    df["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def period(df: pd.DataFrame, name: str) -> pd.DataFrame:
    start, end = SPLITS[name]
    return df[(df["Date"] >= start) & (df["Date"] <= end)].reset_index(drop=True)


def fit_scalers(frame):
    return (MinMaxScaler().fit(frame[FEATURES]), MinMaxScaler().fit(frame[[TARGET]].to_numpy()))


def make_windows(frame, context, window, scaler):
    """Return X [n, window, features], y in degrees [n, 7] and first target dates.

    `context` supplies the days before `frame`, so the first forecast in an
    evaluation period can start on that period's first day without its targets
    ever overlapping the earlier period.
    """
    combined = frame if context is None else pd.concat(
        [context.tail(window), frame], ignore_index=True)
    scaled = scaler.transform(combined[FEATURES]).astype("float32")
    target = combined[TARGET].to_numpy(dtype="float32")
    n = len(combined) - window - HORIZON + 1
    x = np.stack([scaled[i:i + window] for i in range(n)])
    y = np.stack([target[i + window:i + window + HORIZON] for i in range(n)])
    dates = combined["Date"].iloc[window:window + n].reset_index(drop=True)
    return x, y, dates


def build_model(family, window, units, layers, dropout, seed=SEED):
    import tensorflow as tf
    from tensorflow.keras import layers as kl

    tf.keras.utils.set_random_seed(seed)
    cell = {"LSTM": kl.LSTM, "GRU": kl.GRU}[family]
    model = tf.keras.Sequential([kl.Input((window, len(FEATURES)))])
    for i in range(layers):
        model.add(cell(units, return_sequences=i < layers - 1))
        if dropout:
            model.add(kl.Dropout(dropout))
    model.add(kl.Dense(HORIZON))
    model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss="mse")
    return model


def persistence(x, target_scaler):
    """Every future day equals the last observed day."""
    last = target_scaler.inverse_transform(x[:, -1, [TARGET_INDEX]])
    return np.repeat(last, HORIZON, axis=1)


def climatology(train, dates, half_width=7):
    """Mean of the training years within +/- 7 calendar days of each target day."""
    doy = train["Date"].dt.dayofyear.to_numpy()
    temps = train[TARGET].to_numpy()
    table = np.empty(367)
    for d in range(1, 367):
        gap = np.abs(doy - d)
        table[d] = temps[np.minimum(gap, 366 - gap) <= half_width].mean()
    return np.stack([table[(dates + pd.Timedelta(days=h)).dt.dayofyear.to_numpy()]
                     for h in range(HORIZON)], axis=1)


def ridge_forecast(x_fit, y_fit, x_eval, alpha=10.0):
    model = Ridge(alpha=alpha).fit(x_fit.reshape(len(x_fit), -1), y_fit)
    return model.predict(x_eval.reshape(len(x_eval), -1))


def score(actual, predicted) -> dict:
    return {
        "MAE": float(mean_absolute_error(actual.ravel(), predicted.ravel())),
        "RMSE": float(np.sqrt(mean_squared_error(actual.ravel(), predicted.ravel()))),
        "R2": float(r2_score(actual.ravel(), predicted.ravel())),
        "bias": float(np.mean(predicted - actual)),
    }


def select_configuration(table, overall_tolerance=0.05, day7_tolerance=0.02) -> str:
    """Near-ties on overall MAE, then on day-7 MAE, then fewest parameters."""
    tied = table[table["val_MAE"] <= table["val_MAE"].min() + overall_tolerance]
    tied = tied[tied["day7_MAE"] <= tied["day7_MAE"].min() + day7_tolerance]
    return str(tied.sort_values(["parameters", "val_MAE"]).iloc[0]["id"])


def block_bootstrap_mae(actual, predicted, block=30, iterations=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(actual)
    errors = np.abs(predicted - actual).mean(axis=1)
    draws = []
    for _ in range(iterations):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        draws.append(errors[idx].mean())
    return tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))


def synthetic_weather(start="2010-01-01", end="2026-07-31", seed=0) -> pd.DataFrame:
    """Made-up data with a seasonal cycle, for tests and smoke runs only."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    n = len(dates)
    season = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 15) / 365.25)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 2.5)
    tmax = 20 + 9 * season + noise
    return pd.DataFrame({
        "Date": dates, "max_temp": tmax.round(1),
        "min_temp": (tmax - 13 + rng.normal(0, 2, n)).round(1),
        "daily_rain": np.where(rng.random(n) < 0.3, rng.gamma(1, 6, n), 0).round(1),
        "vp": (10 + 4 * season + rng.normal(0, 1.5, n)).clip(3).round(1),
        "radiation": (17 + 9 * season + rng.normal(0, 3, n)).clip(1).round(1),
        "rh_tmax": (45 - 12 * season + rng.normal(0, 8, n)).clip(8, 100).round(1),
        "rh_tmin": (92 + rng.normal(0, 6, n)).clip(30, 100).round(1),
        "mslp": (1017 + rng.normal(0, 6, n)).round(1),
        "evap_pan": (4.5 + 3.5 * season + rng.normal(0, 1, n)).clip(0.1).round(1),
    })
