# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import pandas as pd
import numpy as np


# Design constants 
LOOKBACK_L = 720   # rows of history fed to predict.py (= longest H)

# Lags applied to T (degC) 
T_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 144, 288, 336, 480, 576]

# Lags applied to high-correlation predictors
OTHER_LAGS = {
    "Tpot (K)":     [1, 6, 24, 144, 288],   # r=0.996
    "rho (g/m**3)": [1, 6, 24, 144, 288],   # r=-0.958
    "Tdew (degC)":  [1, 6, 24, 144, 288],   # r=0.791
    "rh (%)":       [1, 6, 24, 144, 288],   # r=-0.461
    "VPmax (mbar)": [1, 6, 24, 144],        # r=0.967
}

# Rolling windows (10-min steps) - 1h to 1 day
# Kept at max 144, larger windows (288, 576) cause too many dropped training rows due to NaN propagation and hurt rather than help
ROLL_WINDOWS = [6, 12, 24, 48, 144]

# Variables that get rolling statistics
ROLL_VARS = ["T (degC)", "Tpot (K)", "rho (g/m**3)", "Tdew (degC)", "rh (%)"]

# Target column
TARGET = "T (degC)"


# Sentinel cleaning 

def clean_sentinels(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df.loc[df["wv (m/s)"] == -9999, "wv (m/s)"] = 0.0
    par_cols = [c for c in df.columns if "max" in c and "PAR" in c]
    for c in par_cols:
        df.loc[df[c] == -9999, c] = 0.0
    df.loc[df["OT"] == -9999, "OT"] = np.nan
    return df


# Feature group functions

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:

    new_cols = {}

    # T lags
    for lag in T_LAGS:
        new_cols[f"T_lag_{lag}"] = df[TARGET].shift(lag)

    # Predictor lags
    for col, lags in OTHER_LAGS.items():
        if col not in df.columns:
            continue
        safe = col.split(" ")[0].replace("(", "").replace(")", "")
        for lag in lags:
            new_cols[f"{safe}_lag_{lag}"] = df[col].shift(lag)

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:

    new_cols = {}
    for col in ROLL_VARS:
        if col not in df.columns:
            continue
        safe = col.split(" ")[0].replace("(", "").replace(")", "")
        for w in ROLL_WINDOWS:
            roll = df[col].rolling(window=w, min_periods=1)
            new_cols[f"{safe}_roll_mean_{w}"] = roll.mean()
            new_cols[f"{safe}_roll_std_{w}"]  = roll.std()
            new_cols[f"{safe}_roll_min_{w}"]  = roll.min()
            new_cols[f"{safe}_roll_max_{w}"]  = roll.max()

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "date" not in df.columns:
        raise ValueError("DataFrame must have a 'date' column for time features.")

    hour  = df["date"].dt.hour
    month = df["date"].dt.month
    dow   = df["date"].dt.dayofweek

    df["hour_sin"]      = np.sin(2 * np.pi * hour  / 24)
    df["hour_cos"]      = np.cos(2 * np.pi * hour  / 24)
    df["month_sin"]     = np.sin(2 * np.pi * month / 12)
    df["month_cos"]     = np.cos(2 * np.pi * month / 12)
    df["dayofweek_sin"] = np.sin(2 * np.pi * dow   / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * dow   / 7)
    df["is_daytime"]    = ((hour >= 6) & (hour <= 20)).astype(int)

    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Heat-humidity index proxy
    if "rh (%)" in df.columns:
        df["T_times_rh"] = df[TARGET] * df["rh (%)"]

    # Normalised vapour pressure deficit 
    if "VPmax (mbar)" in df.columns and "VPact (mbar)" in df.columns:
        vp_max = df["VPmax (mbar)"].replace(0, np.nan)
        df["VPdef_ratio"] = (df["VPmax (mbar)"] - df["VPact (mbar)"]) / vp_max # relative
        df["VPdef_ratio"] = df["VPdef_ratio"].fillna(0.0)

    # Solar-temperature interaction (dynamic column match) joint
    swdr_cols = [c for c in df.columns if "SWDR" in c]
    if swdr_cols:
        df["T_times_SWDR"] = df[TARGET] * df[swdr_cols[0]]

    return df


# Main pipeline 

def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    df = clean_sentinels(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_time_features(df)
    df = add_interaction_features(df)

    if drop_na:
        df = df.dropna()

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return feature column names, everything except date, target, and OT.
    Excludes target_h* columns so they never leak into the feature matrix.
    """
    exclude = {"date", TARGET, "OT"}
    return [c for c in df.columns
            if c not in exclude and not c.startswith("target_h")]


def build_targets(df: pd.DataFrame, horizon: int) -> pd.DataFrame:

    target_cols = {
        f"target_h{h}": df[TARGET].shift(-h)
        for h in range(1, horizon + 1)
    }
    return pd.DataFrame(target_cols, index=df.index)