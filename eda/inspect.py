# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import pandas as pd
import numpy as np


def check_shape(df: pd.DataFrame, name: str = "df") -> dict:
    # Return row count, column count, and date range
    info = {
        "name":       name,
        "rows":       len(df),
        "cols":       df.shape[1],
    }
    if "date" in df.columns:
        info["date_start"] = str(df["date"].iloc[0])
        info["date_end"]   = str(df["date"].iloc[-1])
    return info


def check_nulls(df: pd.DataFrame) -> pd.Series:
    # Return null counts per column (only columns that have nulls)
    nulls = df.isnull().sum()
    return nulls[nulls > 0]


def check_sentinels(df: pd.DataFrame, sentinel: float = -9999.0) -> pd.DataFrame:
    
    # Find all columns containing sentinel values.
    numeric = df.select_dtypes(include="number")
    rows = []
    for col in numeric.columns:
        count = (numeric[col] == sentinel).sum()
        if count > 0:
            rows.append({
                "variable":    col,
                "count":       count,
                "pct_of_rows": round(count / len(df) * 100, 3),
            })
    return pd.DataFrame(rows)


def check_time_gaps(df: pd.DataFrame, expected: str = "10min") -> pd.DataFrame:
    
    # Find gaps in the time series that differ from the expected frequency.
    if "date" not in df.columns:
        raise ValueError("DataFrame must have a 'date' column.")
    gaps = df["date"].diff().dropna()
    expected_td = pd.Timedelta(expected)
    irregular = gaps[gaps != expected_td]
    return irregular.value_counts().rename_axis("gap_size").reset_index(name="count")


def check_outliers(df: pd.DataFrame, sigma: float = 4.0) -> pd.DataFrame:
  
    # Count extreme outliers per numeric column.
    numeric = df.select_dtypes(include="number")
    rows = []
    for col in numeric.columns:
        clean = numeric[col][numeric[col] != -9999]
        outliers = ((clean - clean.mean()).abs() > sigma * clean.std()).sum()
        if outliers > 0:
            rows.append({"variable": col, f"outliers_>{sigma}σ": outliers})
    return pd.DataFrame(rows)


def describe_target(df: pd.DataFrame, target: str = "T (degC)") -> dict:
    # Return key descriptive statistics for the target column.
    col = df[target]
    return {
        "mean":  round(col.mean(), 3),
        "std":   round(col.std(),  3),
        "min":   round(col.min(),  3),
        "max":   round(col.max(),  3),
        "range": round(col.max() - col.min(), 3),
    }
