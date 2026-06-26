# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import pandas as pd
import numpy as np


def diurnal_profile(
    df: pd.DataFrame,
    target: str = "T (degC)",
) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["date"].dt.hour
    return df.groupby("hour")[target].agg(["mean", "std"])


def monthly_profile(
    df: pd.DataFrame,
    target: str = "T (degC)",
) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.month
    return df.groupby("month")[target].agg(["mean", "std"])


def diurnal_swing(diurnal: pd.DataFrame) -> float:
    # Return the peak-to-trough temperature range across hours.
    return round(diurnal["mean"].max() - diurnal["mean"].min(), 2)


def annual_swing(monthly: pd.DataFrame) -> float:
    # Return the peak-to-trough temperature range across months.
    return round(monthly["mean"].max() - monthly["mean"].min(), 2)


def peak_hour(diurnal: pd.DataFrame) -> int:
    # Return the hour of day with the highest mean temperature.
    return int(diurnal["mean"].idxmax())


def trough_hour(diurnal: pd.DataFrame) -> int:
    # Return the hour of day with the lowest mean temperature.
    return int(diurnal["mean"].idxmin())
