# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import pandas as pd
import numpy as np


def compute_target_correlations(
    df: pd.DataFrame,
    target: str = "T (degC)",
) -> pd.Series:

    # Compute Pearson correlation of every numeric column with the target. 
    # Returns a Series sorted by absolute correlation (descending), with the target itself removed.

    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()[target].drop(target)
    return corr.sort_values(key=abs, ascending=False)


def tier_correlations(corr: pd.Series) -> pd.DataFrame:
    
    def _tier(r):
        a = abs(r)
        if a >= 0.75:
            return "strong"
        elif a >= 0.25:
            return "moderate"
        return "weak"

    df = pd.DataFrame({"r": corr, "tier": corr.map(_tier)})
    return df


def compute_acf(series: pd.Series, max_lag: int = 288) -> list[float]:

    return [series.autocorr(lag=k) for k in range(1, max_lag + 1)]


def summarise_acf(acf_vals: list[float]) -> dict:
    # Return ACF at key lag checkpoints for quick inspection
    checkpoints = {1: "10 min", 6: "1 hour", 12: "2 hours",
                   24: "4 hours", 72: "12 hours",
                   144: "1 day", 288: "2 days"}
    return {
        f"lag_{lag} ({label})": round(acf_vals[lag - 1], 4)
        for lag, label in checkpoints.items()
        if lag <= len(acf_vals)
    }
