# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import pandas as pd
import numpy as np
from pathlib import Path


# Sentinel replacement rules:  Maps column name (substring match) -> replacement value.

_SENTINEL_RULES = {
    "wv (m/s)":        0.0,   # single bad row; calm wind is physically valid
    "max. PAR":        0.0,   # night-time solar dropout; true value is 0
    "OT":              np.nan, # negligible correlation (r = approx. -0.03); excluded from features
}


def _replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    # Replace -9999 sentinel values according to _SENTINEL_RULES 
    df = df.copy()
    for col_fragment, replacement in _SENTINEL_RULES.items():
        # Use substring match so encoding differences in column names don't matter
        matched = [c for c in df.columns if col_fragment in c]
        for col in matched:
            mask = df[col] == -9999
            if mask.any():
                df.loc[mask, col] = replacement
    return df


def load_split(path: str | Path, parse_dates: bool = True) -> pd.DataFrame:
 
    df = pd.read_csv(path)

    if parse_dates and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    df = _replace_sentinels(df)
    return df


def load_all(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    data_dir = Path(data_dir)
    train = load_split(data_dir / "train.csv")
    val   = load_split(data_dir / "val.csv")
    test  = load_split(data_dir / "dummy_test.csv")
    return train, val, test
