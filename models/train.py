# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor

from features.engineer import (
    build_features, build_targets, get_feature_columns,
    LOOKBACK_L, TARGET
)


DEFAULT_PARAMS = {
    "n_estimators":    300,
    "max_depth":       4,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "colsample_bytree": 0.8,
    "random_state":    42,
    "n_jobs":          -1,
    "tree_method":     "hist",
}

# All horizons use stride=1 
HORIZON_CONFIG = {
    96:  {"strategy": "mimo", "stride": 1, "n_estimators": 300},
    192: {"strategy": "mimo", "stride": 1, "n_estimators": 300},
    336: {"strategy": "mimo", "stride": 1, "n_estimators": 300},
    720: {"strategy": "mimo", "stride": 1, "n_estimators": 300},
}


def prepare_training_data(
    train: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # Build feature matrix X and MIMO target matrix Y 
    df_feat    = build_features(train, drop_na=True)
    df_targets = build_targets(df_feat, horizon)

    feat_cols   = get_feature_columns(df_feat)
    target_cols = [c for c in df_targets.columns if c.startswith("target_h")]

    combined = pd.concat(
        [df_feat[feat_cols], df_targets[target_cols]], axis=1
    ).dropna()

    X = combined[feat_cols].values
    Y = combined[target_cols].values
    return X, Y, feat_cols


def train_mimo(
    X: np.ndarray,
    Y: np.ndarray,
    params: dict,
    stride: int = 1,
) -> MultiOutputRegressor:

    # Train MIMO model.
    # stride=1 : exact MIMO: one model per future step, no interpolation.
    # stride=k : strided MIMO: one model per k-th step, interpolate between. Only used in ablation study to compare vs stride=1.
  
    Y_strided = Y[:, ::stride]
    base  = XGBRegressor(**params)
    model = MultiOutputRegressor(base, n_jobs=-1)
    model.fit(X, Y_strided)
    return model


def predict_mimo(
    model: MultiOutputRegressor,
    X: np.ndarray,
    horizon: int,
    stride: int,
) -> np.ndarray:

    # Predict the full H-step sequence.
    # stride=1: returns predictions directly, no interpolation.
    # stride>1: predicts at keypoints, interpolates between them, extrapolates after last keypoint using linear trend.

    Y_sparse = model.predict(X)

    if stride == 1:
        return Y_sparse

    n_samples = Y_sparse.shape[0]
    Y_full    = np.zeros((n_samples, horizon))
    keypoints = list(range(0, horizon, stride))

    # Place keypoint predictions
    for i, idx in enumerate(keypoints):
        if idx < horizon:
            Y_full[:, idx] = Y_sparse[:, i]

    # Interpolate between keypoints
    for i in range(len(keypoints) - 1):
        s = keypoints[i]
        e = min(keypoints[i + 1], horizon - 1)
        for j in range(s + 1, e):
            t = (j - s) / (e - s)
            Y_full[:, j] = (1 - t) * Y_full[:, s] + t * Y_full[:, e]

    # Extrapolate tail after last keypoint
    last = keypoints[-1]
    if last < horizon - 1:
        if len(keypoints) >= 2:
            second_last = keypoints[-2]
            gap   = last - second_last
            trend = (Y_full[:, last] - Y_full[:, second_last]) / gap
            for j in range(last + 1, horizon):
                Y_full[:, j] = Y_full[:, last] + trend * (j - last)
        else:
            Y_full[:, last + 1:] = Y_full[:, last:last + 1]

    return Y_full


def save_model(obj, path: str | Path, strategy: str = "mimo", stride: int = 1) -> None:
    # Save model bundle with metadata.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": obj, "strategy": strategy, "stride": stride}, path)
    print(f"  Saved -> {path}")


def load_model(path: str | Path) -> dict:
    # Load model bundle. Returns dict with model, strategy, stride 
    data = joblib.load(path)
    if isinstance(data, dict):
        return data
    return {"model": data, "strategy": "mimo", "stride": 1}


def predict_full(bundle: dict, X: np.ndarray, horizon: int) -> np.ndarray:
    # Dispatch prediction using bundle metadata 
    return predict_mimo(bundle["model"], X, horizon, bundle["stride"])