# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

from features.engineer  import (build_features, build_targets,
                                 get_feature_columns, clean_sentinels)
from models.train       import (train_mimo, predict_mimo,
                                 HORIZON_CONFIG, DEFAULT_PARAMS)
from evaluation.metrics import print_results_table

HORIZONS = [96, 192, 336, 720]


def build_features_no_interactions(df: pd.DataFrame,
                                    drop_na: bool = True) -> pd.DataFrame:

    from features.engineer import (add_lag_features, add_rolling_features,
                                    add_time_features)
    df = clean_sentinels(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_time_features(df)
    # add_interaction_features deliberately skipped
    if drop_na:
        df = df.dropna()
    return df


def run_experiment1(
    train: pd.DataFrame,
    val: pd.DataFrame,
    best_params: dict[int, dict],
) -> pd.DataFrame:

    print("\n" + "=" * 60)
    print("  EXPERIMENT 1 - Remove cross-variable interaction features")
    print("  Removing: T_times_rh, VPdef_ratio, T_times_SWDR")
    print("  All other settings identical to baseline")
    print("=" * 60)

    results = {}

    for h in HORIZONS:
        params = best_params.get(h) or {
            **DEFAULT_PARAMS,
            "n_estimators": HORIZON_CONFIG[h]["n_estimators"],
        }

        # Build features without interactions
        train_feat    = build_features_no_interactions(train, drop_na=True)
        val_feat      = build_features_no_interactions(val,   drop_na=True)
        train_targets = build_targets(train_feat, h)
        val_targets   = build_targets(val_feat,   h)

        feat_cols   = get_feature_columns(train_feat)
        target_cols = [c for c in train_targets.columns
                       if c.startswith("target_h")]

        def align(feat_df, tgt_df):
            combined = pd.concat(
                [feat_df[feat_cols], tgt_df[target_cols]], axis=1
            ).dropna()
            return combined[feat_cols].values, combined[target_cols].values

        X_train, Y_train = align(train_feat, train_targets)
        X_val,   Y_val   = align(val_feat,   val_targets)

        print(f"\n  H={h}: {X_train.shape[1]} features "
              f"(baseline=166, removed=3) | "
              f"{X_train.shape[0]:,} samples …", flush=True)

        model  = train_mimo(X_train, Y_train, params=params, stride=1)
        Y_pred = predict_mimo(model, X_val, horizon=h, stride=1)

        n    = min(Y_val.shape[0], Y_pred.shape[0])
        mae  = float(np.mean(np.abs(Y_val[:n] - Y_pred[:n])))
        mse  = float(np.mean((Y_val[:n] - Y_pred[:n]) ** 2))
        rmse = float(np.sqrt(mse))

        results[h] = {
            "horizon": h,
            "mae":     round(mae,  4),
            "mse":     round(mse,  4),
            "rmse":    round(rmse, 4),
        }
        print(f"  H={h}   MAE={mae:.4f}")

    df = pd.DataFrame(results.values())
    labels = {96: "Short-term", 192: "Medium-term",
              336: "Long-term",  720: "Very long-term"}
    df["label"] = df["horizon"].map(labels)
    print_results_table(df, title="Experiment 1 - No interaction features")
    return df
