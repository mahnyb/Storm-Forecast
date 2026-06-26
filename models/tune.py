# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import numpy as np
import pandas as pd
import json
from pathlib import Path

from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit

from features.engineer import build_features, build_targets, get_feature_columns


# Search space 
# max_depth starts at 4 
# n_estimators starts at 300

PARAM_DISTRIBUTIONS = {
    "estimator__n_estimators":     [300, 500, 700],
    "estimator__max_depth":        [4, 5, 6, 8],
    "estimator__learning_rate":    [0.01, 0.03, 0.05, 0.1],
    "estimator__subsample":        [0.6, 0.7, 0.8, 0.9],
    "estimator__colsample_bytree": [0.6, 0.7, 0.8, 0.9],
}

SEARCH_N_SAMPLES   = 20_000
SEARCH_N_KEYPOINTS = 8


def _keypoint_indices(horizon: int, n_keypoints: int) -> list[int]:
    # Pick n_keypoints evenly spaced output indices across the horizon.
    step = horizon // n_keypoints
    return [step * i + step - 1 for i in range(n_keypoints)]


def tune_horizon(
    train: pd.DataFrame,
    val: pd.DataFrame,
    horizon: int,
    n_iter: int = 20,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    
    from models.train import HORIZON_CONFIG
    stride = HORIZON_CONFIG.get(horizon, {}).get("stride", 1)

    # Build features
    print(f"    Building features …")
    train_feat    = build_features(train, drop_na=True)
    val_feat      = build_features(val,   drop_na=True)
    train_targets = build_targets(train_feat, horizon)
    val_targets   = build_targets(val_feat,   horizon)

    feat_cols   = get_feature_columns(train_feat)
    target_cols = [c for c in train_targets.columns if c.startswith("target_h")]

    def align(feat_df, tgt_df):
        combined = pd.concat(
            [feat_df[feat_cols], tgt_df[target_cols]], axis=1
        ).dropna()
        return combined[feat_cols].values, combined[target_cols].values

    X_train_full, Y_train_full = align(train_feat, train_targets)
    X_val,        Y_val        = align(val_feat,   val_targets)

    # Subsample training rows
    rng = np.random.RandomState(random_state)
    n   = min(SEARCH_N_SAMPLES, len(X_train_full))
    idx = rng.choice(len(X_train_full), size=n, replace=False)
    X_train = X_train_full[idx]
    Y_train = Y_train_full[idx]

    # Select proxy output keypoints
    kp_idx        = _keypoint_indices(horizon, SEARCH_N_KEYPOINTS)
    Y_train_proxy = Y_train[:, kp_idx]
    Y_val_proxy   = Y_val[:,   kp_idx]

    print(f"    Training subset  : {n:,} / {len(X_train_full):,} rows")
    print(f"    Val rows         : {len(X_val):,}")
    print(f"    Proxy outputs    : {SEARCH_N_KEYPOINTS} keypoints "
          f"(steps {[k+1 for k in kp_idx]})")
    print(f"    Trials           : {n_iter}")
    print(f"    Search space     : depth 4-8, trees 300-700, lr 0.01-0.10")

    # Stack for PredefinedSplit 
    X_all = np.vstack([X_train, X_val])
    Y_all = np.vstack([Y_train_proxy, Y_val_proxy])
    ps    = PredefinedSplit(np.array([-1] * len(X_train) + [0] * len(X_val)))

    # Search 
    base   = XGBRegressor(random_state=random_state, n_jobs=-1, tree_method="hist")
    model  = MultiOutputRegressor(base, n_jobs=1)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=ps,
        scoring="neg_mean_absolute_error",
        refit=False,
        random_state=random_state,
        n_jobs=1,
        verbose=1,
    )

    print(f"\n    Searching …")
    search.fit(X_all, Y_all)

    # Build tuning log
    results    = pd.DataFrame(search.cv_results_)
    param_cols = [c for c in results.columns if c.startswith("param_")]
    log = (
        results[param_cols + ["mean_test_score", "rank_test_score"]]
        .rename(columns={
            "mean_test_score": "neg_mae",
            "rank_test_score": "rank",
        })
        .sort_values("rank")
        .reset_index(drop=True)
    )
    log["mae"] = (-log["neg_mae"]).round(4)

    # Extract best params 
    best_raw    = search.best_params_
    best_params = {
        k.replace("estimator__", ""): v
        for k, v in best_raw.items()
    }
    best_params.update({
        "random_state": random_state,
        "n_jobs":       -1,
        "tree_method":  "hist",
    })

    print(f"\n    Best proxy MAE : {log['mae'].min():.4f}")
    print(f"    Best params    : {best_params}")
    return best_params, log


def tune_all_horizons(
    train: pd.DataFrame,
    val: pd.DataFrame,
    horizons: list[int],
    n_iter: int = 20,
    log_dir: str | Path = "outputs",
) -> dict[int, dict]:
    # Tune all given horizons and save logs.
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    all_best = {}

    for h in horizons:
        print(f"\n  Tuning H={h} …")
        best, log = tune_horizon(train, val, horizon=h, n_iter=n_iter)
        all_best[h] = best
        log_path = log_dir / f"tuning_log_h{h}.csv"
        log.to_csv(log_path, index=False)
        print(f"  Log saved -> {log_path}")

    params_path = log_dir / "best_params.json"
    with open(params_path, "w") as f:
        json.dump({str(h): p for h, p in all_best.items()}, f, indent=2)
    print(f"\n  Best params saved -> {params_path}")
    return all_best