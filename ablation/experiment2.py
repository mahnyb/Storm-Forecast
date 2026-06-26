# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from features.engineer  import (build_features, build_targets,
                                 get_feature_columns, clean_sentinels,
                                 TARGET)
from models.train       import (train_mimo, predict_mimo,
                                 HORIZON_CONFIG, DEFAULT_PARAMS)
from evaluation.metrics import print_results_table
from xgboost            import XGBRegressor

HORIZONS = [96, 192, 336, 720]
N_EVAL   = 300   # sampled val rows, same rows used for MIMO and recursive


def _sample_indices(n_available: int, n_sample: int,
                    random_state: int = 42) -> np.ndarray:
    # Return sorted random indices for evaluation sampling
    rng = np.random.RandomState(random_state)
    n   = min(n_sample, n_available)
    return np.sort(rng.choice(n_available, size=n, replace=False))


def evaluate_mimo_on_sample(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: dict,
    horizon: int,
    sample_idx: np.ndarray,
) -> float:
    """
    Evaluate MIMO on the same sampled rows used for recursive.
    Trains a fresh MIMO model (same params) and evaluates on sample_idx.
    """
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

    X_train, Y_train = align(train_feat, train_targets)
    X_val,   Y_val   = align(val_feat,   val_targets)

    model  = train_mimo(X_train, Y_train, params=params, stride=1)
    Y_pred = predict_mimo(model, X_val, horizon=horizon, stride=1)

    # Evaluate only on the shared sample rows
    idx = sample_idx[sample_idx < len(Y_val)]
    mae = float(np.mean(np.abs(Y_val[idx] - Y_pred[idx])))
    return round(mae, 4)


def train_recursive_model(
    train: pd.DataFrame,
    params: dict,
) -> tuple[XGBRegressor, list[str]]:
    # Train a single 1-step-ahead XGBoost model
    df_feat   = build_features(train, drop_na=True)
    feat_cols = get_feature_columns(df_feat)

    y = df_feat[TARGET].shift(-1)
    combined = pd.concat(
        [df_feat[feat_cols], y.rename("target_h1")], axis=1
    ).dropna()

    model = XGBRegressor(**params)
    model.fit(combined[feat_cols].values, combined["target_h1"].values)
    return model, feat_cols


def evaluate_recursive_on_sample(
    model: XGBRegressor,
    feat_cols: list[str],
    val: pd.DataFrame,
    horizon: int,
    sample_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate recursive model on sampled val rows.
    Returns (Y_true, Y_pred) both shape (n_sample, horizon).
    """
    val_feat    = build_features(val, drop_na=True)
    val_targets = build_targets(val_feat, horizon)
    target_cols = [c for c in val_targets.columns if c.startswith("target_h")]

    combined = pd.concat(
        [val_feat[feat_cols], val_targets[target_cols]], axis=1
    ).dropna()

    idx      = sample_idx[sample_idx < len(combined)]
    Y_true   = combined[target_cols].values[idx]
    Y_pred   = np.zeros((len(idx), horizon))
    val_reset = val.reset_index(drop=True)

    for i, pos in enumerate(idx):
        val_position = combined.index[pos]
        start        = max(0, val_position - 750)
        df_window    = val_reset.iloc[start:val_position + 1].copy()

        step_preds = []
        for _ in range(horizon):
            df_feat    = build_features(df_window.tail(700), drop_na=False)
            valid_rows = df_feat[feat_cols].dropna()

            if len(valid_rows) == 0:
                pred = step_preds[-1] if step_preds else float(
                    df_window[TARGET].iloc[-1]
                )
            else:
                feat_row = np.nan_to_num(valid_rows.iloc[-1:].values, nan=0.0)
                pred     = float(model.predict(feat_row)[0])

            step_preds.append(pred)

            next_row         = df_window.iloc[-1:].copy()
            next_row["date"] = next_row["date"] + pd.Timedelta("10min")
            next_row[TARGET] = pred
            df_window        = pd.concat([df_window, next_row],
                                          ignore_index=True)

        Y_pred[i] = step_preds

        if (i + 1) % 50 == 0 or (i + 1) == len(idx):
            print(f"    {i + 1}/{len(idx)} samples …", flush=True)

    return Y_true, Y_pred


def run_experiment2(
    train: pd.DataFrame,
    val: pd.DataFrame,
    best_params: dict[int, dict],
) -> pd.DataFrame:

    print("\n" + "=" * 60)
    print("  EXPERIMENT 2 - MIMO vs Recursive forecasting strategy")
    print("  All four horizons. Both strategies evaluated on the")
    print(f"  SAME {N_EVAL} sampled val rows for a fair comparison.")
    print("=" * 60)

    results = {}

    for h in HORIZONS:
        params = best_params.get(h) or {
            **DEFAULT_PARAMS,
            "n_estimators": HORIZON_CONFIG[h]["n_estimators"],
        }

        print(f"\n  H={h} …")

        # Determine shared sample indices
        val_feat    = build_features(val, drop_na=True)
        val_targets = build_targets(val_feat, h)
        target_cols = [c for c in val_targets.columns if c.startswith("target_h")]
        feat_cols   = get_feature_columns(val_feat)
        combined    = pd.concat(
            [val_feat[feat_cols], val_targets[target_cols]], axis=1
        ).dropna()
        sample_idx = _sample_indices(len(combined), N_EVAL)

        # Evaluate MIMO on the same sample (fresh model, same params)
        print(f"    Training MIMO model …", flush=True)
        mimo_mae = evaluate_mimo_on_sample(train, val, params, h, sample_idx)
        print(f"    MIMO  MAE on sample: {mimo_mae:.4f}")

        # Train and evaluate recursive
        print(f"    Training recursive model …", flush=True)
        model, feat_cols = train_recursive_model(train, params)

        print(f"    Running recursive inference on {N_EVAL} samples …",
              flush=True)
        Y_true, Y_pred = evaluate_recursive_on_sample(
            model, feat_cols, val, h, sample_idx
        )

        n    = min(Y_true.shape[0], Y_pred.shape[0])
        mae  = float(np.mean(np.abs(Y_true[:n] - Y_pred[:n])))
        mse  = float(np.mean((Y_true[:n] - Y_pred[:n]) ** 2))
        rmse = float(np.sqrt(mse))

        results[h] = {
            "horizon":  h,
            "mae":      round(mae,  4),
            "mse":      round(mse,  4),
            "rmse":     round(rmse, 4),
            "mimo_mae_on_sample": mimo_mae,
        }
        print(f"    Recursive MAE on sample: {mae:.4f}  "
              f"(MIMO on same sample: {mimo_mae:.4f}  "
              f"Δ={mae - mimo_mae:+.4f})")

    df = pd.DataFrame(results.values())
    labels = {96: "Short-term", 192: "Medium-term",
              336: "Long-term",  720: "Very long-term"}
    df["label"] = df["horizon"].map(labels)
    print_results_table(df[["horizon", "label", "mae", "mse", "rmse"]],
                        title="Experiment 2 - Recursive strategy")
    return df[["horizon", "mae", "mse", "rmse"]]
