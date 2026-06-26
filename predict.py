# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import sys, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from features.engineer import build_features, get_feature_columns, clean_sentinels
from models.train       import predict_mimo, load_model

HORIZONS     = [96, 192, 336, 720]
MODEL_DIR    = ROOT / "outputs" / "models"
STEP_MINUTES = 10


def infer_horizon(model_dir: Path) -> int:
    # Pick the largest available trained model if --horizon not specified.
    available = [h for h in HORIZONS
                 if (model_dir / f"model_h{h}.joblib").exists()]
    if not available:
        raise FileNotFoundError(
            f"No trained models found in {model_dir}.\n"
            f"Run 'python run_training.py' first."
        )
    return max(available)


def predict(input_path: str, output_path: str, horizon: int) -> None:
    # Load input
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])
    df = clean_sentinels(df)

    last_time = df["date"].iloc[-1]
    print(f"  Input    : {len(df)} rows | {df['date'].iloc[0]} → {last_time}")

    # Load model 
    model_path = MODEL_DIR / f"model_h{horizon}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No model for H={horizon}. Run 'python run_training.py' first."
        )

    bundle    = load_model(model_path)
    feat_cols = joblib.load(MODEL_DIR / f"feat_cols_h{horizon}.joblib")
    stride    = bundle["stride"]
    print(f"  Model    : H={horizon} [MIMO] | stride={stride}")

    # Build features and predict 
    df_feat  = build_features(df, drop_na=False)
    feat_row = df_feat[feat_cols].dropna().iloc[-1:].values

    if feat_row.shape[0] == 0:
        # Graceful fallback: input window is shorter than the longest lag (576).
        # Fill missing lag values with the column median computed from available rows, then use the last row. 
        # Predictions will be approximate since long-range lag context is unavailable, but the model will still run.
        from features.engineer import T_LAGS
        min_rows = max(T_LAGS) + 1
        print(f"  Warning  : Input has {len(df)} rows (minimum recommended: {min_rows})")
        print(f"             Long-range lag features (>{len(df)} steps) filled with")
        print(f"             column medians. Predictions are approximate.")

        feat_df   = df_feat[feat_cols]
        col_medians = feat_df.median()
        feat_df_filled = feat_df.fillna(col_medians)

        # Final fallback: any remaining NaN (e.g. column is all-NaN) -> 0
        feat_df_filled = feat_df_filled.fillna(0.0)
        feat_row = feat_df_filled.iloc[-1:].values

    Y_pred = predict_mimo(bundle["model"], feat_row, horizon=horizon, stride=stride)
    preds  = Y_pred[0]

    # Write output
    timestamps = pd.date_range(
        start=last_time + pd.Timedelta(minutes=STEP_MINUTES),
        periods=horizon,
        freq=f"{STEP_MINUTES}min",
    )

    output = pd.DataFrame({
        "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "T (degC)":  np.round(preds, 4),
    })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    print(f"  Output   : {len(output)} predictions written → {output_path}")
    print(f"  Range    : {preds.min():.2f}°C to {preds.max():.2f}°C")
    print(f"  First 3  : {preds[:3].round(2).tolist()}")
    print(f"  Last  3  : {preds[-3:].round(2).tolist()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input",  help="Path to test.csv")
    parser.add_argument("output", help="Path to write predictions.csv")
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=None)
    args = parser.parse_args()

    if args.horizon is None:
        horizon = infer_horizon(MODEL_DIR)
        print(f"  Note: --horizon not specified. Auto-selected H={horizon}.")
        print(f"  For a specific horizon, run: python predict.py test.csv predictions.csv --horizon H")
    else:
        horizon = args.horizon

    print("=" * 55)
    print("  Storm the Forecast — predict.py")
    print("=" * 55)
    print(f"  Horizon  : H={horizon} "
          f"({horizon * STEP_MINUTES // 60}h{horizon * STEP_MINUTES % 60}m ahead)")

    predict(args.input, args.output, horizon)

    print("=" * 55)
    print("  Done.")


if __name__ == "__main__":
    main()