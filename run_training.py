# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import sys, argparse, warnings, json
warnings.filterwarnings("ignore")
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.io           import load_all
from features.engineer  import build_features, build_targets, get_feature_columns
from models.train       import (prepare_training_data, train_mimo, save_model,
                                 load_model, predict_full,
                                 HORIZON_CONFIG, DEFAULT_PARAMS)
from evaluation.metrics import evaluate_all_horizons, print_results_table

import numpy as np
import pandas as pd
import joblib

HORIZONS   = [96, 192, 336, 720]
MODEL_DIR  = ROOT / "outputs" / "models"
OUTPUT_DIR = ROOT / "outputs"


def load_saved_params() -> dict[int, dict]:
    # Load best_params.json from outputs/ if it exists.
    params_path = OUTPUT_DIR / "best_params.json"
    if not params_path.exists():
        raise FileNotFoundError(
            f"No best_params.json found at {params_path}.\n"
            f"Run with --tune first to generate it."
        )
    with open(params_path) as f:
        raw = json.load(f)
    # Keys are strings in JSON, convert to int
    return {int(h): p for h, p in raw.items()}


def evaluate_on_val(val, horizons, model_dir):
    # Evaluate all saved models on val.csv and print results table.
    results = {}
    for h in horizons:
        bundle    = load_model(model_dir / f"model_h{h}.joblib")
        feat_cols = joblib.load(model_dir / f"feat_cols_h{h}.joblib")

        val_feat    = build_features(val, drop_na=True)
        val_targets = build_targets(val_feat, horizon=h)
        target_cols = [c for c in val_targets.columns if c.startswith("target_h")]

        combined = pd.concat(
            [val_feat[feat_cols], val_targets[target_cols]], axis=1
        ).dropna()

        X_val  = combined[feat_cols].values
        Y_true = combined[target_cols].values
        Y_pred = predict_full(bundle, X_val, horizon=h)

        results[h] = (Y_true, Y_pred)

    table = evaluate_all_horizons(results)
    print_results_table(table)
    table.to_csv(OUTPUT_DIR / "validation_results.csv", index=False)
    print(f"\n  Saved → {OUTPUT_DIR / 'validation_results.csv'}")


def main(tune_horizons: list[int], use_saved_params: bool) -> None:
    print("=" * 60)
    print("  PHASE 2 — TRAINING & EVALUATION")
    print("=" * 60)

    # Load data 
    print("\n[1/4] Loading data …")
    train, val, _ = load_all(ROOT / "data")
    print(f"  train : {len(train):,} rows")
    print(f"  val   : {len(val):,} rows")

    # Params source 
    best_params = {h: None for h in HORIZONS}

    if tune_horizons:
        from models.tune import tune_all_horizons
        print(f"\n[2/4] Tuning hyperparameters for H={tune_horizons} …")
        print("  Strategy : RandomizedSearchCV, 20 iterations per horizon")
        print("  Params   : n_estimators, max_depth, learning_rate,")
        print("             subsample, colsample_bytree")
        print("  Val set  : val.csv (model has never seen this data)\n")
        best_params = tune_all_horizons(
            train, val,
            horizons=tune_horizons,
            n_iter=20,
            log_dir=OUTPUT_DIR,
        )

    elif use_saved_params:
        print("\n[2/4] Loading params from best_params.json …")
        best_params = load_saved_params()
        for h, p in best_params.items():
            print(f"  H={h}: depth={p['max_depth']} "
                  f"trees={p['n_estimators']} "
                  f"lr={p['learning_rate']} "
                  f"sub={p['subsample']} "
                  f"col={p['colsample_bytree']}")

    else:
        print("\n[2/4] Using default params (use --tune or --params to customise).")

    #Training
    print("\n[3/4] Training models (pure MIMO, stride=1 for all horizons) …")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for h in HORIZONS:
        cfg    = HORIZON_CONFIG[h]
        stride = cfg["stride"]
        params = best_params.get(h) or {
            **DEFAULT_PARAMS,
            "n_estimators": cfg["n_estimators"],
        }

        X, Y, feat_cols = prepare_training_data(train, horizon=h)
        n_models = len(range(0, h, stride))

        print(f"\n  H={h} [MIMO] stride={stride} → {n_models} models | "
              f"{X.shape[0]:,} samples | {X.shape[1]} features")
        print(f"    Params: depth={params['max_depth']} "
              f"trees={params['n_estimators']} "
              f"lr={params['learning_rate']}")

        model = train_mimo(X, Y, params=params, stride=stride)
        save_model(model, MODEL_DIR / f"model_h{h}.joblib",
                   strategy="mimo", stride=stride)
        joblib.dump(feat_cols, MODEL_DIR / f"feat_cols_h{h}.joblib")
        print(f"  H={h} ")

    # Evaluation
    print("\n[4/4] Evaluating on val.csv …")
    evaluate_on_val(val, HORIZONS, MODEL_DIR)

    print("\n  Phase 2 complete.")
    print(f"   Models  -> {MODEL_DIR}")
    print(f"   Results -> {OUTPUT_DIR / 'validation_results.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--tune", action="store_true",
        help="Tune all four horizons with RandomizedSearchCV."
    )
    group.add_argument(
        "--tune-horizons", type=int, nargs="+",
        choices=HORIZONS, metavar="H",
        help="Tune specific horizons. E.g. --tune-horizons 96 192"
    )
    group.add_argument(
        "--params", action="store_true",
        help="Load params from outputs/best_params.json instead of tuning."
    )
    args = parser.parse_args()

    if args.tune:
        horizons_to_tune  = HORIZONS
        use_saved_params  = False
    elif args.tune_horizons:
        horizons_to_tune  = args.tune_horizons
        use_saved_params  = False
    else:
        horizons_to_tune  = []
        use_saved_params  = args.params

    main(tune_horizons=horizons_to_tune, use_saved_params=use_saved_params)