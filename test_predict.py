# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import sys
import warnings
import subprocess
import time
warnings.filterwarnings("ignore")

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


HORIZONS       = [96, 192, 336, 720]
DUMMY_TEST     = ROOT / "data" / "dummy_test.csv"
VAL_CSV        = ROOT / "data" / "val.csv"
PREDICTIONS    = ROOT / "outputs" / "predictions_test.csv"


def get_ground_truth(horizon: int) -> np.ndarray:
    
    # Extract the true temperatures from val.csv that follow the dummy test window.

    val = pd.read_csv(VAL_CSV)
    val["date"] = pd.to_datetime(val["date"])

    test = pd.read_csv(DUMMY_TEST)
    test["date"] = pd.to_datetime(test["date"])
    last_test_time = test["date"].iloc[-1]

    # Get the H rows immediately following the test window
    future = val[val["date"] > last_test_time].head(horizon)

    if len(future) < horizon:
        print(f"  Warning: only {len(future)} ground truth rows available for H={horizon}")

    return future["T (degC)"].values


def run_predict(horizon: int) -> tuple[float, np.ndarray]:
    
    # Run predict.py via subprocess and return (elapsed_seconds, predictions_array).
    
    cmd = [
        sys.executable, str(ROOT / "predict.py"),
        str(DUMMY_TEST),
        str(PREDICTIONS),
        "--horizon", str(horizon),
    ]

    start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  ERROR running predict.py:\n{result.stderr}")
        sys.exit(1)

    print(result.stdout.strip())
    return elapsed, pd.read_csv(PREDICTIONS)["T (degC)"].values


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    mse  = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    return {"mae": mae, "mse": mse, "rmse": rmse, "n": n}


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("  TEST RESULTS — dummy_test.csv vs ground truth (val.csv)")
    print("=" * 60)
    print(f"  {'H':>6}  {'Label':<16}  {'MAE':>7}  {'RMSE':>7}  {'Time':>6}  {'60s?'}")
    print(f"  {'-'*6}  {'-'*16}  {'-'*7}  {'-'*7}  {'-'*6}  {'-'*5}")
    labels = {96: "Short-term", 192: "Medium-term", 336: "Long-term", 720: "Very long"}
    for r in results:
        ok = "" if r["elapsed"] < 60 else " SLOW"
        print(f"  {r['horizon']:>6}  {labels[r['horizon']]:<16}  "
              f"{r['mae']:>7.4f}  {r['rmse']:>7.4f}  "
              f"{r['elapsed']:>5.1f}s  {ok}")
    print("=" * 60)

    # Sanity checks
    print("\n  Sanity checks:")
    for r in results:
        flag = "" if r["mae"] < 10 else " MAE suspiciously high"
        print(f"    H={r['horizon']:3d}  MAE={r['mae']:.4f}°C  {flag}")

    slow = [r for r in results if r["elapsed"] >= 60]
    if slow:
        print(f"\n   FAIL: H={[r['horizon'] for r in slow]} exceeded 60s limit!")
    else:
        print("\n   All horizons completed within 60-second limit.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=None,
                        help="Test a single horizon. Default: test all four.")
    args = parser.parse_args()

    horizons_to_test = [args.horizon] if args.horizon else HORIZONS

    print("=" * 60)
    print("  Storm the Forecast - test_predict.py")
    print("  Testing predict.py against dummy_test.csv ground truth")
    print("=" * 60)

    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    results = []

    for h in horizons_to_test:
        print(f"\n{'─'*55}")
        print(f"  Testing H={h} …")
        elapsed, y_pred = run_predict(h)
        y_true = get_ground_truth(h)
        metrics = evaluate(y_true, y_pred)
        results.append({
            "horizon": h,
            "elapsed": elapsed,
            **metrics,
        })
        print(f"  Ground truth rows : {metrics['n']}")
        print(f"  MAE  : {metrics['mae']:.4f}°C")
        print(f"  RMSE : {metrics['rmse']:.4f}°C")
        print(f"  Time : {elapsed:.1f}s")

    print_summary(results)

    # Save results
    out_path = ROOT / "outputs" / "test_results.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\n  Full results saved -> {out_path}")


if __name__ == "__main__":
    main()
