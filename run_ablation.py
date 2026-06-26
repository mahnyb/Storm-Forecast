# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import sys, argparse, warnings, json
warnings.filterwarnings("ignore")
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.io           import load_all
from evaluation.metrics import print_results_table
from ablation.experiment1 import run_experiment1
from ablation.experiment2 import run_experiment2

import pandas as pd

HORIZONS   = [96, 192, 336, 720]
OUTPUT_DIR = ROOT / "outputs"


def load_baseline() -> pd.DataFrame:
    labels = {96: "Short-term", 192: "Medium-term",
              336: "Long-term",  720: "Very long-term"}
    path = OUTPUT_DIR / "validation_results.csv"
    df   = pd.read_csv(path)[["horizon", "mae", "mse", "rmse"]]
    df["label"] = df["horizon"].map(labels)
    return df


def load_best_params() -> dict[int, dict]:
    path = OUTPUT_DIR / "best_params.json"
    with open(path) as f:
        raw = json.load(f)
    return {int(h): p for h, p in raw.items()}


def save_results(baseline, exp1, exp2) -> None:
    labels = {96: "Short-term", 192: "Medium-term",
              336: "Long-term",  720: "Very long-term"}

    print("\n" + "=" * 72)
    print("  ABLATION COMPARISON SUMMARY")
    print("=" * 72)
    print(f"\n  {'H':>6}  {'Label':<16}  "
          f"{'Baseline':>9}  {'No Interact':>11}  {'Δ Exp1':>8}  "
          f"{'Recursive':>10}  {'Δ Exp2':>8}")
    print(f"  {'-'*6}  {'-'*16}  "
          f"{'-'*9}  {'-'*11}  {'-'*8}  {'-'*10}  {'-'*8}")

    rows = []
    for h in HORIZONS:
        b  = baseline[baseline["horizon"] == h]["mae"].values[0]
        e1 = exp1[exp1["horizon"] == h]["mae"].values[0]
        e2 = exp2[exp2["horizon"] == h]["mae"].values[0]
        d1 = round(e1 - b, 4)
        d2 = round(e2 - b, 4)
        print(f"  {h:>6}  {labels[h]:<16}  "
              f"{b:>9.4f}  {e1:>11.4f}  {d1:>+8.4f}  "
              f"{e2:>10.4f}  {d2:>+8.4f}")
        rows.append({
            "horizon": h, "label": labels[h],
            "baseline_mae":            b,
            "exp1_no_interactions_mae": e1, "exp1_delta": d1,
            "exp2_recursive_mae":       e2, "exp2_delta": d2,
        })

    df = pd.DataFrame(rows)

    results_path = OUTPUT_DIR / "ablation_results.csv"
    df.to_csv(results_path, index=False)
    print(f"\n  Saved → {results_path}")

    summary_path = OUTPUT_DIR / "ablation_summary.txt"
    with open(summary_path, "w") as f:
        f.write("ABLATION STUDY SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        f.write("EXPERIMENT 1: Remove cross-variable interaction features\n")
        f.write("Features removed: T_times_rh, VPdef_ratio, T_times_SWDR\n\n")
        for _, row in df.iterrows():
            direction = "increased" if row["exp1_delta"] > 0 else "decreased"
            f.write(f"  H={int(row.horizon)}: MAE {direction} by "
                    f"{abs(row.exp1_delta):.4f}°C "
                    f"({row.baseline_mae:.4f} → "
                    f"{row.exp1_no_interactions_mae:.4f})\n")

        f.write("\n")
        f.write("EXPERIMENT 2: MIMO vs Recursive (all horizons)\n\n")
        for _, row in df.iterrows():
            direction = "increased" if row["exp2_delta"] > 0 else "decreased"
            f.write(f"  H={int(row.horizon)}: MAE {direction} by "
                    f"{abs(row.exp2_delta):.4f}°C "
                    f"({row.baseline_mae:.4f} → "
                    f"{row.exp2_recursive_mae:.4f})\n")

    print(f"  Saved → {summary_path}")


def main(run_exp1: bool, run_exp2: bool) -> None:
    print("=" * 60)
    print("  ABLATION STUDY")
    print("=" * 60)

    print("\nLoading data and baseline …")
    train, val, _ = load_all(ROOT / "data")
    best_params   = load_best_params()
    baseline      = load_baseline()
    print_results_table(baseline, title="Baseline (full features, MIMO stride=1)")

    exp1 = exp2 = None

    if run_exp1:
        exp1 = run_experiment1(train, val, best_params)

    if run_exp2:
        exp2 = run_experiment2(train, val, best_params)

    if exp1 is not None and exp2 is not None:
        save_results(baseline, exp1, exp2)

    print("\n  Ablation study complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp1", action="store_true", help="Run experiment 1 only")
    parser.add_argument("--exp2", action="store_true", help="Run experiment 2 only")
    args = parser.parse_args()

    # If neither flag given, run both
    run_exp1 = args.exp1 or (not args.exp1 and not args.exp2)
    run_exp2 = args.exp2 or (not args.exp1 and not args.exp2)

    main(run_exp1=run_exp1, run_exp2=run_exp2)