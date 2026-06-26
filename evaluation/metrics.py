# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Mean Absolute Error
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Mean Squared Error
    return float(np.mean((y_true - y_pred) ** 2))


def evaluate_horizon(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon: int,
) -> dict:
    
    return {
        "horizon": horizon,
        "mae":     round(mae(y_true, y_pred), 4),
        "mse":     round(mse(y_true, y_pred), 4),
        "rmse":    round(float(np.sqrt(mse(y_true, y_pred))), 4),
    }


def evaluate_all_horizons(
    results: dict[int, tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:

    labels = {96: "Short-term", 192: "Medium-term", 336: "Long-term", 720: "Very long-term"}
    rows = []
    for h, (y_true, y_pred) in sorted(results.items()):
        row = evaluate_horizon(y_true, y_pred, h)
        row["label"] = labels.get(h, f"H={h}")
        rows.append(row)
    return pd.DataFrame(rows)[["horizon", "label", "mae", "mse", "rmse"]]


def print_results_table(df: pd.DataFrame, title: str = "Validation Results") -> None:
    # Pretty-print the evaluation table.
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    print(f"  {'H':>6}  {'Label':<16}  {'MAE':>8}  {'MSE':>10}  {'RMSE':>8}")
    print(f"  {'-'*6}  {'-'*16}  {'-'*8}  {'-'*10}  {'-'*8}")
    for _, row in df.iterrows():
        print(f"  {int(row.horizon):>6}  {row.label:<16}  "
              f"{row.mae:>8.4f}  {row.mse:>10.4f}  {row.rmse:>8.4f}")
    print(f"{'='*55}")
