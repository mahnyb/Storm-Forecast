import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

GROUND_TRUTH = "ground_truth.csv"
PREDICTIONS  = "predictions.csv"

if len(sys.argv) == 3:
    GROUND_TRUTH = sys.argv[1]
    PREDICTIONS  = sys.argv[2]

gt   = pd.read_csv(GROUND_TRUTH,  parse_dates=["date"])
pred = pd.read_csv(PREDICTIONS,   parse_dates=["date"])

assert len(gt) == len(pred), f"Row count mismatch: gt={len(gt)}, pred={len(pred)}"

y_true = gt["T (degC)"].values
y_pred = pred["T (degC)"].values
err    = y_pred - y_true
dates  = gt["date"]

# ── Metrics ──────────────────────────────────────────────────────────────────
mae   = np.mean(np.abs(err))
mse   = np.mean(err ** 2)
rmse  = np.sqrt(mse)
# Normalized MAE: MAE relative to ground truth std (meaningful for near-zero temps)
nmae  = mae / (np.std(y_true) + 1e-8) * 100

print("=" * 40)
print(f"  MAE   : {mae:.4f} °C")
print(f"  MSE   : {mse:.4f} °C²")
print(f"  RMSE  : {rmse:.4f} °C")
print(f"  NMAE  : {nmae:.2f} %  (MAE / std)")
print("=" * 40)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# 1. Forecast overlay
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(dates, y_true, label="Ground Truth", color="steelblue",  lw=1.5)
ax1.plot(dates, y_pred, label="Predictions",  color="tomato",     lw=1.2, alpha=0.85)
ax1.fill_between(dates, y_true, y_pred, alpha=0.15, color="orange")
ax1.set_title("Temperature Forecast vs Ground Truth (H = 720 steps, ~5 days)")
ax1.set_ylabel("T (°C)")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# 2. Residuals over time
ax2 = fig.add_subplot(gs[1, :])
ax2.axhline(0, color="black", lw=0.8, ls="--")
ax2.plot(dates, err, color="darkorange", lw=1.0, alpha=0.8)
ax2.fill_between(dates, err, 0, where=(err > 0), color="tomato",    alpha=0.25, label="Over-prediction")
ax2.fill_between(dates, err, 0, where=(err < 0), color="steelblue", alpha=0.25, label="Under-prediction")
ax2.set_title("Residuals (Predicted − True)")
ax2.set_ylabel("Error (°C)")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

# 3. Error histogram
ax3 = fig.add_subplot(gs[2, 0])
ax3.hist(err, bins=40, color="slateblue", edgecolor="white", alpha=0.85)
ax3.axvline(0,   color="black", lw=1.0, ls="--")
ax3.axvline(mae, color="red",   lw=1.2, ls="--", label=f"MAE = {mae:.3f}")
ax3.axvline(-mae,color="red",   lw=1.2, ls="--")
ax3.set_title("Residual Distribution")
ax3.set_xlabel("Error (°C)")
ax3.set_ylabel("Count")
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Scatter: true vs predicted
ax4 = fig.add_subplot(gs[2, 1])
lims = [min(y_true.min(), y_pred.min()) - 0.3,
        max(y_true.max(), y_pred.max()) + 0.3]
ax4.plot(lims, lims, "k--", lw=1.0, label="Perfect forecast")
ax4.scatter(y_true, y_pred, s=6, alpha=0.4, color="steelblue")
ax4.set_xlim(lims); ax4.set_ylim(lims)
ax4.set_title("Scatter: True vs Predicted")
ax4.set_xlabel("True T (°C)")
ax4.set_ylabel("Predicted T (°C)")
ax4.legend()
ax4.grid(True, alpha=0.3)

# Metric text box
metric_str = f"MAE={mae:.3f} °C    MSE={mse:.3f} °C²    RMSE={rmse:.3f} °C    NMAE={nmae:.1f}%"
fig.text(0.5, 0.01, metric_str, ha="center", fontsize=10,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="gray"))

plt.suptitle("Forecast Evaluation — Storm the Forecast", fontsize=13, fontweight="bold", y=1.01)
plt.savefig("evaluation.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved to evaluation.png")
