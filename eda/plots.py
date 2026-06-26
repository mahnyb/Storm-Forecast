# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

_BLUE  = "#1f77b4"
_ORANGE= "#ff7f0e"
_RED   = "#d62728"
_GRAY  = "#7f7f7f"

_MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]


def _savefig(fig, path, dpi=150):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# Figure 1: Temperature overview

def plot_temperature_overview(train, val, diurnal, monthly,
                              out_path="outputs/figures/fig1_temperature.png"):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle("EDA — Temperature Overview", fontsize=15, fontweight="bold")

    ax = axes[0]
    ax.plot(train["date"], train["T (degC)"], color=_BLUE,   lw=0.4, alpha=0.8, label="Train")
    ax.plot(val["date"],   val["T (degC)"],   color=_ORANGE, lw=0.4, alpha=0.9, label="Val")
    ax.set_title("(a)  T (degC) — full time series", fontsize=11)
    ax.set_ylabel("T (degC)"); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.fill_between(diurnal.index,
                    diurnal["mean"] - diurnal["std"],
                    diurnal["mean"] + diurnal["std"],
                    alpha=0.2, color=_BLUE, label="±1 std")
    ax.plot(diurnal.index, diurnal["mean"], color=_BLUE, lw=2, marker="o", ms=5, label="Mean")
    ax.set_title("(b)  Diurnal cycle — mean T by hour of day", fontsize=11)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("T (degC)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.bar(monthly.index, monthly["mean"], yerr=monthly["std"], capsize=5,
           color=_BLUE, alpha=0.75, width=0.6,
           error_kw={"elinewidth": 1.2, "capthick": 1.2})
    ax.set_title("(c)  Monthly mean T (degC)", fontsize=11)
    ax.set_xlabel("Month"); ax.set_ylabel("T (degC)")
    ax.set_xticks(monthly.index)
    ax.set_xticklabels([_MONTH_LABELS[m-1] for m in monthly.index])
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _savefig(fig, out_path)


# Figure 2a: Correlation bar chart

def plot_correlation_bar(target_corr,
                         out_path="outputs/figures/fig2_corr_bar.png"):
    corr_sorted = target_corr.sort_values(key=abs, ascending=True)
    colors = [_RED if v < 0 else _BLUE for v in corr_sorted.values]

    fig, ax = plt.subplots(figsize=(10, 9))
    fig.suptitle("EDA — Pearson Correlations with T (degC)",
                 fontsize=13, fontweight="bold")

    ax.barh(range(len(corr_sorted)), corr_sorted.values,
            color=colors, alpha=0.82, height=0.7)
    ax.set_yticks(range(len(corr_sorted)))
    ax.set_yticklabels(corr_sorted.index, fontsize=9)
    ax.axvline(0,     color="black", lw=0.8)
    ax.axvline( 0.75, color=_BLUE, lw=0.7, ls="--", alpha=0.4)
    ax.axvline(-0.75, color=_RED,  lw=0.7, ls="--", alpha=0.4)
    ax.set_xlabel("Pearson r with T (degC)", fontsize=10)
    ax.set_xlim(-1.15, 1.15)
    ax.grid(True, alpha=0.25, axis="x")

    for i, v in enumerate(corr_sorted.values):
        offset = 0.02 if v >= 0 else -0.02
        ax.text(v + offset, i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)

    ax.axvspan( 0.75,  1.1, alpha=0.04, color=_BLUE, label="Strong (|r| ≥ 0.75)")
    ax.axvspan(-1.1,  -0.75, alpha=0.04, color=_RED)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    _savefig(fig, out_path)


# Figure 2b: Scatter plots for top-8 variables 

def plot_correlation_scatter(df, target_corr, n_top=8,
                             out_path="outputs/figures/fig2_corr_scatter.png"):
    top_vars = target_corr.abs().nlargest(n_top).index.tolist()
    sample   = df.sample(3000, random_state=42)
    ncols = 4
    nrows = int(np.ceil(n_top / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    fig.suptitle("EDA — Top Correlated Variables vs T (degC)",
                 fontsize=13, fontweight="bold")
    axes_flat = axes.flatten()

    for i, col in enumerate(top_vars):
        ax = axes_flat[i]
        r  = target_corr[col]
        ax.scatter(sample[col], sample["T (degC)"],
                   alpha=0.18, s=6, color=_RED if r < 0 else _BLUE)
        ax.set_xlabel(col, fontsize=8)
        ax.set_ylabel("T (degC)", fontsize=8)
        ax.set_title(f"r = {r:+.3f}", fontsize=10, fontweight="bold",
                     color=_RED if r < 0 else _BLUE)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)

    for j in range(n_top, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    _savefig(fig, out_path)


#  Figure 3a: ACF 

def plot_acf(acf_vals, out_path="outputs/figures/fig3_acf.png"):
    lags = range(1, len(acf_vals) + 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("EDA — Autocorrelation of T (degC)",
                 fontsize=13, fontweight="bold")

    ax.plot(lags, acf_vals, lw=1.0, color=_BLUE)
    ax.fill_between(lags, acf_vals, alpha=0.1, color=_BLUE)
    ax.axhline(0,   color="black", lw=0.6)
    ax.axvline(144, color=_RED,    lw=1.2, ls="--", alpha=0.8, label="Lag 144 — 1 day")
    ax.axvline(288, color=_ORANGE, lw=1.0, ls="--", alpha=0.6, label="Lag 288 — 2 days")

    for lag, label in [(1, "lag 1\n(10 min)"), (144, "lag 144\n(1 day)"), (288, "lag 288\n(2 days)")]:
        v = acf_vals[lag - 1]
        ax.annotate(f"{v:.3f}  {label}",
                    xy=(lag, v), xytext=(lag + 10, v - 0.07),
                    fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8, color="gray"))

    ax.set_xlabel("Lag (10-min steps)", fontsize=10)
    ax.set_ylabel("Autocorrelation", fontsize=10)
    ax.set_title("Strong daily memory → lag-144 is a must-have feature", fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(acf_vals))

    fig.tight_layout()
    _savefig(fig, out_path)


#  Figure 3b: Distribution + box plots 

def plot_distribution(df, out_path="outputs/figures/fig3_distribution.png"):
    T    = df["T (degC)"]
    df_c = df.copy()
    df_c["month"] = df_c["date"].dt.month
    months  = sorted(df_c["month"].unique())
    groups  = [df_c[df_c["month"] == m]["T (degC)"].values for m in months]
    mlabels = [_MONTH_LABELS[m-1] for m in months]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("EDA — T (degC) Distribution", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.hist(T, bins=80, color=_BLUE, alpha=0.78, edgecolor="white", linewidth=0.3)
    ax.axvline(T.mean(),   color=_RED,    lw=1.5, ls="--", label=f"Mean   {T.mean():.1f}°C")
    ax.axvline(T.median(), color=_ORANGE, lw=1.5, ls=":",  label=f"Median {T.median():.1f}°C")
    ax.set_xlabel("T (degC)", fontsize=10); ax.set_ylabel("Count", fontsize=10)
    ax.set_title(f"Histogram — std={T.std():.2f}°C,  range={T.min():.1f} to {T.max():.1f}°C",
                 fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.boxplot(groups, tick_labels=mlabels, patch_artist=True,
               boxprops=dict(facecolor="#aec7e8", color=_BLUE),
               medianprops=dict(color=_RED, lw=2),
               whiskerprops=dict(color=_BLUE, lw=1),
               capprops=dict(color=_BLUE, lw=1.5),
               flierprops=dict(marker=".", ms=3, alpha=0.3, color=_GRAY))
    ax.set_xlabel("Month", fontsize=10); ax.set_ylabel("T (degC)", fontsize=10)
    ax.set_title("Monthly distribution (box plots)", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _savefig(fig, out_path)


# Figure 3c: Data quality 

def plot_data_quality(df, out_path="outputs/figures/fig3_quality.png"):
    numeric = df.select_dtypes(include="number")
    names, sentinels, outliers = [], [], []
    for col in numeric.columns:
        names.append(col)
        sentinels.append((numeric[col] == -9999).sum())
        clean = numeric[col][numeric[col] != -9999]
        outliers.append(((clean - clean.mean()).abs() > 4 * clean.std()).sum())

    x = np.arange(len(names))
    w = 0.38

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle("EDA — Data Quality per Variable", fontsize=13, fontweight="bold")

    ax.bar(x - w/2, sentinels, width=w, label="Sentinel (−9999)", color=_RED,    alpha=0.82)
    ax.bar(x + w/2, outliers,  width=w, label="Outliers (>4σ)",   color=_ORANGE, alpha=0.82)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Sentinel values and statistical outliers per column", fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _savefig(fig, out_path)


# Figure 4: Key predictors vs T over time 

def plot_predictors(df, variables=None, resample_freq="6h",
                    out_path="outputs/figures/fig4_predictors.png"):
    if variables is None:
        variables = ["Tpot (K)", "Tdew (degC)", "rh (%)",
                     "VPmax (mbar)", "rho (g/m**3)", "p (mbar)"]

    resampled = df.set_index("date").resample(resample_freq).mean()

    fig, axes = plt.subplots(len(variables), 1,
                             figsize=(14, 3.5 * len(variables)), sharex=True)
    fig.suptitle("EDA — Key Predictors vs T (degC)  [6-hour resampled]",
                 fontsize=13, fontweight="bold")

    for ax, col in zip(axes, variables):
        ax2 = ax.twinx()
        ax.plot(resampled.index,  resampled["T (degC)"], color=_BLUE, lw=0.9, alpha=0.6)
        ax2.plot(resampled.index, resampled[col],        color=_RED,  lw=0.9, alpha=0.7)
        ax.set_ylabel("T (degC)", color=_BLUE, fontsize=9)
        ax2.set_ylabel(col,       color=_RED,  fontsize=9)
        ax.tick_params(axis="y",  labelcolor=_BLUE, labelsize=8)
        ax2.tick_params(axis="y", labelcolor=_RED,  labelsize=8)
        r = df["T (degC)"].corr(df[col])
        ax.set_title(f"{col}   —   r = {r:+.3f}", fontsize=10)
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("Date", fontsize=10)
    fig.tight_layout()
    _savefig(fig, out_path)


# Convenience wrapper

def plot_all(train, val, target_corr, diurnal, monthly, acf_vals,
             fig_dir="outputs/figures"):
    fig_dir = Path(fig_dir)
    plot_temperature_overview(train, val, diurnal, monthly, fig_dir / "fig1_temperature.png")
    plot_correlation_bar(target_corr,                       fig_dir / "fig2_corr_bar.png")
    plot_correlation_scatter(train, target_corr,            fig_dir / "fig2_corr_scatter.png")
    plot_acf(acf_vals,                                      fig_dir / "fig3_acf.png")
    plot_distribution(train,                                fig_dir / "fig3_distribution.png")
    plot_data_quality(train,                                fig_dir / "fig3_quality.png")
    plot_predictors(train,                                  fig_dir / "fig4_predictors.png")


#  Backward-compat shims (used by run_eda.py) 

def plot_correlations(df, target_corr, out_path=None):  # shim
    base = Path(out_path).parent if out_path else Path("outputs/figures")
    plot_correlation_bar(target_corr,        base / "fig2_corr_bar.png")
    plot_correlation_scatter(df, target_corr, out_path=base / "fig2_corr_scatter.png")

def plot_structure(df, acf_vals, diurnal, out_path=None):
    base = Path(out_path).parent if out_path else Path("outputs/figures")
    plot_acf(acf_vals,    base / "fig3_acf.png")
    plot_distribution(df, base / "fig3_distribution.png")
    plot_data_quality(df, base / "fig3_quality.png")
