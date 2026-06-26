# Mahny Barazandehtar - CSE 585 - Term Project: Storm the Forecast

import sys
from pathlib import Path

# Project root must be on sys.path when run from any directory
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.io           import load_all
from eda.inspect        import (check_shape, check_nulls, check_sentinels,
                                check_time_gaps, check_outliers, describe_target)
from eda.correlations   import compute_target_correlations, tier_correlations, compute_acf, summarise_acf
from eda.seasonality    import (diurnal_profile, monthly_profile,
                                diurnal_swing, annual_swing,
                                peak_hour, trough_hour)
from eda.plots          import (plot_temperature_overview, plot_correlations,
                                plot_structure, plot_predictors)


def main() -> None:
    print("=" * 60)
    print("  PHASE 1 — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data …")
    train, val, test = load_all(data_dir=ROOT / "data")

    for df, name in [(train, "train"), (val, "val"), (test, "test")]:
        info = check_shape(df, name)
        print(f"  {name:5s}: {info['rows']:>6} rows | "
              f"{info.get('date_start', '?')} -> {info.get('date_end', '?')}")

    # Data quality 
    print("\n[2/6] Data quality checks …")

    nulls = check_nulls(train)
    if nulls.empty:
        print("    No null values in train")
    else:
        print("    Nulls found:\n", nulls)

    sentinels = check_sentinels(train)
    if sentinels.empty:
        print("    No sentinel values in train")
    else:
        print("  Sentinel values (−9999):")
        for _, row in sentinels.iterrows():
            print(f"    {row['variable']:<28} {row['count']:>3} rows "
                  f"({row['pct_of_rows']:.2f}%)")

    gaps = check_time_gaps(train)
    if gaps.empty:
        print("    No irregular time gaps")
    else:
        print("  Irregular time gaps:")
        print(gaps.to_string(index=False))

    stats = describe_target(train)
    print(f"\n  Target T (degC): min={stats['min']}  max={stats['max']}  "
          f"mean={stats['mean']}  std={stats['std']}  "
          f"range={stats['range']}°C")

    # Correlations 
    print("\n[3/6] Computing correlations …")
    target_corr = compute_target_correlations(train)
    tiered      = tier_correlations(target_corr)

    print("  Strong correlates (|r| ≥ 0.75):")
    strong = tiered[tiered["tier"] == "strong"]
    for var, row in strong.iterrows():
        print(f"    {var:<28} r = {row['r']:+.3f}")

    print("  Moderate correlates (0.25 ≤ |r| < 0.75):")
    moderate = tiered[tiered["tier"] == "moderate"]
    for var, row in moderate.iterrows():
        print(f"    {var:<28} r = {row['r']:+.3f}")

    # Seasonality 
    print("\n[4/6] Seasonality analysis …")
    diurnal  = diurnal_profile(train)
    monthly  = monthly_profile(train)

    print(f"  Diurnal  swing : {diurnal_swing(diurnal):.1f}°C  "
          f"(peak hour = {peak_hour(diurnal):02d}:00,  "
          f"trough hour = {trough_hour(diurnal):02d}:00)")
    print(f"  Annual   swing : {annual_swing(monthly):.1f}°C")

    # Autocorrelation 
    print("\n[5/6] Computing ACF (this takes ~10 seconds) …")
    acf_vals = compute_acf(train["T (degC)"], max_lag=288)
    summary  = summarise_acf(acf_vals)
    print("  ACF checkpoints:")
    for label, acf_val in summary.items():
        print(f"    {label:<30} {acf_val:.4f}")

    # Generate figures
    print("\n[6/6] Generating figures …")
    fig_dir = ROOT / "outputs" / "figures"

    plot_temperature_overview(
        train, val, diurnal, monthly,
        out_path=fig_dir / "fig1_temperature.png",
    )
    plot_correlations(
        train, target_corr,
        out_path=fig_dir / "fig2_correlations.png",
    )
    plot_structure(
        train, acf_vals, diurnal,
        out_path=fig_dir / "fig3_structure.png",
    )
    plot_predictors(
        train,
        out_path=fig_dir / "fig4_predictors.png",
    )

    # Summary 
    print("""
╔══════════════════════════════════════════════════════════════╗
║              PHASE 1 COMPLETE — KEY FINDINGS                 ║
╠══════════════════════════════════════════════════════════════╣
║  DATA QUALITY                                                ║
║  - No NaN values                                             ║
║  - Sentinels in: wv(1), max.PAR(30), OT(50): cleaned         ║
║  - One 1h40m time gap,  negligible                           ║
║                                                              ║
║  CORRELATIONS                                                ║
║  - r > 0.95 : Tpot, Tlog, VPmax                              ║
║  - r =  -0.96 : rho                                          ║
║  - Strong : Tdew, VPact, H2OC, sh                            ║
║  - Moderate : rh, PAR, SWDR                                  ║
║  - Weak/drop : wv, rain, OT, wd                              ║
║                                                              ║
║  SEASONALITY                                                 ║
║  - Diurnal ~7°C swing -> use hour_sin/cos                    ║
║  - Annual ~17°C swing -> use month_sin/cos                   ║
║                                                              ║
║  AUTOCORRELATION                                             ║
║  - ACF(1)   = 0.998  -> recent lags very powerful            ║
║  - ACF(144) = 0.885  -> lag-144 (1 day) is a must-have       ║
╚══════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()
