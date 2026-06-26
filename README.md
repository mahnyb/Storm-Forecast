# Storm the Forecast

XGBoost-based multivariate time series forecasting pipeline for predicting air temperature from meteorological sensor data, built for CSE 585 (Machine Learning) at Yeditepe University.

## Overview

Given a 5-day window of historical readings across 21 meteorological variables, the pipeline forecasts future air temperature at four horizons:

| Horizon | Duration |
|---|---|
| H = 96 | ~16 hours |
| H = 192 | ~32 hours |
| H = 336 | ~2.3 days |
| H = 720 | ~5 days |

The model is trained on 36,000 rows of 10-minute interval weather station data and evaluated on a held-out 7,000-row validation set.

## Results

| Horizon | MAE (°C) | MSE (°C²) | RMSE (°C) |
|---|---|---|---|
| H = 96 | 1.8116 | 5.7063 | 2.3888 |
| H = 192 | 2.1870 | 8.4794 | 2.9119 |
| H = 336 | 2.6579 | 12.3541 | 3.5148 |
| H = 720 | 3.1998 | 17.1553 | 4.1419 |

## Quick Start

```bash
pip install -r requirements.txt
python predict.py test.csv predictions.csv --horizon 96
```

Input: a CSV with 720 rows of historical observations across all 21 variables.
Output: a CSV with H rows of predicted temperatures, two columns — `timestamp` and `T (degC)`.

Runs fully offline. No internet access or pre-trained models required. Completes in under 10 seconds for any horizon.

## Approach

**Feature engineering (166 features).** Lag features for temperature extending to 576 steps (4 days) back, motivated by autocorrelation analysis showing strong daily and multi-day memory. Lag and rolling-window statistics (mean, std, min, max) for the five most correlated predictor variables. Cyclical sine/cosine encodings for hour-of-day, month, and day-of-week to correctly represent periodic time without artificial discontinuities. Three physically motivated cross-variable interaction terms (heat-humidity index, normalised vapour pressure deficit, solar-temperature coupling).

**Target formulation.** Multi-Input Multi-Output (MIMO) — one XGBoost model per future timestep, trained jointly via `MultiOutputRegressor`, predicting the entire forecast horizon in a single call. An ablation study comparing MIMO against a recursive one-step-ahead strategy showed recursive forecasting degrades accuracy by 55–122% due to compounding prediction errors.

**Hyperparameter tuning.** `RandomizedSearchCV` with a `PredefinedSplit` to enforce a strict temporal train/validation boundary, preventing any leakage of future data into training. Tuned independently for each horizon.

**Ablation study.** Two controlled experiments: removing the three interaction features, and replacing MIMO with a recursive strategy evaluated on an identical sample of validation rows for a fair comparison.

## Project Structure

```
├── predict.py              # Inference entry point
├── requirements.txt
├── run_training.py         # Train / tune all models
├── run_eda.py               # Generate EDA figures
├── run_ablation.py          # Run ablation experiments
├── features/engineer.py     # Feature engineering pipeline
├── models/train.py          # MIMO training and prediction logic
├── models/tune.py           # Hyperparameter search
├── ablation/                # Ablation study modules
├── eda/                     # Exploratory data analysis modules
├── evaluation/metrics.py    # MAE / MSE / RMSE evaluation
├── utils/io.py               # Data loading and sentinel cleaning
└── outputs/
    ├── models/              # Trained model artifacts
    └── figures/             # EDA visualisations
```

## Constraints

Built using only `xgboost`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib` — no AutoML tools or pre-trained models.
