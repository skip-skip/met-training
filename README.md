# Wind Forecast Post-Processing — HRRR Correction at a Sensor Site

## Problem Framing

A WireWarrior sensor sits at **42.88°N, 115.01°W** (southern Idaho), **22.1 m above ground**, reporting wind speed every minute. NOAA's HRRR model (~3 km grid) forecasts wind at **10 m** for the same location. They disagree — and the gap is not random.

**Goal**: train a model that corrects HRRR's wind forecast to better match what the sensor actually sees, and measure that improvement honestly on a held-out test set.

### Why wind speed only?

The sensor reports temperature, RH, and pressure, but these are flagged as **uncalibrated** in the data dictionary. Using them as targets would mean fitting to sensor drift, not physical truth. They *are* useful as relative predictors (e.g., temperature gradients encode stability), but only `obs_wind_speed_ms` has a calibrated physical reference — the anemometer's cup rotation. Wind speed is the only variable we trust as ground truth.

### Why hourly?

HRRR forecasts are valid at hourly timestamps. The 1-minute sensor data is averaged to hour buckets, matching HRRR's resolution and suppressing turbulent eddies that average out over an hour. The target becomes `obs_wind_speed_mean` at hour `t`.

### Train / validation / test split

A **chronological** split — no random shuffle, since forecasts are time series:

| Split | Period | Rows |
|---|---|---|
| Train | Apr 1, 2025 – Jan 30, 2026 | 7,320 |
| Validation | Jan 31 – Feb 13, 2026 | 336 |
| Test | Feb 14 – Mar 31, 2026 | 1,104 |

The validation set tunes hyperparameters; the test set is scored exactly once.

---

## Data Decisions — Why, Not Just What

### HRRR forecast selection

Each hour bucket has multiple HRRR rows (different model runs, different lead times). Picking one per hour is a design choice: **shortest lead time wins** (break ties by newest model run). This mimics operational use — take the latest forecast available. The tradeoff: ~99% of selected rows have `forecast_hour=0`, so lead time is near-constant and can't be studied as a feature.

### Missing HRRR data

71 of 8,760 hourly rows have NaN in HRRR fields. These are median-imputed from the training set rather than dropped — preserving test set size matters more than 0.8% imputation noise.

### Sensor pressure zeros

71 rows where `obs_pressure_mean=0` — likely sensor communication dropouts, not valid measurements. These are filtered from predictor usage.

### Why ML and not physics alone

The **logarithmic wind profile** (log-law) is the simplest physical correction: adjust HRRR's 10 m wind to 22.1 m using friction velocity and roughness length.

```
u(z₂) / u(z₁) = ln(z₂ / z₀) / ln(z₁ / z₀)
```

It made things *worse* — RMSE jumped from 1.389 to 1.737 (−25.1%). The log-law assumes **neutral stability**, which is wrong at this site. It blindly multiplies HRRR by ~1.16×, amplifying an existing overprediction (HRRR bias = −0.126 m/s, log-law bias = −0.882 m/s). This failure motivated the switch to data-driven methods.

### Why those features?

| Group | Features | Motivation |
|---|---|---|
| HRRR direct | `wind10_ms`, `u10/v10`, `u80/v80`, `t2m`, `d2m`, `pbl_height`, etc. | Raw NWP fields the model must correct |
| Met-derived | wind direction (from U/V), 80 m speed, U/V shear, shear ratio, dewpoint depression, gust factor | Encode boundary-layer shape, stability, turbulence |
| Cyclic time | hour sin/cos, day-of-year sin/cos, is_daytime | Wind has diurnal and seasonal cycles; sine/cosine keeps 23:00 close to 00:00 |
| Lagged obs | `obs_lag_1h`, `obs_lag_2h`, `obs_lag_24h` | Wind speed autocorrelation is ~0.9 at 1 h lag — the single strongest predictor. Lags are dropped from the first 24 rows of each split to prevent boundary leakage |

### Temp / RH / pressure — predictors only

The uncalibrated sensor readings for temperature, humidity, and pressure are included as predictor features. Their *relative* variation (hotter vs. colder, drier vs. wetter) helps the model infer stability and atmospheric regime. Their *absolute* values are not trusted.

---

## Results

Six models, scored on the held-out test set:

| Model | RMSE | MAE | Bias | %Imprv |
|---|---|---|---|---|
| **LightGBM** | **0.959** | **0.726** | **+0.065** | **+30.9%** |
| XGBoost | 0.964 | 0.724 | +0.061 | +30.6% |
| Linear Regression | 0.988 | 0.752 | +0.017 | +28.9% |
| Ridge | 0.988 | 0.753 | +0.017 | +28.8% |
| Raw HRRR | 1.389 | 1.089 | −0.126 | baseline |
| Log-Law | 1.737 | 1.397 | −0.882 | −25.1% |

All tree-based models outperform the raw forecast by >30%. Even a linear regression with lag features achieves 28.9% improvement — most of the gain comes from learning a site-specific bias correction. The tree models' remaining ~2% edge suggests non-linear interactions matter, though which specific interactions drive it remains undiagnosed.

### Visual evidence

Below are key figures from `output/figures/<category>/`. Full set (19 figures) available in the repository.

**The gap to close** — raw HRRR vs observed (baseline):
![Raw HRRR scatter](output/figures/baseline/hrrr_vs_obs_scatter.png)

**All models, one panel per model** — LightGBM hugs the diagonal:
![All models scatter](output/figures/model_comparison/all_models_scatter.png)

**Two weeks of test** — LightGBM (green) tracks observed (black) closely; Raw HRRR (red) often misses:
![Time series zoom](output/figures/model_comparison/time_series_zoom.png)

**Residuals by wind speed bin** — LightGBM nearly eliminates the low-end overprediction (left panel):
![Residuals by bin](output/figures/error_analysis/residuals_by_ws_bin.png)

**Feature importance** — `obs_lag_1h` dominates, followed by HRRR wind speed and wind direction:
![SHAP importance](output/figures/feature_importance/shap_summary_lightgbm_—_test.png)

**SHAP decomposition during a rapid transition** — obs_lag dominates with HRRR wind speed as a secondary control for the correction:
![SHAP transition](output/figures/model_interpretation/shap_transition_window_1.png)

**SHAP during stable conditions** — obs_lag dominates; other features nearly flat:
![SHAP stable](output/figures/model_interpretation/shap_stable_window_1.png)

---

## Looking Ahead

With weeks instead of hours, these are the priorities:

0. **What are the long-term prediction goals?** — HRRR modeled adjustments FAIL if we dont have sensor data (obs_lag_1h is performing the heavy lifting). If the goal is to eventaully remove the wire sensor and exclusively use HRRR plus correction modeling, we need a new strategy.

1. **All forecast lead times** — Expand to a multi-lead dataset (fh=0 through fh=48 per hour). A single model that corrects any lead time is more operationally useful than one that only corrects fh=0. Lead time becomes a feature, and the model learns forecast decay directly.

2. **Ablation: linear regression with lags** — The linear model was deliberately trained without lag features to avoid leakage complexity. An LR *with* lags would isolate how much of the tree-vs-LR gap is due to non-linear interactions vs. simply having access to `obs_lag_1h`. If the gap closes, the tree complexity isn't buying much; if it persists, the interactions are real.

3. **Multi-model ensemble (GFS, ECMWF, NAM)** — Ingest other NWP models as additional features. Each model has different resolution, physics, and bias patterns. A stacked model trained on multiple NWP inputs (similar to NOAA's National Blend of Models) often outperforms any single-model correction by learning which source to trust in which regime.

4. **Monin-Obukhov similarity theory** — Replace the neutral log-law with a stability-dependent profile using the Richardson number from HRRR's T2M, D2M, and 80 m wind. This would diagnose whether the log-law's failure was purely the neutral assumption, and may inform better physics-guided feature engineering.

5. **Probabilistic forecasting** — Quantile regression or a distribution head to output prediction intervals. For operational decision-making (e.g., turbine cut-out thresholds), knowing the uncertainty matters as much as the point forecast.

6. **Operational pipeline** — The model would run as a scheduled job (cron / Airflow) triggered after each HRRR issuance: fetch grib2 → extract at site → load model artifact → predict → write to database. A FastAPI endpoint serves predictions to client dashboards (Grafana, custom UI). The model artifact is versioned and A/B tested — shadow-deploy alongside the current product, promote on statistical significance. Rolling RMSE monitoring triggers retraining on drift.

---

## How to Run

### Environment setup

**Conda** (recommended):

```bash
conda env create -f environment.yml
conda activate windforecast
```

**pip**:

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### Pipeline execution

```bash
python run_pipeline.py
```

Or run individual phases:

```bash
python run_pipeline.py --phase 1    # data loading & EDA only
python run_pipeline.py --phase 2-4  # feature engineering through tree models
python run_pipeline.py --phase 5    # full evaluation dashboard
```

### Outputs

- `output/figures/<category>/` — all figures organized by function (eda, baseline, error_analysis, feature_importance, model_comparison, model_interpretation)
- `output/hourly_data.parquet` — processed hourly dataset
- `output/features.parquet` — engineered feature matrix
- `output/figures/model_comparison.csv` — final metrics
