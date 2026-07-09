# Phase 6: README and Looking Ahead

## Objective
Write the deliverable README (~1 page) covering problem framing, results, data issues, visualization, and looking-ahead notes.

## README Structure

### 1. Problem Framing
- Target: hourly-averaged wind speed at 22.1m
- Why hourly: matches HRRR valid time resolution, reduces noise
- ML framing: supervised regression predicting observed wind speed from HRRR fields + derived features
- Train/val/test split approach and rationale

### 2. Data Handling
- Any issues found: missing values, outliers, gaps
- How they were handled
- Feature engineering choices and meteorological motivation

### 3. Results
- Baseline (raw HRRR) vs model performance table
- Key visual (scatter plot or time series)
- % RMSE improvement
- Where the model helps vs doesn't

### 4. Looking Ahead (what you'd do with weeks/months)
**Priorities:**
1. Better wind profile physics — Monin-Obukhov similarity theory with stability corrections
2. Probabilistic forecasting — quantile regression or distribution prediction
3. Temporal model — LSTM/Transformer to capture autocorrelation

**Additional data:**
- ERA5 reanalysis for longer training period
- Topographic data for site-specific flow effects
- Upstream wind observations for advection modeling

**Model improvements:**
- Ensemble of XGBoost + linear model
- Custom loss function (e.g., asymmetric loss for under/over-prediction)
- Bayesian optimization for hyperparameter tuning
- Feature selection with recursive feature elimination

### 5. How to Run
```bash
conda activate windforecast
jupyter notebook wind_forecast_post_processing.ipynb
```

## Deliverable
A single `README.md` in the project root.
