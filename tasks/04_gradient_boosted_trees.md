# Phase 4: Gradient Boosted Trees (XGBoost / LightGBM)

## Objective
Train gradient boosted tree models that can capture non-linear interactions between features.

## Steps

### 4.1 XGBoost
- Set up `xgboost.XGBRegressor` with early stopping on validation set
- **Hyperparameter tuning candidates** (manual grid search — 2-3 hours):
  - `n_estimators`: 200–1000 (use early stopping)
  - `max_depth`: 3, 5, 7
  - `learning_rate`: 0.01, 0.05, 0.1
  - `subsample`: 0.8, 1.0
  - `colsample_bytree`: 0.8, 1.0
- Use `eval_set` with validation data for early stopping
- Objective: `reg:squarederror`

### 4.2 LightGBM
- Set up `lightgbm.LGBMRegressor` with early stopping
- **Hyperparameter tuning:**
  - `num_leaves`: 15, 31, 63
  - `max_depth`: -1, 5, 7
  - `learning_rate`: 0.01, 0.05, 0.1
  - `subsample`: 0.8, 1.0
  - `colsample_bytree`: 0.8, 1.0
- Objective: `rmse`

### 4.3 Feature Importance
- For best model: compute **SHAP values** on test set
- Feature importance bar plot
- SHAP summary plot: which features drive predictions up/down?
- Does the model use height-correction features (u80, shear, roughness)?

### 4.4 Evaluation
- RMSE, MAE, % improvement on test set vs raw HRRR
- Compare with baseline models
- Residual analysis by time of day, month, wind speed bin, wind direction

## Deliverable
Best XGBoost/LightGBM model with hyperparameters, feature importance analysis, SHAP plots.
