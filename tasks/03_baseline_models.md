# Phase 3: Baseline Models

## Objective
Train simple baselines to establish a performance floor and understand feature relationships.

## Steps

### 3.1 Raw HRRR baseline
- Use `hrrr_wind10_ms` directly as the prediction
- Compute RMSE and MAE on validation and test sets
- This is the "no ML" baseline we must beat

### 3.2 Log-Law Wind Profile Correction
Implement a physics-based height correction:
- **Log law**: u(z) = (u*/κ) * ln(z / z₀)
  - u* = friction velocity from HRRR (`hrrr_friction_velocity_ms`)
  - z₀ = roughness length (`hrrr_roughness_length_m`)
  - κ = 0.41 (von Kármán constant)
  - z_sensor = 22.1 m, z_hrrr = 10 m
- **Correction**: u(22.1) = u(10) * ln(22.1 / z₀) / ln(10 / z₀)
- Handle cases where z₀ = 0 or ln(z/z₀) is degenerate
- Compute RMSE and MAE — does the log law improve over raw HRRR?

### 3.3 Linear Regression
- Train `sklearn.linear_model.LinearRegression` on the full feature set
- **No regularization first** — observe coefficients
- Standardize features with `StandardScaler` (important for interpretability)
- Examine coefficients to understand which HRRR fields matter most

### 3.4 Ridge Regression (regularized linear model)
- Cross-validate alpha on validation set
- Compare with unregularized LR

### 3.5 Evaluation
- RMSE, MAE, % improvement over raw HRRR
- Residual analysis: are residuals homoscedastic? Biased at certain wind speeds?

## Deliverable
Trained baseline models with performance metrics, coefficient analysis for linear regression.
