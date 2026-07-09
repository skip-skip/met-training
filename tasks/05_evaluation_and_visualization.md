# Phase 5: Evaluation and Visualization

## Objective
Comprehensively evaluate all models and create publication-quality visualizations.

## Steps

### 5.1 Summary metrics table
| Model | RMSE | MAE | % RMSE Improvement vs Raw HRRR |
|---|---|---|---|
| Raw HRRR | | | — |
| Log-Law | | | |
| Linear Regression | | | |
| Ridge Regression | | | |
| XGBoost | | | |
| LightGBM | | | |

### 5.2 Visualizations

**Predicted vs Actual (scatter):**
- One panel per model
- Hexbin or density scatter for 8,760 points
- 1:1 line, ±1 m/s bands
- Color by hour of day or wind speed bin

**Time series (zoomed):**
- 2-week window from test set (e.g., 2026-03-01 to 2026-03-14)
- Actual, raw HRRR, model predictions overlaid
- Focus on periods with large errors to show model behavior

**Residual analysis:**
- Residuals vs. fitted values (check heteroscedasticity)
- Residuals vs. hour of day (diurnal bias patterns)
- Residuals vs. wind speed bins (0-2, 2-4, 4-6, 6-8, 8+ m/s)
- Residuals vs. wind direction (directional bias)
- Residuals vs. month (seasonal bias)

**Error distribution:**
- Histogram of residuals (raw HRRR vs model)
- Q-Q plot for normality check

**Feature importance (best model):**
- SHAP summary plot (beeswarm)
- SHAP bar plot (top 15 features)

### 5.3 Model comparison
- Which conditions does each model improve on?
- Where does the model fail to beat HRRR?

## Deliverable
A standalone evaluation section in the notebook with all tables and figures, ready to be referenced in the README.
