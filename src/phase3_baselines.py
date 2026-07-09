"""
Phase 3 — Baseline Models
==========================

Trains three baselines on the hourly feature matrix:

1. **Raw HRRR** — just use hrrr_wind10_ms as-is (the "no ML" baseline)
2. **Log-Law correction** — physical height adjustment from 10 m to 22.1 m
   using HRRR's friction velocity (u*) and roughness length (z₀)
3. **Linear Regression** — ordinary least squares on the full feature set
   (with Ridge as a regularised variant)

All models are evaluated on the held-out test set.

Run:
    python -m src.phase3_baselines
"""

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils import (
    FEATURES,
    FIGURES_DIR,
    TARGET,
    SENSOR_HEIGHT,
    HRRR_HEIGHT,
    VON_KARMAN,
    HRRR_FEATURE_COLS,
    SENSOR_FEATURE_COLS,
    report_metrics,
    save_figure,
    tz_split,
)

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Load feature matrix
# ═══════════════════════════════════════════════════════════════════════════
def load_features(path: Path = FEATURES) -> pd.DataFrame:
    """Load the feature matrix from Phase 2."""
    df = pd.read_parquet(path)
    print(f"Loaded feature matrix: {df.shape}")
    return df


# (split uses tz_split from utils.py)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Raw HRRR baseline
# ═══════════════════════════════════════════════════════════════════════════
def raw_hrrr_baseline(test: pd.DataFrame) -> dict:
    """
    Use `hrrr_wind10_ms` directly as the prediction — no correction at all.
    This is the absolute lower bound we must improve upon.
    """
    print("\n" + "─" * 60)
    print("Baseline A — Raw HRRR (no correction)")
    print("─" * 60)

    valid = test.dropna(subset=[TARGET, "hrrr_wind10_ms"])
    return report_metrics("Raw HRRR", valid[TARGET], valid["hrrr_wind10_ms"])


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Log-Law wind profile correction
# ═══════════════════════════════════════════════════════════════════════════
def log_law_correction(df: pd.DataFrame) -> np.ndarray:
    """
    Apply the logarithmic wind profile law to adjust HRRR's 10 m wind
    speed to the sensor height of 22.1 m.

    Log law (neutral stability):  u(z) = (u* / κ) * ln(z / z₀)

    The correction ratio from height z₁ to z₂ is:
        u(z₂) / u(z₁) = ln(z₂ / z₀) / ln(z₁ / z₀)

    Where:
        u* = friction velocity  (hrrr_friction_velocity_ms)
        z₀ = roughness length   (hrrr_roughness_length_m)
        κ  = von Kármán constant (≈ 0.41)

    This assumes neutral stability, which is the simplest physical model.
    It will tend to overestimate the correction under stable conditions and
    underestimate under convective conditions.

    Returns corrected wind speed array (same length as df).
    """
    u10   = df["hrrr_wind10_ms"].values
    ustar = df["hrrr_friction_velocity_ms"].values
    z0    = df["hrrr_roughness_length_m"].values

    # Avoid division-by-zero / log-of-zero
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            (ustar > 0) & (z0 > 0) & (u10 > 0),
            np.log(SENSOR_HEIGHT / z0) / np.log(HRRR_HEIGHT / z0),
            np.nan,
        )
        # Clip unreasonable ratios (profile theory bounds ≈ 0.8–1.5)
        ratio = np.clip(ratio, 0.5, 2.0)

    corrected = u10 * ratio
    return corrected


def log_law_baseline(test: pd.DataFrame, train: pd.DataFrame | None = None) -> dict:
    """
    Log-law physical correction, evaluated on the test set.
    (No training required — it's a physics-based formula.)
    """
    print("\n" + "─" * 60)
    print("Baseline B — Log-Law Height Correction")
    print("─" * 60)

    # Drop rows where the correction can't be computed
    valid = test.dropna(subset=[TARGET, "hrrr_wind10_ms",
                                 "hrrr_friction_velocity_ms",
                                 "hrrr_roughness_length_m"]).copy()

    pred = log_law_correction(valid)
    valid = valid[pd.notna(pred)]
    pred  = pred[pd.notna(pred)]

    print(f"  Applicable hours: {len(valid)} / {len(test)}")
    return report_metrics("Log-Law (22.1 m)", valid[TARGET], pred)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Linear Regression
# ═══════════════════════════════════════════════════════════════════════════
def linear_baseline(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """
    Ordinary least-squares linear regression on the full feature set.

    Uses StandardScaler (fit on train, transform all) so that coefficients
    can be compared as rough feature importance.

    Ridge regression (L2 regularisation) is also tried via alpha tuning
    on the validation set.
    """
    print("\n" + "─" * 60)
    print("Baseline C — Linear Regression")
    print("─" * 60)

    # Define feature columns (exclude target, metadata, lagged features)
    skip = {"hour_bucket", TARGET, "obs_wind_speed_max", "obs_wind_speed_std",
            "obs_wind_speed_min", "obs_count", "hrrr_wind_dir_10m",
            "hrrr_wind_dir_80m", "hour", "month", "ws_bin", "dir_bin",
            "hrrr_run_time_utc", "hrrr_forecast_hour"}

    feature_cols = [c for c in train.columns
                    if c not in skip and not c.startswith("obs_lag_")]
    feature_cols = [c for c in feature_cols if c != TARGET]

    print(f"  Features: {len(feature_cols)}")

    # Prepare data
    X_train = train[feature_cols].copy()
    y_train = train[TARGET].copy()
    X_val   = val[feature_cols].copy()
    y_val   = val[TARGET].copy()
    X_test  = test[feature_cols].copy()
    y_test  = test[TARGET].copy()

    # Handle missing values — simple median imputation
    medians = X_train.median()
    for X in [X_train, X_val, X_test]:
        X.fillna(medians, inplace=True)

    # Standardise
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # ── Plain Linear Regression ──────────────────────────────────────
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)

    pred_val = lr.predict(X_val_s)
    pred_test = lr.predict(X_test_s)

    print("\n  Linear Regression (train → val → test):")
    report_metrics("LR — Validation", y_val, pred_val)
    lr_result = report_metrics("LR — Test", y_test, pred_test)

    # Coefficient magnitudes as rough importance
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coef": lr.coef_,
        "abs_coef": np.abs(lr.coef_),
    }).sort_values("abs_coef", ascending=False)

    print("\n  Top 10 LR coefficients (abs):")
    print(coef_df.head(10).to_string(index=False))

    # ── Ridge Regression (α tuned on validation) ─────────────────────
    print("\n  Ridge — tuning α on validation set:")
    best_ridge = None
    best_score = -np.inf

    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_s, y_train)
        score = ridge.score(X_val_s, y_val)
        print(f"    α={alpha:6.1f}  R²(val)={score:.4f}")

        if score > best_score:
            best_score = score
            best_ridge = deepcopy(ridge)

    pred_test_ridge = best_ridge.predict(X_test_s)
    print(f"\n  Best α = {best_ridge.alpha}")
    ridge_result = report_metrics("Ridge — Test", y_test, pred_test_ridge)

    # ── Plot coefficient comparison ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    top10 = coef_df.head(10)
    colors = ["coral" if c > 0 else "steelblue" for c in top10["coef"]]
    ax.barh(range(len(top10)), top10["coef"], color=colors, edgecolor="white")
    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels(top10["feature"])
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("Coefficient (standardised)")
    ax.set_title("Top 10 Linear Regression Coefficients")
    plt.tight_layout()
    save_figure(fig, "lr_coefficients.png", category="feature_importance")
    
    plt.close(fig)

    return lr_result, ridge_result


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Summary table
# ═══════════════════════════════════════════════════════════════════════════
def print_summary(results: list[dict]):
    """Print a formatted comparison table."""
    print("\n" + "=" * 60)
    print("Phase 3 — Summary")
    print("=" * 60)
    print(f"{'Model':<40s}  {'RMSE':>6s}  {'MAE':>6s}  {'Bias':>7s}")
    print("-" * 60)
    for r in results:
        print(f"{r['model']:<40s}  {r['rmse']:>6.3f}  {r['mae']:>6.3f}  {r['bias']:>+7.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def run_phase3(df: pd.DataFrame | None = None):
    """
    Execute Phase 3: compute all baselines and print comparison.
    """
    print("=" * 60)
    print("Phase 3 — Baseline Models")
    print("=" * 60)

    if df is None:
        df = load_features()

    train, val, test = tz_split(df)

    results = []
    results.append(raw_hrrr_baseline(test))
    log_law_result = log_law_baseline(test, train)

    if log_law_result:
        results.append(log_law_result)

    lr_result, ridge_result = linear_baseline(train, val, test)
    results.extend([lr_result, ridge_result])

    print_summary(results)

    print("\nPhase 3 complete. ✓")
    return results


if __name__ == "__main__":
    run_phase3()
