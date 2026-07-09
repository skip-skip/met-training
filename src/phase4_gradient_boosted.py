"""
Phase 4 — Gradient Boosted Tree Models (XGBoost / LightGBM)
=============================================================

Trains and evaluates gradient-boosted regression trees for wind speed
prediction.  These models naturally handle:

- Non-linear feature interactions (e.g. stability × wind speed)
- Missing values (XGBoost learns a default direction; LightGBM does too)
- Mixed data types without scaling

Hyperparameters are manually tuned on the validation set, then the best
model is scored on the held-out test set.

SHAP values are computed for the best model to explain predictions.

Run:
    python -m src.phase4_gradient_boosted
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

from sklearn.metrics import mean_absolute_error, mean_squared_error

import xgboost as xgb
import lightgbm as lgb

from src.utils import (
    FEATURES,
    TARGET,
    report_metrics,
    save_figure,
    tz_split,
)

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Load & prepare
# ═══════════════════════════════════════════════════════════════════════════
def load_features(path: Path = FEATURES) -> pd.DataFrame:
    df = pd.read_parquet(path)
    print(f"Loaded feature matrix: {df.shape}")
    return df


# (split uses tz_split from utils)


def _get_features(df: pd.DataFrame) -> list[str]:
    """Identify feature columns (exclude target, metadata, leaking cols)."""
    skip = {
        "hour_bucket", TARGET, "obs_wind_speed_max", "obs_wind_speed_std",
        "obs_wind_speed_min", "obs_count", "hour", "month",
        "hrrr_run_time_utc", "hrrr_forecast_hour", "ws_bin", "dir_bin",
        "hrrr_wind_dir_10m", "hrrr_wind_dir_80m",
    }
    # Keep lag features but note they create boundary leakage — handled by
    # dropping first 24 rows of each split.
    return [c for c in df.columns if c not in skip]


def prepare_data(train, val, test, features):
    """
    Impute missing values (median from train) and return arrays.
    Drop first 24 rows of each split to avoid lag-leakage at boundaries.
    """
    train = train.iloc[24:].copy()
    val   = val.iloc[24:].copy() if len(val) > 24 else val.copy()
    test  = test.iloc[24:].copy() if len(test) > 24 else test.copy()

    X_train = train[features].copy()
    y_train = train[TARGET].copy()
    X_val   = val[features].copy()
    y_val   = val[TARGET].copy()
    X_test  = test[features].copy()
    y_test  = test[TARGET].copy()

    medians = X_train.median()
    for X in [X_train, X_val, X_test]:
        X.fillna(medians, inplace=True)

    return X_train, y_train, X_val, y_val, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════
# 2.  XGBoost
# ═══════════════════════════════════════════════════════════════════════════
def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train XGBoost with early stopping.  Manual grid over max_depth and
    learning_rate; other params kept at sensible defaults.
    """
    print("\n" + "─" * 60)
    print("XGBoost")
    print("─" * 60)

    best_model = None
    best_rmse  = np.inf
    best_params = {}

    for max_depth in [3, 5, 7]:
        for lr in [0.02, 0.05, 0.1]:
            model = xgb.XGBRegressor(
                n_estimators       = 1000,
                max_depth          = max_depth,
                learning_rate      = lr,
                subsample          = 0.8,
                colsample_bytree   = 0.8,
                early_stopping_rounds = 50,
                eval_metric        = "rmse",
                verbosity          = 0,
                random_state       = 42,
            )
            model.fit(
                X_train, y_train,
                eval_set = [(X_val, y_val)],
                verbose  = False,
            )
            pred = model.predict(X_val)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred)))

            print(f"  depth={max_depth}, lr={lr:.2f}  "
                  f"best_iter={model.best_iteration}  "
                  f"val_RMSE={rmse:.3f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = deepcopy(model)
                best_params = {"max_depth": max_depth, "lr": lr}

    print(f"\n  Best params: {best_params}  (val_RMSE={best_rmse:.3f})")

    pred_test = best_model.predict(X_test)
    result = report_metrics("XGBoost — Test", y_test, pred_test)

    return best_model, result


# ═══════════════════════════════════════════════════════════════════════════
# 3.  LightGBM
# ═══════════════════════════════════════════════════════════════════════════
def train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train LightGBM with early stopping.
    """
    print("\n" + "─" * 60)
    print("LightGBM")
    print("─" * 60)

    best_model = None
    best_rmse  = np.inf
    best_params = {}

    for num_leaves in [15, 31, 63]:
        for lr in [0.02, 0.05, 0.1]:
            model = lgb.LGBMRegressor(
                n_estimators        = 1000,
                num_leaves          = num_leaves,
                max_depth           = -1,
                learning_rate       = lr,
                subsample           = 0.8,
                colsample_bytree    = 0.8,
                early_stopping_rounds = 50,
                objective           = "rmse",
                verbosity           = -1,
                random_state        = 42,
            )
            model.fit(
                X_train, y_train,
                eval_set      = [(X_val, y_val)],
                eval_metric   = "rmse",
                callbacks     = [lgb.early_stopping(50), lgb.log_evaluation(0)],
            )
            pred = model.predict(X_val)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred)))

            print(f"  leaves={num_leaves}, lr={lr:.2f}  "
                  f"best_iter={model.best_iteration_}  "
                  f"val_RMSE={rmse:.3f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = deepcopy(model)
                best_params = {"num_leaves": num_leaves, "lr": lr}

    print(f"\n  Best params: {best_params}  (val_RMSE={best_rmse:.3f})")

    pred_test = best_model.predict(X_test)
    result = report_metrics("LightGBM — Test", y_test, pred_test)

    return best_model, result


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Feature importance (SHAP)
# ═══════════════════════════════════════════════════════════════════════════
def shap_analysis(model, X_test, features, model_name: str):
    """
    Compute and plot SHAP values for the best XGBoost model.

    SHAP (SHapley Additive exPlanations) attributes each feature's
    contribution to every prediction, giving both global importance
    and directionality.
    """
    try:
        import shap
    except ImportError:
        print("\n  SHAP not installed — run: pip install shap")
        return

    print(f"\n  Computing SHAP values for {model_name} ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Summary plot (beeswarm)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_test, feature_names=features,
        show=False, max_display=15,
    )
    plt.tight_layout()
    save_figure(fig, f"shap_summary_{model_name.lower().replace(' ', '_')}.png", category="feature_importance")
    
    plt.close(fig)

    # Bar plot
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.summary_plot(
        shap_values, X_test, feature_names=features,
        plot_type="bar", show=False, max_display=15,
    )
    plt.tight_layout()
    save_figure(fig, f"shap_importance_{model_name.lower().replace(' ', '_')}.png", category="feature_importance")
    
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Summary
# ═══════════════════════════════════════════════════════════════════════════
def print_summary(results: list[dict]):
    """Print formatted comparison."""
    print("\n" + "=" * 60)
    print("Phase 4 — Summary (Test Set)")
    print("=" * 60)
    print(f"{'Model':<30s}  {'RMSE':>6s}  {'MAE':>6s}")
    print("-" * 45)
    for r in results:
        print(f"{r['model']:<30s}  {r['rmse']:>6.3f}  {r['mae']:>6.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def run_phase4(df: pd.DataFrame | None = None):
    """Execute Phase 4: train XGBoost & LightGBM, evaluate, explain."""
    print("=" * 60)
    print("Phase 4 — Gradient Boosted Trees")
    print("=" * 60)

    if df is None:
        df = load_features()

    train, val, test = tz_split(df)
    features = _get_features(df)
    print(f"  Features used: {len(features)}")

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(
        train, val, test, features,
    )

    xgb_model, xgb_result  = train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test)
    lgb_model, lgb_result  = train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test)

    # Which tree model was better?
    results = [xgb_result, lgb_result]
    print_summary(results)

    # SHAP on whichever performed better on test
    best_tree_name = min(results, key=lambda r: r["rmse"])["model"]
    best_tree_model = xgb_model if "XGB" in best_tree_name else lgb_model

    shap_analysis(best_tree_model, X_test, features, best_tree_name)

    print("\nPhase 4 complete. ✓")
    return results


if __name__ == "__main__":
    run_phase4()
