"""
Phase 5 — Comprehensive Evaluation & Visualisation
====================================================

Brings together all models (baselines + tree models), computes % RMSE
improvement over raw HRRR, and produces a dashboard of diagnostic plots:

- Summary metrics table
- Predicted-vs-actual scatter (one panel per model)
- Time-series zoom (2-week window)
- Residuals by wind speed, hour-of-day, wind direction
- Error distribution histogram

Run:
    python -m src.phase5_evaluation
"""

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from copy import deepcopy

import xgboost as xgb
import lightgbm as lgb

from src.utils import (
    FEATURES,
    FIGURES_DIR,
    TARGET,
    SENSOR_HEIGHT,
    HRRR_HEIGHT,
    report_metrics,
    save_figure,
    tz_split,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Load & prepare
# ═══════════════════════════════════════════════════════════════════════════
def load_features(path=FEATURES):
    df = pd.read_parquet(path)
    print(f"Loaded: {df.shape}")
    return df


# (split uses tz_split from utils)


def _get_features(df):
    skip = {
        "hour_bucket", TARGET, "obs_wind_speed_max", "obs_wind_speed_std",
        "obs_wind_speed_min", "obs_count", "hour", "month",
        "hrrr_run_time_utc", "hrrr_forecast_hour", "ws_bin", "dir_bin",
        "hrrr_wind_dir_10m", "hrrr_wind_dir_80m",
    }
    return [c for c in df.columns if c not in skip]


def prepare_data(train, val, test, features):
    train = train.iloc[24:].copy()
    val   = val.iloc[24:].copy() if len(val) > 24 else val
    test  = test.iloc[24:].copy() if len(test) > 24 else test

    X_train = train[features].fillna(train[features].median())
    y_train = train[TARGET]
    X_val   = val[features].fillna(train[features].median())
    y_val   = val[TARGET]
    X_test  = test[features].fillna(train[features].median())
    y_test  = test[TARGET]

    return X_train, y_train, X_val, y_val, X_test, y_test, train, val, test


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Train all models
# ═══════════════════════════════════════════════════════════════════════════
def train_all_models(train, val, test):
    """Train LR, Ridge, XGBoost, LightGBM; return dict of {name: preds}."""
    print("Training all models ...\n")
    features = _get_features(train)
    X_train, y_train, X_val, y_val, X_test, y_test, _, _, _ = prepare_data(
        train, val, test, features,
    )

    # Align test dataframe to match the reduced index after dropping lag rows
    test_aligned = test.loc[X_test.index].copy()
    y_test_aligned = y_test  # already aligned

    predictions = {}

    # ── Raw HRRR ─────────────────────────────────────────────────────
    predictions["Raw HRRR"] = test_aligned["hrrr_wind10_ms"].values

    # ── Log-Law ──────────────────────────────────────────────────────
    u10    = test_aligned["hrrr_wind10_ms"].values
    ustar  = test_aligned["hrrr_friction_velocity_ms"].values
    z0     = test_aligned["hrrr_roughness_length_m"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            (ustar > 0) & (z0 > 0) & (u10 > 0),
            np.log(SENSOR_HEIGHT / z0) / np.log(HRRR_HEIGHT / z0),
            np.nan,
        )
        ratio = np.clip(ratio, 0.5, 2.0)
    predictions["Log-Law"] = u10 * ratio

    # ── Linear Regression ────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    predictions["Linear Regression"] = lr.predict(X_test_s)

    # ── Ridge ────────────────────────────────────────────────────────
    best_ridge, best_score = None, -np.inf
    for alpha in [0.1, 1, 10, 100, 1000]:
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_s, y_train)
        score = ridge.score(scaler.transform(X_val), y_val)
        if score > best_score:
            best_score = score
            best_ridge = deepcopy(ridge)
    predictions["Ridge"] = best_ridge.predict(X_test_s)

    # ── XGBoost ──────────────────────────────────────────────────────
    best_xgb, best_rmse_xgb = None, np.inf
    for depth in [3, 5, 7]:
        for lr in [0.02, 0.05, 0.1]:
            model = xgb.XGBRegressor(
                n_estimators=1000, max_depth=depth, learning_rate=lr,
                subsample=0.8, colsample_bytree=0.8,
                early_stopping_rounds=50, eval_metric="rmse",
                verbosity=0, random_state=42,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
            if rmse < best_rmse_xgb:
                best_rmse_xgb = rmse
                best_xgb = deepcopy(model)
    predictions["XGBoost"] = best_xgb.predict(X_test)

    # ── LightGBM ─────────────────────────────────────────────────────
    best_lgb, best_rmse_lgb = None, np.inf
    for leaves in [15, 31, 63]:
        for lr in [0.02, 0.05, 0.1]:
            model = lgb.LGBMRegressor(
                n_estimators=1000, num_leaves=leaves, learning_rate=lr,
                subsample=0.8, colsample_bytree=0.8,
                early_stopping_rounds=50, objective="rmse",
                verbosity=-1, random_state=42,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      eval_metric="rmse",
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
            rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
            if rmse < best_rmse_lgb:
                best_rmse_lgb = rmse
                best_lgb = deepcopy(model)
    predictions["LightGBM"] = best_lgb.predict(X_test)

    # Pick the better tree model for SHAP
    test_rmse_xgb = float(np.sqrt(mean_squared_error(y_test, predictions["XGBoost"])))
    test_rmse_lgb = float(np.sqrt(mean_squared_error(y_test, predictions["LightGBM"])))
    if test_rmse_xgb < test_rmse_lgb:
        best_model = best_xgb
    else:
        best_model = best_lgb

    return predictions, y_test_aligned, test_aligned, best_model, X_test, features


# ═══════════════════════════════════════════════════════════════════════════
# 3f.  SHAP transition plot
# ═══════════════════════════════════════════════════════════════════════════
def _find_windows(roll_delta, n_windows, window_hours, raw_preds, mode="max"):
    """Find top `n_windows` non-overlapping windows maximizing or minimizing total delta.
    
    Windows with any NaN in raw_preds are excluded from consideration.
    """
    n_test = len(roll_delta)
    invalid = -np.inf if mode == "max" else np.inf
    scored = np.full(n_test, invalid)
    for i in range(n_test - window_hours + 1):
        window_raw = raw_preds[i:i + window_hours]
        if not np.any(pd.isna(window_raw)):
            scored[i] = roll_delta.iloc[i:i + window_hours].sum()

    starts = []
    for _ in range(n_windows):
        idx = int(np.argmax(scored) if mode == "max" else np.argmin(scored))
        if np.isinf(scored[idx]):
            break
        starts.append(idx)
        scored[max(0, idx - window_hours):idx + window_hours] = invalid
    return starts


def _plot_shap_window(ax1, ax2, dates_slice, obs_slice, raw_slice, pred_slice,
                      shap_slice, base_value, global_top, other_cols, title):
    """Draw the SHAP decomposition for a single window on provided axes."""
    # ── Upper panel: time series ─────────────────────────────────────
    ax1.plot(dates_slice, obs_slice, color="#1a1a1a", lw=2.0, label="Observed")
    ax1.plot(dates_slice, raw_slice, color="#E74C3C", lw=1.2, alpha=0.6, label="Raw HRRR")
    ax1.plot(dates_slice, pred_slice, color="#2ECC71", lw=1.5, label="Best model")
    ax1.set_ylabel("Wind speed (m/s)")
    ax1.legend(loc="upper right", ncol=3)
    ax1.set_title(title)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:%M"))
    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=12))

    # ── Lower panel: stacked SHAP contributions ──────────────────────
    contribs = shap_slice[global_top].values
    other_sum = (shap_slice[other_cols].sum(axis=1).values
                 if other_cols else np.zeros(contribs.shape[0]))

    n_hours = len(shap_slice)
    x_pos = np.arange(n_hours)
    total_dev = contribs.sum(axis=1) + other_sum
    y_max = max(abs(total_dev.max()), abs(total_dev.min())) * 1.15

    bottom = np.zeros(n_hours)
    colors = plt.cm.Set2(np.linspace(0, 1, len(global_top) + 1))

    for i, feat in enumerate(global_top):
        vals = contribs[:, i]
        ax2.bar(x_pos, vals, bottom=bottom, width=0.8,
                color=colors[i], edgecolor="white", lw=0.3, label=feat)
        bottom += vals

    if other_cols:
        ax2.bar(x_pos, other_sum, bottom=bottom, width=0.8,
                color=colors[-1], edgecolor="white", lw=0.3,
                label=f"Other ({len(other_cols)})")

    ax2.plot(x_pos, pred_slice - base_value, color="#1a1a1a", lw=1.5,
             marker=".", markersize=4, label="Pred dev from base")
    ax2.axhline(0, color="gray", lw=0.5)
    ax2.set_ylabel("SHAP contribution (m/s)")
    ax2.set_xlabel("Hour in window")
    ax2.set_ylim(-y_max, y_max)
    ax2.legend(loc="lower right", ncol=3, fontsize=7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(range(n_hours), fontsize=7)


def shap_transition_plot(model, X_test, features, test, y_test, predictions, top_k=5):
    """
    Find the two most rapid and two most stable 72-hour windows in the
    test set and plot a SHAP decomposition for each.
    """
    try:
        import shap
    except ImportError:
        print("\n  SHAP not installed — skipping transition plot")
        return

    # Rolling 3-hour absolute change in observed wind
    y_obs = y_test.copy()
    roll_delta = pd.Series(y_obs).diff().abs().rolling(3).sum()
    roll_delta = roll_delta.fillna(0)

    window_hours = 72

    raw_preds = predictions["Raw HRRR"]

    # Find transition (high change) and stable (low change) windows
    trans_starts = _find_windows(roll_delta, 2, window_hours, raw_preds, mode="max")
    stable_starts = _find_windows(roll_delta, 2, window_hours, raw_preds, mode="min")

    print(f"\n  Computing SHAP for transition/stable plots ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    base_value = explainer.expected_value
    shap_df = pd.DataFrame(shap_values, columns=features, index=X_test.index)

    # Global top features by mean |SHAP|
    global_top = shap_df.abs().mean().sort_values(ascending=False).head(top_k).index.tolist()
    other_cols = [c for c in features if c not in global_top]

    test_dates = test["hour_bucket"].values

    for series_label, starts in [("transition", trans_starts), ("stable", stable_starts)]:
        for win_idx, start in enumerate(starts):
            end = start + window_hours
            sl = slice(start, end)

            dates_slice = test_dates[sl]
            obs_slice = y_obs[sl]
            pred_slice = model.predict(X_test.iloc[sl])
            raw_slice = raw_preds[sl]
            shap_slice = shap_df.iloc[sl]

            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(16, 7),
                gridspec_kw={"height_ratios": [1, 1.2]},
            )

            title = (
                f"SHAP — {series_label.title()} Window {win_idx + 1} "
                f"({pd.Timestamp(dates_slice[0]):%m/%d %H:%M} – "
                f"{pd.Timestamp(dates_slice[-1]):%m/%d %H:%M})"
            )
            _plot_shap_window(ax1, ax2, dates_slice, obs_slice, raw_slice,
                              pred_slice, shap_slice, base_value,
                              global_top, other_cols, title)

            plt.tight_layout()
            save_figure(fig, f"shap_{series_label}_window_{win_idx + 1}.png",
                        category="model_interpretation")
            plt.close(fig)

    print(f"  Saved SHAP transition & stable plots")


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Evaluation dashboard
# ═══════════════════════════════════════════════════════════════════════════
def build_dashboard(predictions, y_test, test, best_model=None, X_test=None, features=None):
    """
    Produces figures and a final metrics table saved as CSV + JSON.
    """
    # ── 3a. Summary table ────────────────────────────────────────────
    rows = []
    for name, preds in predictions.items():
        valid = pd.notna(preds) & pd.notna(y_test) & ~np.isinf(preds)
        if valid.sum() == 0:
            continue
        r = report_metrics(name, y_test[valid], preds[valid])
        rows.append(r)

    summary = pd.DataFrame(rows)
    summary["improvement_pct"] = (
        (summary["rmse"].iloc[0] - summary["rmse"]) / summary["rmse"].iloc[0] * 100
    )
    summary = summary.sort_values("rmse")

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON (Test Set)")
    print("=" * 70)
    print(f"{'Model':<30s}  {'RMSE':>6s}  {'MAE':>6s}  {'Bias':>7s}  {'%Imprv':>7s}")
    print("-" * 60)
    for _, r in summary.iterrows():
        print(f"{r['model']:<30s}  {r['rmse']:>6.3f}  {r['mae']:>6.3f}  "
              f"{r['bias']:>+7.3f}  {r['improvement_pct']:>+6.1f}%")

    summary.to_csv(FIGURES_DIR / "model_comparison.csv", index=False)
    summary.to_json(FIGURES_DIR / "model_comparison.json", orient="records")
    print(f"\nSaved comparison -> {FIGURES_DIR / 'model_comparison.csv'}")

    best_model_name = summary.iloc[0]["model"]
    best_preds = predictions[best_model_name]
    print(f"\nBest model: {best_model_name} "
          f"(RMSE={summary.iloc[0]['rmse']:.3f}, "
          f"improvement={summary.iloc[0]['improvement_pct']:+.1f}%)")

    # ── 3b. Predicted vs actual scatter · one panel per model ────────
    n_models = len(predictions)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for ax, (name, preds) in zip(axes, predictions.items()):
        valid = pd.notna(preds) & pd.notna(y_test) & ~np.isinf(preds)
        ax.hexbin(y_test[valid], preds[valid], gridsize=30, cmap="Blues", mincnt=1)
        lim = [0, max(y_test.max(), preds[valid].max()) + 1]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Observed (m/s)")
        ax.set_ylabel("Predicted (m/s)")
        ax.set_title(name)
        ax.set_aspect("equal")

    # Hide unused axes
    for ax in axes[len(predictions):]:
        ax.set_visible(False)

    plt.suptitle("Predicted vs Actual — All Models", fontsize=14)
    plt.tight_layout()
    save_figure(fig, "all_models_scatter.png", category="model_comparison")
    
    plt.close(fig)

    # ── 3c. Time-series zoom (first 2 weeks of test) ────────────────
    test_dates = test["hour_bucket"].values[:14 * 24]  # 2 weeks
    y_test_vals = y_test[:14 * 24]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(test_dates, y_test_vals, color="#1a1a1a", lw=2.0, label="Observed")
    ax.plot(test_dates, predictions["Raw HRRR"][:14 * 24],
            color="#3554F3", lw=1.2, alpha=0.6, label="Raw HRRR")
    ax.plot(test_dates, predictions["Linear Regression"][:14 * 24],
            color="#E67E22", lw=1.2, alpha=0.7, label="Linear Regression")
    ax.plot(test_dates, predictions[best_model_name][:14 * 24],
            color="#2ECC71", lw=1.5, label=best_model_name)
    ax.set_ylabel("Wind speed (m/s)")
    ax.set_title(f"Time Series — Observed vs Models (first 2 weeks of test)")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    plt.xticks(rotation=45)
    plt.tight_layout()
    save_figure(fig, "time_series_zoom.png", category="model_comparison")
    
    plt.close(fig)

    # ── 3d. Residuals by wind speed bin ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)

    for ax, (name, preds) in zip(axes, [
        ("Raw HRRR", predictions["Raw HRRR"]),
        (best_model_name, predictions[best_model_name]),
    ]):
        valid = pd.notna(preds) & pd.notna(y_test) & ~np.isinf(preds)
        res = y_test[valid] - preds[valid]
        obs = y_test[valid]

        bins = [0, 2, 4, 6, 8, 12]
        labels = [f"{b}–{bins[i+1]}" for i, b in enumerate(bins[:-1])]
        bin_idx = np.digitize(obs, bins) - 1
        bin_idx = np.clip(bin_idx, 0, len(labels) - 1)

        res_by_bin = pd.DataFrame({"bin": [labels[i] for i in bin_idx], "res": res})
        res_by_bin.boxplot(column="res", by="bin", ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Wind speed bin (m/s)")
        ax.set_ylabel("Residual (obs − pred, m/s)")
        ax.axhline(0, color="black", lw=0.5)

    fig.suptitle("Residuals by Wind Speed Bin", fontsize=14)
    plt.tight_layout()
    save_figure(fig, "residuals_by_ws_bin.png", category="error_analysis")
    
    plt.close(fig)

    # ── 3e. Error distribution ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(y_test - predictions["Raw HRRR"], bins=60, alpha=0.5,
            color="orange", edgecolor="white", label="Raw HRRR")
    ax.hist(y_test - predictions[best_model_name], bins=60, alpha=0.6,
            color="steelblue", edgecolor="white", label=best_model_name)
    ax.set_xlabel("Error (obs − pred, m/s)")
    ax.set_ylabel("Count")
    ax.set_title("Error Distribution — Best Model vs Raw HRRR")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "error_distribution.png", category="error_analysis")
    
    plt.close(fig)

    # ── 3f. SHAP transition plot (rapid change windows) ──────────────
    if best_model is not None and X_test is not None and features is not None:
        shap_transition_plot(best_model, X_test, features, test, y_test, predictions)

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def run_phase5(df: pd.DataFrame | None = None):
    """
    Execute Phase 5: train all models, produce evaluation figures and table.
    """
    print("=" * 60)
    print("Phase 5 — Comprehensive Evaluation")
    print("=" * 60)

    if df is None:
        df = load_features()

    train, val, test = tz_split(df)

    predictions, y_test, test, best_model, X_test, features = train_all_models(train, val, test)
    summary = build_dashboard(predictions, y_test, test, best_model, X_test, features)

    print("\nPhase 5 complete.")
    return summary


if __name__ == "__main__":
    run_phase5()
