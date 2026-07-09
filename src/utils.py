"""
Shared constants, paths, and utility functions for the wind forecast post-processing pipeline.

All phases import from this module to maintain consistent paths and shared helpers.
"""

import os

# Prevent matplotlib from opening interactive windows (must be set before pyplot import)
os.environ["MPLBACKEND"] = "Agg"

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA      = PROJECT_ROOT / "input" / "sensor_wind.csv"
PROCESSED     = PROJECT_ROOT / "output" / "hourly_data.parquet"
FEATURES      = PROJECT_ROOT / "output" / "features.parquet"
FIGURES_DIR   = PROJECT_ROOT / "output" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Figure categories — each becomes a subdirectory under FIGURES_DIR
# ---------------------------------------------------------------------------
FIG_CATEGORIES = {
    "eda":                FIGURES_DIR / "eda",
    "baseline":           FIGURES_DIR / "baseline",
    "error_analysis":     FIGURES_DIR / "error_analysis",
    "feature_importance": FIGURES_DIR / "feature_importance",
    "model_comparison":   FIGURES_DIR / "model_comparison",
    "model_interpretation": FIGURES_DIR / "model_interpretation",
}

for d in FIG_CATEGORIES.values():
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SENSOR_HEIGHT     = 22.1   # metres AGL
HRRR_HEIGHT       = 10.0   # metres AGL — HRRR's 10 m wind level
VON_KARMAN        = 0.41   # von Kármán constant

TARGET            = "obs_wind_speed_mean"

# Temporal split boundaries (UTC)
TRAIN_END   = "2026-01-31"
VAL_END     = "2026-02-14"
# Test = rest after VAL_END

# Columns used as predictor candidates (Phase 2 will subset these)
HRRR_FEATURE_COLS = [
    "hrrr_wind10_ms", "hrrr_gust_ms",
    "hrrr_u10_ms",    "hrrr_v10_ms",
    "hrrr_u80_ms",    "hrrr_v80_ms",
    "hrrr_t2m_k",     "hrrr_d2m_k",
    "hrrr_pressure_sfc_pa",
    "hrrr_pbl_height_m",
    "hrrr_friction_velocity_ms",
    "hrrr_roughness_length_m",
    "hrrr_dswrf_wm2",
    "hrrr_prate_kgm2s",
    "hrrr_total_cloud_pct",
]

SENSOR_FEATURE_COLS = [
    "obs_air_temp_mean",
    "obs_rh_mean",
    "obs_pressure_mean",
    "obs_wind_direction_mean",
]


def report_metrics(name: str, y_true, y_pred) -> dict:
    """Compute RMSE, MAE, and mean error; print and return as a dict."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    bias = float(np.mean(y_true - y_pred))

    print(f"  {name:40s}  RMSE={rmse:.3f}  MAE={mae:.3f}  bias={bias:+.3f}")

    return {"model": name, "rmse": rmse, "mae": mae, "bias": bias}


def save_figure(fig, name: str, category: str = "eda"):
    """
    Save a matplotlib figure to a category subdirectory.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    name : str
        Filename (e.g. ``"target_distributions.png"``).
    category : str
        One of the keys in ``FIG_CATEGORIES``.
    """
    out = FIG_CATEGORIES.get(category, FIGURES_DIR)
    path = out / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")


def tz_split(df: pd.DataFrame, train_end: str = TRAIN_END, val_end: str = VAL_END):
    """
    Chronological (time-based) train / validation / test split.

    Automatically matches the timezone of the data's `hour_bucket` column
    so that naive vs. aware comparisons do not cause TypeError.
    """
    tz = df["hour_bucket"].dt.tz
    t_train = pd.Timestamp(train_end).tz_localize(tz)
    t_val   = pd.Timestamp(val_end).tz_localize(tz)

    train = df[df["hour_bucket"] <  t_train].copy()
    val   = df[(df["hour_bucket"] >= t_train) & (df["hour_bucket"] < t_val)].copy()
    test  = df[df["hour_bucket"] >= t_val].copy()
    return train, val, test
