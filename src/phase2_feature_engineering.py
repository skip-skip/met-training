"""
Phase 2 — Feature Engineering
==============================

Builds the feature matrix from the hourly merged dataset:

- HRRR direct fields
- Meteorologically derived features (wind direction from U/V, wind profile,
  stability proxies, turbulence intensity)
- Cyclic time features (hour-of-day, day-of-year)
- Lagged observations (persistence)

Saves the feature matrix and target vector for modeling.

Run:
    python -m src.phase2_feature_engineering
"""

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings

import numpy as np
import pandas as pd

from src.utils import (
    PROCESSED,
    FEATURES,
    TARGET,
    HRRR_FEATURE_COLS,
    SENSOR_FEATURE_COLS,
    tz_split,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 35)


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Load processed hourly data
# ═══════════════════════════════════════════════════════════════════════════
def load_hourly(path: Path = PROCESSED) -> pd.DataFrame:
    """Load the hourly merged dataset produced by Phase 1."""
    df = pd.read_parquet(path)
    print(f"Loaded hourly data: {df.shape}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Meteorologically derived features
# ═══════════════════════════════════════════════════════════════════════════
def add_met_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features with physical / meteorological motivation.

    Wind direction
    ~~~~~~~~~~~~~~
    Compute the meteorological wind direction (0° = from north, clockwise)
    from the U (eastward) and V (northward) components provided by HRRR.

    Wind profile / shear
    ~~~~~~~~~~~~~~~~~~~~
    The sensor sits at 22.1 m while HRRR's primary wind is at 10 m.
    The 80 m U/V components give information about the vertical wind profile.
    The ratio of 80 m speed to 10 m speed is a simple shape descriptor:
      - > 1  → normal boundary-layer profile (speed increases with height)
      - ≈ 1  → well-mixed layer
      - < 1  → low-level jet or unusual profile

    Stability proxies
    ~~~~~~~~~~~~~~~~~
    Dewpoint depression (t2m − d2m) is a surrogate for atmospheric stability:
      - Small difference   → near-saturated air, likely stable / cloudy
      - Large difference   → dry air, likely unstable (convective mixing)

    Turbulence
    ~~~~~~~~~~
    Gust / mean-wind ratio (gust factor) is a rough measure of turbulence
    intensity.  Higher values → more gusty / turbulent conditions.
    """
    # Wind direction from U/V
    df["hrrr_wind_dir_10m"] = (
        np.degrees(np.arctan2(df["hrrr_u10_ms"], df["hrrr_v10_ms"])) % 360
    )
    df["hrrr_wind_dir_80m"] = (
        np.degrees(np.arctan2(df["hrrr_u80_ms"], df["hrrr_v80_ms"])) % 360
    )

    # Wind speed at 80 m
    df["hrrr_wind_speed_80m"] = np.sqrt(
        df["hrrr_u80_ms"] ** 2 + df["hrrr_v80_ms"] ** 2
    )

    # Wind shear (80 m minus 10 m)
    df["u_shear"]   = df["hrrr_u80_ms"] - df["hrrr_u10_ms"]
    df["v_shear"]   = df["hrrr_v80_ms"] - df["hrrr_v10_ms"]
    df["shear_ratio"] = df["hrrr_wind_speed_80m"] / df["hrrr_wind10_ms"].replace(0, np.nan)

    # Stability — dewpoint depression
    df["dewpoint_depression_K"] = df["hrrr_t2m_k"] - df["hrrr_d2m_k"]

    # Turbulence — gust factor
    df["gust_factor"] = df["hrrr_gust_ms"] / df["hrrr_wind10_ms"].replace(0, np.nan)

    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Cyclic time features
# ═══════════════════════════════════════════════════════════════════════════
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode cyclical temporal features with sine/cosine transforms so that
    midnight (0) and 23:00 are treated as close together, and similarly
    for day-of-year (Dec 31 ↔ Jan 1).
    """
    hour = df["hour_bucket"].dt.hour
    doy  = df["hour_bucket"].dt.dayofyear

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    df["doy_sin"]  = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"]  = np.cos(2 * np.pi * doy / 365.25)

    df["month"]    = df["hour_bucket"].dt.month.astype(int)
    df["is_daytime"] = ((hour >= 6) & (hour < 18)).astype(int)

    return df


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Lagged observations (persistence)
# ═══════════════════════════════════════════════════════════════════════════
def add_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add previous-hour and previous-day observed wind speeds.

    WARNING: creates temporal leakage across the train/val/test boundary.
    We handle this by computing lags *within* each fold during modelling,
    or by dropping lagged rows near split boundaries.  For now we compute
    them globally and will drop overlapping rows during cross-validation.

    Returns a sorted DataFrame with lags.
    """
    df = df.sort_values("hour_bucket").reset_index(drop=True)

    df["obs_lag_1h"]  = df[TARGET].shift(1)
    df["obs_lag_2h"]  = df[TARGET].shift(2)
    df["obs_lag_24h"] = df[TARGET].shift(24)

    return df


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Assemble full feature matrix
# ═══════════════════════════════════════════════════════════════════════════
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps."""
    df = add_met_features(df)
    df = add_time_features(df)
    df = add_lagged_features(df)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Train / validation / test split (temporal)
# ═══════════════════════════════════════════════════════════════════════════
# Uses tz_split() from utils.py — see that function for details.


# ═══════════════════════════════════════════════════════════════════════════
# 7.  Save feature matrix
# ═══════════════════════════════════════════════════════════════════════════
def save_features(feature_df: pd.DataFrame, path: Path = FEATURES):
    """Save the feature matrix to parquet."""
    feature_df.to_parquet(path, index=False)
    print(f"\nSaved feature matrix → {path}")
    print(f"  Shape: {feature_df.shape}")
    print(f"  Columns ({len(feature_df.columns)}):")
    for c in feature_df.columns:
        print(f"    {c}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def run_phase2(df: pd.DataFrame | None = None):
    """Execute Phase 2: feature engineering + split."""
    print("=" * 60)
    print("Phase 2 — Feature Engineering")
    print("=" * 60)

    if df is None:
        df = load_hourly()

    df = build_features(df)
    train, val, test = tz_split(df)
    print(f"\nTemporal split:")
    print(f"  Train      : {train['hour_bucket'].min()}  →  {train['hour_bucket'].max()}  ({len(train):,} rows)")
    print(f"  Validation : {val['hour_bucket'].min()}  →  {val['hour_bucket'].max()}  ({len(val):,} rows)")
    print(f"  Test       : {test['hour_bucket'].min()}  →  {test['hour_bucket'].max()}  ({len(test):,} rows)")
    save_features(df)

    print("\nPhase 2 complete. ✓")
    return df, train, val, test


if __name__ == "__main__":
    run_phase2()
