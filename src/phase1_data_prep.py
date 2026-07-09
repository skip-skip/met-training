"""
Phase 1 — Data Loading, Temporal Join & Exploratory Analysis
=============================================================

Loads the raw sensor_wind.csv, separates sensor observations from HRRR
forecasts, aggregates the 1-minute sensor data to hourly averages, selects
the best HRRR forecast per valid hour (shortest lead time), merges the two
sources, performs exploratory analysis, and saves the hourly dataset.

Run:
    conda activate windforecast
    python src/phase1_data_prep.py
"""

"""
Usage:
    python -m src.phase1_data_prep      (recommended — proper package import)
    python src/phase1_data_prep.py      (also works via sys.path hack)
"""

import sys
from pathlib import Path

# Allow direct `python src/phase1_data_prep.py` to work
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils import (
    RAW_DATA,
    PROCESSED,
    FIGURES_DIR,
    report_metrics,
    save_figure,
    TRAIN_END,
    VAL_END,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Load raw data
# ═══════════════════════════════════════════════════════════════════════════
def load_raw(path: Path = RAW_DATA) -> pd.DataFrame:
    """
    Read the CSV and parse timestamps.

    Returns
    -------
    DataFrame with columns described in sensor_wind_data_dictionary.md.
    """
    print("=" * 60)
    print("Phase 1 — Data Loading & Preparation")
    print("=" * 60)

    df = pd.read_csv(path)
    print(f"\nLoaded {len(df):,} rows ({df.memory_usage(deep=True).sum() / 1e6:.1f} MB)")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], format="ISO8601")
    df["hour_bucket"]   = df["timestamp_utc"].dt.floor("h")

    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Separate record types
# ═══════════════════════════════════════════════════════════════════════════
def split_records(df: pd.DataFrame):
    """Split the dataframe by record_type."""
    sensor = df[df["record_type"] == "sensor_obs"].copy()
    hrrr   = df[df["record_type"] == "hrrr_forecast"].copy()
    print(f"\n  Sensor observations  : {len(sensor):>8,}")
    print(f"  HRRR forecast rows   : {len(hrrr):>8,}")
    print(f"  Timerange            : {df['timestamp_utc'].min()}  →  {df['timestamp_utc'].max()}")
    return sensor, hrrr


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Hourly sensor aggregates
# ═══════════════════════════════════════════════════════════════════════════
def circular_mean(series: pd.Series) -> float:
    """Compute the circular (directional) mean in degrees (0-360)."""
    rad = np.radians(series.dropna())
    if len(rad) == 0:
        return np.nan
    return float(np.degrees(np.arctan2(
        np.mean(np.sin(rad)), np.mean(np.cos(rad))
    )) % 360)


def aggregate_sensor(sensor: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate 1-minute sensor readings to hourly statistics.

    Returns
    -------
    DataFrame with one row per hour bucket.
    """
    agg = sensor.groupby("hour_bucket").agg(
        obs_wind_speed_mean       = ("obs_wind_speed_ms", "mean"),
        obs_wind_speed_max        = ("obs_wind_speed_ms", "max"),
        obs_wind_speed_std        = ("obs_wind_speed_ms", "std"),
        obs_wind_speed_min        = ("obs_wind_speed_ms", "min"),
        obs_wind_direction_mean   = ("obs_wind_direction_deg", circular_mean),
        obs_air_temp_mean         = ("obs_air_temp_c", "mean"),
        obs_rh_mean               = ("obs_rh_pct", "mean"),
        obs_pressure_mean         = ("obs_pressure_pa", "mean"),
        obs_count                 = ("obs_wind_speed_ms", "count"),
    ).reset_index()

    print(f"\nHourly sensor aggregates : {len(agg):,} rows")
    print(f"Obs per hour — min={agg['obs_count'].min()}, "
          f"max={agg['obs_count'].max()}, "
          f"mean={agg['obs_count'].mean():.1f}")
    return agg


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Select best HRRR forecast per valid hour
# ═══════════════════════════════════════════════════════════════════════════
def select_hrrr_best(hrrr: pd.DataFrame) -> pd.DataFrame:
    """
    For each valid hour pick the single HRRR forecast row with the
    *shortest lead time* (smallest forecast_hour), breaking ties by
    preferring the most recent model run.

    This mimics an operational setting: use the newest available forecast.
    """
    hrrr["hrrr_forecast_hour"] = pd.to_numeric(hrrr["hrrr_forecast_hour"], errors="coerce")
    hrrr["hrrr_run_time_utc"]  = pd.to_datetime(hrrr["hrrr_run_time_utc"], format="ISO8601")

    best = (
        hrrr
        .sort_values(
            ["hour_bucket", "hrrr_forecast_hour", "hrrr_run_time_utc"],
            ascending=[True, True, False],
        )
        .groupby("hour_bucket")
        .first()
        .reset_index()
    )

    # Keep only HRRR columns (drop any sensor columns that leaked through)
    keep_cols = [c for c in best.columns if c.startswith("hrrr_") or c == "hour_bucket"]
    best = best[keep_cols]

    print(f"\nHRRR forecasts selected (one per hour) : {len(best):,}")
    return best


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Merge
# ═══════════════════════════════════════════════════════════════════════════
def merge_datasets(sensor_agg: pd.DataFrame, hrrr_best: pd.DataFrame) -> pd.DataFrame:
    """Inner-join the hourly sensor aggregates with the HRRR data."""
    hourly = pd.merge(sensor_agg, hrrr_best, on="hour_bucket", how="inner")
    print(f"\nMerged hourly dataset : {hourly.shape}")
    return hourly


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Exploratory Data Analysis
# ═══════════════════════════════════════════════════════════════════════════
def explore(hourly: pd.DataFrame):
    """
    Run summary statistics, check missing values, plot distributions,
    temporal patterns, HRRR-vs-obs scatter, and directional analysis.
    """
    # ── Summary stats ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("Exploratory Data Analysis")
    print("─" * 60)
    print("\nSummary statistics (hourly dataset):")
    print(hourly.describe().T.round(3).to_string())

    # ── Missing values ───────────────────────────────────────────────
    missing = hourly.isnull().sum()
    missing_pct = (missing / len(hourly) * 100).round(2)
    missing_df = pd.DataFrame({"n_missing": missing, "pct": missing_pct})
    has_missing = missing_df[missing_df["n_missing"] > 0].sort_values("n_missing", ascending=False)

    if len(has_missing):
        print(f"\nColumns with missing values ({len(has_missing)}):")
        print(has_missing.to_string())
    else:
        print("\nNo missing values found.")

    # ── Drop incomplete for metric computation ───────────────────────
    hourly_eval = hourly.dropna(subset=["obs_wind_speed_mean", "hrrr_wind10_ms"]).copy()
    print(f"\nComplete cases for evaluation: {len(hourly_eval)} / {len(hourly)}")

    # ── Target distribution ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(hourly["obs_wind_speed_mean"], bins=50, edgecolor="white", alpha=0.7)
    axes[0].set_xlabel("Hourly mean wind speed (m/s)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Target: Observed Wind Speed Distribution")

    axes[1].hist(hourly["hrrr_wind10_ms"], bins=50, edgecolor="white", alpha=0.7, color="orange")
    axes[1].set_xlabel("HRRR wind speed at 10 m (m/s)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("HRRR Wind Speed Distribution")

    plt.tight_layout()
    save_figure(fig, "target_distributions.png", category="eda")
    
    plt.close(fig)

    # ── Temporal patterns ────────────────────────────────────────────
    hourly["hour"]  = hourly["hour_bucket"].dt.hour
    hourly["month"] = hourly["hour_bucket"].dt.month

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    hourly.boxplot(column="obs_wind_speed_mean", by="hour", ax=axes[0])
    axes[0].set_title("Observed Wind Speed by Hour of Day")
    axes[0].set_xlabel("Hour (UTC)")
    axes[0].set_ylabel("Wind speed (m/s)")

    hourly.boxplot(column="obs_wind_speed_mean", by="month", ax=axes[1])
    axes[1].set_title("Observed Wind Speed by Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Wind speed (m/s)")

    fig.suptitle("")
    plt.tight_layout()
    save_figure(fig, "temporal_patterns.png", category="eda")
    
    plt.close(fig)

    # ── HRRR vs Obs scatter (hexbin) ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))

    hb = ax.hexbin(
        hourly["hrrr_wind10_ms"], hourly["obs_wind_speed_mean"],
        gridsize=40, cmap="Blues", mincnt=1,
    )
    plt.colorbar(hb, ax=ax, label="Count")

    lim = [0, max(hourly["hrrr_wind10_ms"].max(), hourly["obs_wind_speed_mean"].max()) + 1]
    ax.plot(lim, lim, "r--", lw=1, label="1:1")
    ax.plot(lim, [l - 1 for l in lim], "r:", lw=0.7, alpha=0.5, label="±1 m/s")
    ax.plot(lim, [l + 1 for l in lim], "r:", lw=0.7, alpha=0.5)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("HRRR wind speed at 10 m (m/s)")
    ax.set_ylabel("Observed wind speed at 22.1 m (m/s)")
    ax.set_title("HRRR vs Sensor: Hourly Means")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    plt.tight_layout()
    save_figure(fig, "hrrr_vs_obs_scatter.png", category="baseline")
    
    plt.close(fig)

    # ── Baseline metrics ─────────────────────────────────────────────
    print("\n--- Baseline: Raw HRRR wind10_ms vs observed ---")
    report_metrics("Raw HRRR (fh=0, best selection)",
                   hourly_eval["obs_wind_speed_mean"],
                   hourly_eval["hrrr_wind10_ms"])

    # Bias by wind speed bin
    bins   = [0, 2, 4, 6, 8, 12]
    labels = [f"{b}–{bins[i+1]}" for i, b in enumerate(bins[:-1])]
    hourly_eval["ws_bin"] = pd.cut(hourly_eval["obs_wind_speed_mean"], bins=bins, labels=labels)

    def _mean_error(g):
        return (g["obs_wind_speed_mean"] - g["hrrr_wind10_ms"]).mean()

    bias_by = hourly_eval.groupby("ws_bin", observed=True).apply(_mean_error, include_groups=False)
    count_by = hourly_eval.groupby("ws_bin", observed=True)["obs_wind_speed_mean"].count()
    bias_df = pd.DataFrame({"count": count_by, "mean_error": bias_by})

    print("\nBias by wind speed bin:")
    print(bias_df.round(3).to_string())

    # ── Wind direction ───────────────────────────────────────────────
    hourly["hrrr_wind_dir_10m"] = (
        np.degrees(np.arctan2(hourly["hrrr_u10_ms"], hourly["hrrr_v10_ms"])) % 360
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 4),
                              subplot_kw={"projection": "polar"})

    for ax, col, title in zip(
        axes,
        ["hrrr_wind_dir_10m", "obs_wind_direction_mean"],
        ["HRRR Wind Direction (10 m)", "Sensor Wind Direction (22.1 m)"],
    ):
        theta = np.radians(hourly[col].dropna())
        ax.hist(theta, bins=36, range=(0, 2 * np.pi),
                color="steelblue", alpha=0.7, edgecolor="white")
        ax.set_title(title, pad=20)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

    plt.tight_layout()
    save_figure(fig, "wind_direction_polar.png", category="eda")
    
    plt.close(fig)

    # ── Bias by direction ────────────────────────────────────────────
    dir_bins   = np.arange(0, 361, 30)
    dir_labels = [f"{d}–{d+30}" for d in dir_bins[:-1]]
    hourly_eval["dir_bin"] = pd.cut(
        hourly.loc[hourly_eval.index, "hrrr_wind_dir_10m"],
        bins=dir_bins, labels=dir_labels,
    )

    dir_err = hourly_eval.groupby("dir_bin", observed=True).apply(
        lambda g: (g["obs_wind_speed_mean"] - g["hrrr_wind10_ms"]).mean(),
        include_groups=False,
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    dir_err.plot(kind="bar", ax=ax, color="coral", edgecolor="white")
    ax.set_xlabel("HRRR Wind Direction (deg)")
    ax.set_ylabel("Mean Error (obs − HRRR), m/s")
    ax.set_title("HRRR Bias by Wind Direction")
    ax.axhline(0, color="black", lw=0.5)
    plt.tight_layout()
    save_figure(fig, "bias_by_direction.png", category="error_analysis")
    
    plt.close(fig)

    # ── Correlation matrix ───────────────────────────────────────────
    corr_cols = [
        "obs_wind_speed_mean", "obs_wind_speed_max", "obs_wind_speed_std",
        "obs_air_temp_mean", "obs_rh_mean", "obs_pressure_mean",
        "hrrr_wind10_ms", "hrrr_gust_ms", "hrrr_u10_ms", "hrrr_v10_ms",
        "hrrr_u80_ms", "hrrr_v80_ms",
        "hrrr_t2m_k", "hrrr_d2m_k", "hrrr_pressure_sfc_pa",
        "hrrr_pbl_height_m", "hrrr_friction_velocity_ms",
        "hrrr_dswrf_wm2", "hrrr_prate_kgm2s", "hrrr_total_cloud_pct",
    ]
    available = [c for c in corr_cols if c in hourly.columns]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(hourly[available].corr(), annot=False, cmap="RdBu_r",
                center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    save_figure(fig, "correlation_matrix.png", category="eda")
    
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# 7.  Save processed dataset
# ═══════════════════════════════════════════════════════════════════════════
def save_processed(hourly: pd.DataFrame, path: Path = PROCESSED):
    """Save the hourly merged dataset to parquet."""
    hourly.to_parquet(path, index=False)
    print(f"\nSaved hourly dataset → {path}")
    print(f"  Shape: {hourly.shape}")
    print(f"  Columns: {list(hourly.columns)}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def run_phase1():
    """Execute the full Phase 1 pipeline."""
    df      = load_raw()
    sensor, hrrr = split_records(df)
    sensor_agg = aggregate_sensor(sensor)
    hrrr_best  = select_hrrr_best(hrrr)
    hourly     = merge_datasets(sensor_agg, hrrr_best)

    explore(hourly)
    save_processed(hourly)

    print("\nPhase 1 complete. ✓")
    return hourly


if __name__ == "__main__":
    hourly = run_phase1()
