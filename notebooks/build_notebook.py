import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (windforecast)",
        "language": "python",
        "name": "windforecast"
    },
    "language_info": {"name": "python", "version": "3.14.6"}
}
cells = []

# Helper to build code cell text without quoting issues
def code(source):
    # source is a list of strings that get concatenated
    cells.append(nbf.v4.new_code_cell(source))

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

md("**Wind Forecast Post-Processing**  \nPhase 1: Data Loading, Temporal Join, and EDA  \n---")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = r"input/sensor_wind.csv"
OUTPUT_PATH = r"output/hourly_data.parquet"
FIGURES_PATH = r"output/figures"
os.makedirs(FIGURES_PATH, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
print("Imports OK")""")

code("""df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")""")

code("""df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], format="ISO8601")
df["hour_bucket"] = df["timestamp_utc"].dt.floor("h")

sensor = df[df["record_type"] == "sensor_obs"].copy()
hrrr = df[df["record_type"] == "hrrr_forecast"].copy()

print(f"Sensor obs: {len(sensor):,}")
print(f"HRRR forecasts: {len(hrrr):,}")
ts_min = df["timestamp_utc"].min()
ts_max = df["timestamp_utc"].max()
print(f"Timestamp range: {ts_min}  ->  {ts_max}")""")

md("### Step 3: Compute hourly sensor aggregates\nAverage the ~60 1-min observations within each hour bucket.")

code("""def circular_mean(series):
    rad = np.radians(series.dropna())
    return np.degrees(np.arctan2(
        np.mean(np.sin(rad)), np.mean(np.cos(rad))
    )) % 360

sensor_agg = sensor.groupby("hour_bucket").agg(
    obs_wind_speed_mean=("obs_wind_speed_ms", "mean"),
    obs_wind_speed_max=("obs_wind_speed_ms", "max"),
    obs_wind_speed_std=("obs_wind_speed_ms", "std"),
    obs_wind_speed_min=("obs_wind_speed_ms", "min"),
    obs_wind_direction_mean=("obs_wind_direction_deg", circular_mean),
    obs_air_temp_mean=("obs_air_temp_c", "mean"),
    obs_rh_mean=("obs_rh_pct", "mean"),
    obs_pressure_mean=("obs_pressure_pa", "mean"),
    obs_count=("obs_wind_speed_ms", "count")
).reset_index()

print(f"Hourly sensor rows: {len(sensor_agg)}")
print(f"Obs per hour: min={sensor_agg['obs_count'].min()}, "
      f"max={sensor_agg['obs_count'].max()}, "
      f"mean={sensor_agg['obs_count'].mean():.1f}")""")

md("### Step 4: Select HRRR forecast per valid hour\nStrategy: for each valid time (hour), pick the forecast row with the smallest `hrrr_forecast_hour` — i.e., the shortest lead time. Where multiple runs have the same lead time, prefer the most recent run.")

code("""hrrr["hrrr_forecast_hour"] = pd.to_numeric(hrrr["hrrr_forecast_hour"], errors="coerce")
hrrr["hrrr_run_time_utc"] = pd.to_datetime(hrrr["hrrr_run_time_utc"], format="ISO8601")

hrrr_best = (
    hrrr
    .sort_values(["hour_bucket", "hrrr_forecast_hour", "hrrr_run_time_utc"],
                 ascending=[True, True, False])
    .groupby("hour_bucket")
    .first()
    .reset_index()
)

hrrr_cols = [c for c in hrrr_best.columns if c.startswith("hrrr_") or c == "hour_bucket"]
hrrr_best = hrrr_best[hrrr_cols]

print(f"HRRR rows selected (one per hour): {len(hrrr_best)}")""")

code("""hourly = pd.merge(sensor_agg, hrrr_best, on="hour_bucket", how="inner")
print(f"Merged hourly dataset: {hourly.shape}")
h_min = hourly["hour_bucket"].min()
h_max = hourly["hour_bucket"].max()
print(f"Date range: {h_min}  ->  {h_max}")""")

md("## Exploratory Data Analysis")

code("hourly.describe().T.round(3)")

code("""missing = hourly.isnull().sum()
missing_pct = (missing / len(hourly) * 100).round(2)
missing_df = pd.DataFrame({"missing": missing, "pct": missing_pct})
missing_df[missing_df["missing"] > 0].sort_values("missing", ascending=False)""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(hourly["obs_wind_speed_mean"], bins=50, edgecolor="white", alpha=0.7)
axes[0].set_xlabel("Hourly mean wind speed (m/s)")
axes[0].set_ylabel("Count")
axes[0].set_title("Target: Observed Wind Speed Distribution")

axes[1].hist(hourly["hrrr_wind10_ms"], bins=50, edgecolor="white", alpha=0.7, color="orange")
axes[1].set_xlabel("HRRR wind speed at 10m (m/s)")
axes[1].set_ylabel("Count")
axes[1].set_title("HRRR Wind Speed Distribution")

plt.tight_layout()
plt.savefig(f"{FIGURES_PATH}/target_distributions.png", dpi=150)
plt.show()""")

code("""hourly["hour"] = hourly["hour_bucket"].dt.hour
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
plt.savefig(f"{FIGURES_PATH}/temporal_patterns.png", dpi=150)
plt.show()""")

code("""fig, ax = plt.subplots(figsize=(7, 6))

hb = ax.hexbin(hourly["hrrr_wind10_ms"], hourly["obs_wind_speed_mean"],
               gridsize=40, cmap="Blues", mincnt=1)
cb = plt.colorbar(hb, ax=ax, label="Count")

lims = [0, max(hourly["hrrr_wind10_ms"].max(), hourly["obs_wind_speed_mean"].max()) + 1]
ax.plot(lims, lims, "r--", linewidth=1, label="1:1")
ax.plot(lims, [l - 1 for l in lims], "r:", linewidth=0.7, alpha=0.5, label="\\u00b11 m/s")
ax.plot(lims, [l + 1 for l in lims], "r:", linewidth=0.7, alpha=0.5)

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("HRRR wind speed at 10m (m/s)")
ax.set_ylabel("Observed wind speed at 22.1m (m/s)")
ax.set_title("HRRR vs Sensor: Hourly Means")
ax.legend(loc="lower right")
ax.set_aspect("equal")

plt.tight_layout()
plt.savefig(f"{FIGURES_PATH}/hrrr_vs_obs_scatter.png", dpi=150)
plt.show()""")

code("""from sklearn.metrics import mean_squared_error, mean_absolute_error

# Drop rows with NaN in key columns for fair comparison
hourly_eval = hourly.dropna(subset=["obs_wind_speed_mean", "hrrr_wind10_ms"]).copy()
print(f"Rows with complete HRRR data: {len(hourly_eval)} / {len(hourly)}")

error = hourly_eval["obs_wind_speed_mean"] - hourly_eval["hrrr_wind10_ms"]
rmse_raw = np.sqrt(mean_squared_error(hourly_eval["obs_wind_speed_mean"], hourly_eval["hrrr_wind10_ms"]))
mae_raw = mean_absolute_error(hourly_eval["obs_wind_speed_mean"], hourly_eval["hrrr_wind10_ms"])

print(f"Raw HRRR (10m wind vs obs at 22.1m):")
print(f"  RMSE: {rmse_raw:.3f} m/s")
print(f"  MAE:  {mae_raw:.3f} m/s")
print(f"  Mean error (bias): {error.mean():.3f} m/s")
print(f"  Std of error:      {error.std():.3f} m/s")

bins = [0, 2, 4, 6, 8, 12]
labels = [f"{b}-{bins[i+1]}" for i, b in enumerate(bins[:-1])]
hourly_eval["ws_bin"] = pd.cut(hourly_eval["obs_wind_speed_mean"], bins=bins, labels=labels)

def mean_error(g):
    return (g["obs_wind_speed_mean"] - g["hrrr_wind10_ms"]).mean()

bias_by_bin = hourly_eval.groupby("ws_bin", observed=True).apply(mean_error, include_groups=False).rename("mean_error")
count_by_bin = hourly_eval.groupby("ws_bin", observed=True)["obs_wind_speed_mean"].count()
bias_df = pd.DataFrame({"count": count_by_bin, "mean_error": bias_by_bin})

print("\\nBias by wind speed bin:")
print(bias_df.round(3))""")

md("### Wind Direction Analysis\nCompute wind direction from HRRR U/V components at 10m and compare with sensor.")

code("""hourly["hrrr_wind_dir_10m"] = (
    np.degrees(np.arctan2(hourly["hrrr_u10_ms"], hourly["hrrr_v10_ms"])) % 360
)

fig, axes = plt.subplots(1, 2, figsize=(14, 4), subplot_kw={"projection": "polar"})

for ax, col, title in zip(
    axes,
    ["hrrr_wind_dir_10m", "obs_wind_direction_mean"],
    ["HRRR Wind Direction (10m)", "Sensor Wind Direction (22.1m)"]
):
    theta = np.radians(hourly[col].dropna())
    ax.hist(theta, bins=36, range=(0, 2*np.pi), color="steelblue", alpha=0.7, edgecolor="white")
    ax.set_title(title, pad=20)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

plt.tight_layout()
plt.savefig(f"{FIGURES_PATH}/wind_direction_polar.png", dpi=150)
plt.show()""")

code("""dir_bins = np.arange(0, 361, 30)
dir_labels = [f"{d}-{d+30}" for d in dir_bins[:-1]]
hourly["dir_bin"] = pd.cut(hourly["hrrr_wind_dir_10m"], bins=dir_bins, labels=dir_labels)

def dir_mean_error(g):
    return (g["obs_wind_speed_mean"] - g["hrrr_wind10_ms"]).mean()

dir_error = hourly.groupby("dir_bin", observed=True).apply(dir_mean_error, include_groups=False)

fig, ax = plt.subplots(figsize=(10, 4))
dir_error.plot(kind="bar", ax=ax, color="coral", edgecolor="white")
ax.set_xlabel("HRRR Wind Direction (deg)")
ax.set_ylabel("Mean Error (obs - HRRR), m/s")
ax.set_title("HRRR Bias by Wind Direction")
ax.axhline(0, color="black", linewidth=0.5)
plt.tight_layout()
plt.savefig(f"{FIGURES_PATH}/bias_by_direction.png", dpi=150)
plt.show()""")

code("""corr_cols = [
    "obs_wind_speed_mean", "obs_wind_speed_max", "obs_wind_speed_std",
    "obs_air_temp_mean", "obs_rh_mean", "obs_pressure_mean",
    "hrrr_wind10_ms", "hrrr_gust_ms", "hrrr_u10_ms", "hrrr_v10_ms",
    "hrrr_u80_ms", "hrrr_v80_ms",
    "hrrr_t2m_k", "hrrr_d2m_k", "hrrr_pressure_sfc_pa",
    "hrrr_pbl_height_m", "hrrr_friction_velocity_ms",
    "hrrr_dswrf_wm2", "hrrr_prate_kgm2s", "hrrr_total_cloud_pct"
]
available = [c for c in corr_cols if c in hourly.columns]

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(hourly[available].corr(), annot=False, cmap="RdBu_r", center=0,
            square=True, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{FIGURES_PATH}/correlation_matrix.png", dpi=150)
plt.show()""")

md("## Save Processed Dataset")

code("""hourly.to_parquet(OUTPUT_PATH, index=False)
print(f"Saved hourly dataset to {OUTPUT_PATH}")
print(f"Shape: {hourly.shape}")
print(f"Columns: {list(hourly.columns)}")""")

md("""## Phase 1 Summary

- Loaded raw data, parsed timestamps, created hourly buckets
- Computed hourly sensor aggregates (mean, max, std, min, circular mean of direction)
- Selected best HRRR forecast per hour (shortest lead time, most recent run)
- Merged into a single hourly dataset
- Visualized distributions, temporal patterns, HRRR vs obs relationship, and directional effects
- **Baseline RMSE**: see cell output above

Ready for Phase 2: Feature Engineering""")

nb.cells = cells
nbf.write(nb, r"C:\Users\shayl\Documents\python-projects\pitch_tech_interview\wind_forecast_post_processing.ipynb")
print("Notebook written successfully")
