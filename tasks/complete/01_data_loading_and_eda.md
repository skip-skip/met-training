# Phase 1: Data Loading, Temporal Join, and EDA

## Objective
Load the CSV, understand the data structure, join sensor observations to HRRR forecasts at an hourly resolution, and perform exploratory analysis.

## Steps

### 1.1 Load and parse raw data
- Load `sensor_wind.csv` using `pd.read_csv()`
- Parse `timestamp_utc` as datetime; extract `hour_bucket` floor to the hour for grouping

### 1.2 Create hourly sensor aggregates
- For each hour bucket, compute:
  - `obs_wind_speed_mean` — mean of ~60 obs within the hour
  - `obs_wind_speed_max` — max (gust proxy)
  - `obs_wind_speed_std` — variability within the hour
  - `obs_wind_direction_mean` — circular mean
  - `obs_air_temp_mean`, `obs_rh_mean`, `obs_pressure_mean`

### 1.3 Select HRRR forecasts
For each valid hour, select a single representative HRRR forecast row:
- **Strategy**: Choose the row with the smallest `hrrr_forecast_hour` >= 0 / closest to valid time
- This mimics operational use — the most recent forecast available before the valid time

### 1.4 Merge datasets
- Inner join hourly sensor aggregates with selected HRRR forecasts on `hour_bucket`
- Result: ~8,760 rows, one per hour of the dataset

### 1.5 Exploratory Data Analysis
- **Summary stats**: mean, std, min, max, percentiles of all numeric columns
- **Missing values**: check which HRRR fields have missing values and how to handle them
- **Target distribution**: histogram of `obs_wind_speed_mean`
- **Temporal patterns**:
  - Hour-of-day boxplots for wind speed
  - Month/season trends
- **HRRR vs Obs**: scatter plot of `hrrr_wind10_ms` vs `obs_wind_speed_mean`
  - Color by hour of day or season
  - Compute raw baseline RMSE and MAE
- **Wind direction analysis**:
  - Compute wind direction from HRRR U/V components
  - Compare direction distributions (sensor vs HRRR)
  - Check for directional bias in wind speed errors
- **Correlation matrix**: all numeric features vs target

### 1.6 Save processed dataset
- Write the merged hourly DataFrame to `output/hourly_data.parquet` for reuse in later phases

## Key Questions to Answer
- How much does HRRR wind speed at 10m differ from sensor wind speed at 22.1m?
- Is there a systematic bias (HRRR under/over-predicts)?
- Does the error vary by time of day, season, or wind direction?
- Are there any data quality issues (gaps, outliers, unrealistic values)?

## Deliverable
A Jupyter notebook section with tables, summary statistics, and visualizations documenting the data structure and quality.
