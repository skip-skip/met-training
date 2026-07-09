# Phase 2: Feature Engineering

## Objective
Create a rich feature set from the hourly merged data for model training.

## Steps

### 2.1 HRRR direct features
- `hrrr_wind10_ms`, `hrrr_gust_ms`
- `hrrr_u10_ms`, `hrrr_v10_ms`
- `hrrr_u80_ms`, `hrrr_v80_ms`
- `hrrr_t2m_k`, `hrrr_d2m_k`
- `hrrr_pressure_sfc_pa`
- `hrrr_pbl_height_m`
- `hrrr_friction_velocity_ms`
- `hrrr_roughness_length_m`
- `hrrr_dswrf_wm2`, `hrrr_prate_kgm2s`, `hrrr_total_cloud_pct`

### 2.2 Meteorologically derived features

**Wind direction from components:**
- `hrrr_wind_dir_10m` = atan2(u10, v10) → meteorological degrees (0=from N, 90=from E)
- `hrrr_wind_dir_80m` = atan2(u80, v80)

**Wind profile features:**
- `hrrr_wind_speed_80m` = sqrt(u80² + v80²)
- `wind_shear_ratio` = hrrr_wind_speed_80m / hrrr_wind10_ms (profile shape)
- `u_shear`, `v_shear` = u80-u10, v80-v10

**Stability features:**
- `dewpoint_depression` = t2m - d2m (small = moist/stable, large = dry/unstable)
- `bulk_richardson` = (g / θ_v) * (Δθ_v * Δz) / (Δu² + Δv²) — simplified stability

**Turbulence features:**
- `turbulence_intensity` = gust / wind10 (gust factor)

### 2.3 Time features (cyclic encoding)
- `hour_sin`, `hour_cos` — diurnal cycle
- `doy_sin`, `doy_cos` — seasonal cycle
- `month` (categorical)
- `is_daytime` — solar elevation proxy (hour 6-18)

### 2.4 Lagged features (previous hours)
- `obs_wind_speed_lag1` — target at t-1 (persistence)
- `obs_wind_speed_lag2` — target at t-2
- `obs_wind_speed_lag24` — target at t-24 (yesterday same hour)

### 2.5 Handle missing values
- Small % of HRRR fields are missing (~1-2%)
- Options: mean/median imputation, or model-native handling (XGBoost handles NaN natively)
- Document and choose per-model strategy

### 2.6 Train/Val/Test split
- **Temporal split** (no shuffling — time series):
  - Train: 2025-04-01 → 2026-01-31 (7,320 hours)
  - Validation: 2026-02-01 → 2026-02-14 (336 hours)
  - Test: 2026-03-01 → 2026-03-31 (744 hours)
- Leave a gap between train/val and val/test to prevent leakage from lagged features?

## Deliverable
Feature matrix X (with feature names) and target vector y, split into train/val/test sets, ready for modeling.
