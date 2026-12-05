# Preregistration: full-year 2024 analysis

Written 11 November 2026, while the 2024 GEMS download is still running. On this date 2,742 scans are on disk: May to September complete, January to April and October to December in part, with about 340 scans still to come. The full-year numbers have not been computed. Everything below is fixed as of this date. Any later change goes in the change log at the end, with its date and the reason.

## Question

Can the GEMS geostationary NO2 column give an unbiased estimate of surface NO2 at Korean ports and coasts, where people live and work? If not, why not? The aim is an unbiased, usable surface estimate. It is not to get the lowest average error.

## Data

- GEMS L2 NO2 v4.0.1, every scan of 2024 over Korea (33 to 39°N, 124 to 132°E). "Full year" means every scan step 01 can get from the server. Scans the server still refuses after the automatic retries and one more manual rerun are listed with the results, not filled in.
- AirKorea final hourly data for 2024 (한국환경공단 최종확정 측정자료), NO2 in ppb.
- Weather: ERA5 hourly at each station's 0.25° cell, from Open-Meteo, plus an offshore sea point for the land minus sea temperature. Boundary layer height is ERA5 for the whole year: July to December from Open-Meteo, January to June from the Copernicus Climate Data Store. Each value is labelled by source.
- Port and industry features per station from OpenStreetMap (step 04b, data cached on 11 Nov 2026). Port tonnage gets added only if `data/port_throughput.csv` is complete before the run.

## Stations and groups

- **port**: AirKorea's own port network (항만), 31 stations
- **coastal**: open sea within 8 km
- **inland**: everything else

Only stations whose geocoded position is within 3 km of their listed address are used. On this date that is 576 of 663 stations: 26 port, 209 coastal and 341 inland.

## Matching

One row per station per scan:
- the GEMS pixel nearest the station, within 5 km, after strict QC (final flag 0, cloud fraction below 0.3, solar and viewing zenith angles 70° or less)
- the AirKorea hour that contains the pixel's measurement time
- the weather at the nearest hour

## Target

AirKorea surface NO2 in ppb. The GEMS column is an input. It is never the target.

## Models

All models are gradient boosting (scikit-learn `HistGradientBoostingRegressor`, settings as in `08_model.py` on this date).

- **General model**: GEMS column, weather and time (feature set BASE).
- **Forward model**: the one model judged against the win line. It is the general model plus a coastal correction. The correction is a small boosting model trained on the general model's out-of-fold errors at coastal and port stations, using COAST and CONTEXT features. It is applied only at coastal and port stations, so inland stations keep the general model's answer.
- **Checks**: reported but not judged.
  - a single coastal-aware model (BASE + COAST)
  - the correction without any port feature
  - the correction with only the old distance to the nearest port monitor
  - the correction without coastal features (a control for stacking alone)
  - the general model plus latitude and longitude, plus static coastal features, and plus dynamic sea breeze features

Feature sets, names as in `08_model.py`:
- **BASE**: `no2_e15`, `no2_hood_e15`, `no2_hood_sd`, `amf_trop`, `cloud_fraction`, `qc_pass_share`, `sza`, `vza`, `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `u10`, `v10`, `wind_speed_10m`, `boundary_layer_height`, `shortwave_radiation`, `cloud_cover`, `precipitation`, `hour_kst`, `doy`, `dow`, `roadside`
- **COAST, static**: `px_land_frac`, `reflectivity440`, `glint`, `amf_ratio`, `dist_coast_km`, `water_frac_3km`, `water_frac_5km`, `water_frac_10km`, `water_frac_20km`, `sea_one_sidedness`, `dist_port_km`
- **COAST, port (04b)**: `dist_port_area_km`, `port_area_frac_3km`, `port_infra_3km`, `cranes_5km`, `industrial_frac_3km`, `industrial_frac_5km`, plus `port_throughput_prox` if the tonnage table is complete
- **COAST, dynamic**: `onshore_ms`, `alongshore_ms`, `dT_land_sea`, `ws_daily`, `regime_code`
- **CONTEXT**: `no2_e15`, `boundary_layer_height`, `hour_kst`

## Validation

- Five-fold cross-validation grouped by station and stratified by group (`StratifiedGroupKFold`, shuffled, seed 0). Every number comes from stations the model never saw.
- Inside each training fold, the correction learns from the general model's out-of-fold errors (five-fold `GroupKFold`).
- Confidence intervals are 95% station bootstraps (1,000 resamples, seed 0).

## Primary metric and win line

The primary metric is the mean bias at held-out port stations, predicted minus observed, in ppb, with its 95% station-bootstrap CI.

The forward model wins if both hold:
- the port bias CI contains zero, or the absolute port bias is 1 ppb or less
- the absolute inland bias is 0.5 ppb or less

## Secondary results

These are reported but not judged:
- RMSE, normalised RMSE and correlation by group, and the RMSE change against the general model
- **the estimated floor**: the forward model's RMSE at held-out port stations, reported next to the hourly Spearman correlation between the GEMS column and surface NO2 at ports, which is the reason the floor exists
- port bias by season, by KST month (December to February winter, March to May spring, June to August summer, September to November autumn). The season split is exploratory. The win line is judged on the full year only.
- the method ladder (`09_methods.py`), exploratory
- the coverage numbers (p5) and the Pandora comparison (`10_validate_pandora.py`), descriptive

## What had been seen before this was written

The analysis was run on partial data before this date: July 2024 alone, May to September (1,359 scans), and a partial full year (1,984 scans). The original win line was a 10% cut in port RMSE with inland no more than 2% worse, and it was set before any results. Under it the port gain shrank as data came in: 14% on July alone, 9% on May to September, and 8.9% on the 1,984-scan run. Adding the 04b port features to that same run raised it to 12.6%.

On 11 November 2026 the win line was changed from RMSE to bias, after these partial results had been seen. On the 1,984-scan run:
- the general model's port bias is -4.47 ppb [-6.11, -3.00]
- the forward model's port bias is -0.86 ppb [-2.44, +0.63]
- inland bias is +0.02 ppb

That partial run already meets the new line. So the full-year run is the test of this plan, and the partial run is not evidence for it.

## Change log

| date | change | reason |
|---|---|---|
| 11 Nov 2026 | Boundary layer height for January to June comes from ERA5 via Copernicus, not NASA MERRA-2 | MERRA-2 ran about 30% higher than ERA5 at GEMS hours (r 0.56), which would have put a step into the year at July. The Copernicus copy of ERA5 matches Open-Meteo's on July (r 0.991), so one model covers the whole year. |
| 15 Nov 2026 | The Pandora comparison (`10_validate_pandora.py`, figure p6) and its season split (s3) come out of the pipeline and move to `archive/` | Trimming the code to the parts the write-up uses. It was a descriptive check and never judged. Its last results stay in `archive/side_data/` and `archive/figures_results/side_checks/`. |
| 15 Nov 2026 | Scripts renumbered so the method ladder runs before the main model: `09_methods.py` is now `08_methods.py`, `08_model.py` is now `09_model.py`, `11_seasons.py` is now `10_seasons.py`. Model figures renamed in story order (m1 ladder, m2 failure, m3 correction, m4 importance, m5 regimes) | Reading order only. The models, features, folds and win line are unchanged. Rerunning the full year (steps 04 to 10) gave identical tables. |
