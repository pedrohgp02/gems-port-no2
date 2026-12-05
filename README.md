# Coastal NO2, GEMS vs AirKorea

Can the GEMS geostationary NO2 column give an unbiased estimate of surface NO2 at Korean ports and coasts? This folder is the Korea half of the capstone: a pipeline that matches every 2024 GEMS scan to AirKorea's hourly surface NO2, and a small particle simulation that asks why ports read above their pixel in the first place.

## What's in here

| | |
|---|---|
| `pipeline/` | the scripts, numbered in run order, shared paths in `common.py` |
| `capstone_dispersion_sim.ipynb` | the sub-pixel dispersion simulation |
| `data/` | everything the scripts write, plus the raw GEMS scans in `data/gems_scans/` (not on GitHub, see Getting the data) |
| `figures/pipeline/`, `figures/simulation/` | PNGs, all styled by `journal_style.py`, plus the plume video `sim3_plume_map.mp4` |
| `PREREGISTRATION.md` | the plan and win line, fixed before the full-year run |
| `archive/` | older runs, side checks and everything cut on 15 Nov 2026 (see the end, it stays on my computer and isn't on GitHub) |

## Setup

Everything ran on Python 3.10. To install the exact package versions the results came from, run

```
python3.10 -m pip install -r requirements.txt
```

The notebook's plume video also needs ffmpeg (`brew install ffmpeg` on a Mac). `run_all.sh` uses `python3.10` from the PATH, so set `PYTHON` if yours is somewhere else.

## Getting the data

The data isn't on GitHub. It's 3.6 GB and almost all of it is copies of other people's datasets, so here's where each piece comes from instead. Everything the scripts write goes in `data/`, which they make on the first run.

| data | where it comes from | what you need to do |
|---|---|---|
| AirKorea final hourly data, 2024 | AirKorea's final confirmed data (최종확정 측정자료) from the Korea Environment Corporation, on [airkorea.or.kr](https://www.airkorea.or.kr) | download the 2024 file and put it in the root folder, next to this README, with its exact name `한국환경공단_에어코리아_최종확정 측정자료_20241231.xlsx` (394 MB). Step 02 reads it from there |
| GEMS L2 NO2 v4.0.1 | NIER's Environmental Satellite Center, [nesc.nier.go.kr](https://nesc.nier.go.kr), over SFTP | a GEMS server login, set in your shell (below). Step 01 downloads into `data/gems_scans/` |
| ERA5 hourly weather | [Open-Meteo](https://open-meteo.com) | nothing, it's free with no account and step 05 downloads it |
| ERA5 boundary layer height for January to June 2024, and the 3 May 2024 wind for the notebook | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu) | a free account, its key in `~/.cdsapirc` and the ERA5 single levels licence accepted. Step 05 and the notebook download what they need |
| station positions, ports and industry | [OpenStreetMap](https://www.openstreetmap.org), through Nominatim and Overpass | nothing, steps 03 and 04b ask for it themselves |

Step 01 reads the GEMS login from your shell, so the password never sits in a file. Put these four lines in `~/.zshrc` with your login filled in, then open a new terminal.

```
export GEMS_HOST=...
export GEMS_PORT=...
export GEMS_USER=...
export GEMS_PASS=...
```

## Run order

| step | script | what it does | time |
|---|---|---|---|
| 01 | `01_download_gems.py 202407` | pulls GEMS L2 NO2 over Korea straight off the SFTP server | 2 to 5 h a month |
| 02 | `02_airkorea_to_parquet.py` | the 394 MB AirKorea excel to one hourly parquet | 1 min |
| 03 | `03_station_coords.py` | puts all 663 stations on the map | 30 min first time, instant after |
| 04 | `04_station_features.py` | coastline geometry per station, groups port / coastal / inland | 20 s |
| 04b | `04b_port_features.py` | port and industry around each station from OpenStreetMap | 1 min |
| 05 | `05_met_openmeteo.py` | hourly ERA5 weather per station | 1 min a month |
| 06 | `06_colocate.py` | the big join, one row per station per scan | 2 min |
| 07 | `07_compare.py` | the descriptive figures, coast maps, column vs surface, QC and coverage | 6 min |
| 08 | `08_methods.py` | the method ladder, 11 ways of making the estimate, picks the model | 22 min, loud |
| 09 | `09_model.py` | the main test, general model vs coastal correction | 9 min |
| 10 | `10_seasons.py` | 09's results split by season (exploratory) | 2 min |

After a download, `zsh pipeline/run_all.sh` reruns 02 to 10, skipping 02 and 03 when their tables already exist (leave the month off to use everything on disk).

To download more GEMS months, name each one (a list, not a range). On a Mac, `caffeinate` keeps it awake and `nohup` keeps the download going after VS Code closes:

```
cd pipeline
nohup caffeinate -is python3.10 -u 01_download_gems.py 202401 202402 > ../data/download.log 2>&1 &
```

Step 01 never downloads a whole file. Each one is ~275 MB, two thirds of it the 3D averaging kernel, so h5py reads just the 2D fields off the server (~28 MB) and the sun and view angles get computed instead. The server throttles parallel connections, so 2 workers is the sweet spot. It's resumable, so kill it whenever and rerun the same command.

Step 05 needs a free Copernicus (CDS) account with its key in `~/.cdsapirc`, because Open-Meteo's ERA5 has no boundary layer height for January to June 2024. Those months come from the same ERA5 on Copernicus, cached in `data/era5_cds_blh_korea.nc`. The two copies agree on July (r 0.991).

## The story, in order

All of 2024: 3,085 scans, 935,911 station-scan pairs. Only the 576 stations placed within 3 km of their address go into 07 to 10. Every model number comes from stations the model never saw (5-fold CV grouped by station), and every CI is a 95% station bootstrap.

### 1. What the coast does to GEMS (07)

- **The coast maps** (`fig1`, `fig2`) show GEMS pixels split into ocean, mixed and land on one clear scan, with NO2 on the same footprints. `p1` is where the stations are and how well each one got placed.
- **The column tracks surface NO2 worst at ports.** Hour to hour, Spearman is 0.42 [0.33, 0.51] at ports against 0.58 coastal and 0.61 inland. (`p2`)
- **Ports read more surface NO2 per unit column.** 2.98 ppb per 10^15 molec cm^-2 [2.51, 3.57] against 2.35 [2.22, 2.48] inland and 2.24 coastal, and the port and inland CIs don't overlap. (`p3`)
- **Coastal pixels go missing for a reason besides clouds.** Mixed pixels pass QC 40% of the time against 45% over open sea. The "reflectance at 440 nm > 15%" flag removes 7 to 8% of pixels that are 60 to 90% land and almost none over the sea, and on the map it fires along the west and southwest coasts, the tidal flat belt. (`p4`)
- **But port stations don't lose more data than anyone else.** A port station's own pixel is usable 42.0% [40.1, 44.0] of the time, against 40.0% coastal and 39.6% inland. Keeping only usable scans doesn't bias the sample at the dirtiest stations (-0.2% [-0.8, +0.4] surface NO2 against all scan hours), and at ports the kept scans read a little dirtier, +3.2% [+1.0, +5.9]. (`p5`)

### 2. Which model (08)

Before the main test I tried a ladder of ways to turn a column into surface NO2, all on the same held-out test. R² at held-out stations:

| method | ports | coastal | inland |
|---|---|---|---|
| straight line on the GEMS column | -0.01 | 0.30 | 0.32 |
| column spread over the boundary layer (physics) | 0.08 | 0.35 | 0.38 |
| linear regression, GEMS + weather | 0.09 | 0.46 | 0.56 |
| random forest, GEMS + weather | 0.28 | 0.63 | 0.74 |
| **gradient boosting, GEMS + weather** | 0.26 | 0.61 | 0.73 |
| boosting + physics, + same-day scans, + log target | 0.22 to 0.26 | 0.61 | 0.73 to 0.74 |
| boosting with coastal features | 0.44 | 0.66 | 0.73 |
| blend of boosting and forest with everything | 0.45 | 0.66 | 0.74 |

Raw GEMS on a straight line is worse than guessing the average at ports. The physics conversion beats the line but stays far below the tree models. Weather plus a tree model is the big jump, and boosting and random forest come out about even (forest is 1.7% better at ports, the same overall), so gradient boosting, the Park et al style choice, becomes the general model for everything after. Adding the physics number or the neighbouring scans changes nothing, and the log target makes it a little worse. Coastal features are the only thing that helps ports, -13.6% RMSE [-17.9, -7.4], and that's what step 09 builds on. (`m1`)

### 3. The port failure and the coastal correction (09)

The plan, primary metric and win line are in `PREREGISTRATION.md`. The primary metric is mean bias at held-out port stations, since the goal is an unbiased surface estimate. The correction wins if the port bias CI contains zero or |port bias| is 1 ppb or less, as long as |inland bias| stays at 0.5 ppb or less.

- **The general model fails at ports and only there.** Its bias at held-out ports is -4.51 ppb [-6.10, -3.09], while coastal and inland stay within a ppb. (`m2`)
- **The coastal correction meets the win line.** General + coastal correction brings the port bias to -0.85 ppb [-2.25, +0.57], with inland at +0.03. Both halves of the port condition hold. Port RMSE drops 13.4% [7.0, 18.2] as a secondary result. (`m3`)
- **Port information does the work.** With only the distance to the nearest port monitor the correction gets -11.8% and a bias of -0.74. Without any port feature it gets -2.9% and the bias stays at -3.64, and the control without coastal information leaves it at -4.61. (`m3`)
- **Distance to port is the coastal feature the model leans on most**, sixth overall behind the neighbourhood column, boundary layer height, day of year, hour and roadside. (`m4`)
- **The miss depends on the wind.** The general model's port bias is -5.2 ppb in calm or alongshore air and -5.1 under a sea breeze, against -4.2 offshore and -2.9 under synoptic onshore flow. (`m5`)
- **The floor.** What's left at ports is RMSE 8.11 ppb [7.12, 9.10], 51% of the mean, because hour to hour the column only tracks port surface NO2 at Spearman 0.42, so the column alone can't resolve it.

### 4. By season (10, exploratory)

December 2024 sits with January and February 2024 as winter. Nothing is retrained, it's 09's predictions split by KST season.

- **The correction holds in every season.** The general model's port bias is -3.1 ppb in winter, -5.3 in spring, -4.8 in summer and -4.2 in autumn. After the correction it's +0.3, -1.4, -1.1 and -0.8, and the CI contains zero in all four. Port RMSE falls 14 to 15% in spring, summer and autumn but only 8.5% [-15.4, +1.7] in winter. (`s1`)
- **The port miss follows how far ports sit above inland.** Port surface NO2 is 1.1 ppb above inland in winter, 6.7 in spring, 5.8 in summer and 3.7 in autumn, the same order as the miss. The wind regime mix doesn't explain it, giving every season the full-year mix moves the port miss by 0.25 ppb at most. (`s2`)
- **Surface NO2 per unit column swings 2.6x between seasons**, 1.55 inland in winter against 4.06 in summer, and ports read highest in every season. (`s2`)
- **Coverage moves with the weather.** Usable retrievals peak in spring (54 to 56% of scans) and drop in the summer monsoon (30 to 36%). The full-year finding that kept scans aren't biased is two seasonal biases cancelling, kept scans read 6 to 9% cleaner than all scan hours in winter and 5 to 6% dirtier in summer. (`s2`)

### 5. Why a port reads above its pixel (simulation notebook)

`capstone_dispersion_sim.ipynb` puts a port inside one 7 km GEMS-sized pixel and lets NO2 particles drift, spread and decay, then compares the monitor next to the port with the whole-pixel average. No retrieval error anywhere, just averaging.

- **Calm air pools NO2 on the port**, onshore wind carries it inland and offshore wind carries it out to sea. (`sim1`)
- **More sea in the pixel barely moves the gap.** With the ERA5 winds measured at the ports and a year's mix of regimes, the simulated port gap stays at 3.1 to 3.3 ppb from 10 to 80% water, against 4.5 ppb observed. Real ports are flat across water fraction too. The same emission spread evenly over the land gives almost no gap, and so do real coastal stations, so it's the concentrated source next to the monitor that makes the gap, not the sea. (`sim2`)
- **The plume video** runs the same particle walk on the real map. Particles leave every port station from 06:00 KST on 3 May 2024, ride the hourly ERA5 100 m wind over what GEMS measured scan by scan, and show where port air goes (a path, not a concentration). Over the same hours the high-NO2 area over Seoul drifts about 20 km south-east as the wind turns onshore. It's the last section of the notebook, "Simulation on the Real Map", and the ERA5 wind for that day is cached in `data/era5_winds/`. (`sim3_plume_map.mp4` video, `sim4` still panels)

## Caveats

- **Station coordinates.** The AirKorea file has addresses, no coordinates. Step 03 geocodes them with OpenStreetMap and keeps a hit only if it lands inside the right district, so 576 of 663 stations (26 of 31 ports) end up within 3 km. Official coordinates from AirKorea's station API on data.go.kr would be better, but a key there needs a Korean phone number, so geocoding is the solution for now.
- **ERA5 is 25 km**, coarser than most sea breezes. A side check against measured winds at 7 coastal KMA stations found finer models no better (KMA LDPS 1.5 km was the worst), and rerunning the model on ECMWF IFS 9 km didn't improve the port result. Both are in `archive/`.
- **OSM's port tags in Korea are patchy** (Ulsan's port area and the east coast ports are missing), so the 04b counts are lower bounds there. `dist_port_km` is 0 at every port station.
- **Clear sky sampling** differs by season (see section 4), and the server holds different numbers of scans per month (186 in December against 309 in May).
- **GEMS L2 has no pixel corners**, so land fraction uses a nominal 0.062° x 0.072° footprint. The measured centre spacing over Korea is about 0.030° x 0.080°, so that box is about twice too tall north to south. On coastal pixels the two versions correlate at 0.98 (mean shift 0.06), but it changes a model feature, so the fix waits for a rerun with a change log entry.

## What got cut on 15 Nov 2026

The code was slimmed down to what the write-up uses. Nothing was deleted, it all sits in `archive/`, which stays on my computer and isn't on GitHub (692 MB of old runs and side data).

- `archive/code_before_cleanup_2026-11-15/` has every script, notebook and README exactly as they were before, so anything can come back. That includes the Pandora check (`10_validate_pandora.py`), the IFS comparison (`compare_runs.py`), the wind model check, the old results notebook and the two scratch notebooks.
- Removed from the simulation notebook: the tests, the animation, the convergence plots (the burn-in they picked, 200 steps, stays as a fixed number), Experiment 1 by wind regime and the real-map plume simulation. The real-map plume simulation came back into the notebook on 17 Nov 2026 (without its tests), so the video is now `sim3_plume_map.mp4` and the panels `sim4_plume_map_panels.png`. The old `sim6`/`sim7` copies stay in `archive/figures_results/simulation_extra/`.
- `archive/data_results/` and `archive/figures_results/` hold the superseded runs (July only, May to September, the partial 1,984-scan year, IFS) and the cut figures. `archive/side_data/` holds the Pandora, IFS, MERRA-2 and KMA station data.
- Scripts got renumbered so the ladder comes before the main model (`09_methods.py` is now `08_methods.py`, `08_model.py` is now `09_model.py`, `11_seasons.py` is now `10_seasons.py`), and the model figures renamed in the same order (m1 ladder, m2 failure, m3 correction, m4 importance, m5 regimes). The simulation's land fraction figure is now `sim2`.
