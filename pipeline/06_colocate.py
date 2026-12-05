# step 06, the core join, one row per station per GEMS scan where both have good data
# for each station and scan, the nearest GEMS pixel that passes QC (within 5 km) and the mean of the good pixels within 10 km, at that pixel's own measurement time
# then the AirKorea hour that contains that time, the ERA5 weather at the nearest hour, and the station's geometry from 04
# and last the coastal process features, the onshore wind, land minus sea temperature and the sea breeze regime label
# usage  python pipeline/06_colocate.py 202407   (no months means every month you've downloaded)

import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from common import GEMS_DIR, QC, STATIONS_FEAT, AIRKOREA_HOURLY, MET_HOURLY, MET_CELLS, PAIRS, NEAR_KM, KX, KY, land_fraction

# the neighbourhood the smoothed column averages over, in km
HOOD_KM = 10

# the ERA5 fields 05 saved, the same list as its VARS
MET_COLS = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m", "boundary_layer_height", "shortwave_radiation", "cloud_cover", "precipitation"]

# columns only needed on the way to other columns, dropped before saving since nothing after this step reads them
HELPERS = ["px_lat", "px_lon", "no2_hood", "amf_geo", "cell_lat", "cell_lon", "sea_lat", "sea_lon", "met_time", "wind_direction_10m", "t2m_sea", "sea_bearing_deg"]


st = pd.read_parquet(STATIONS_FEAT)
sxy = np.c_[st.lon * KX, st.lat * KY]
files = sorted(GEMS_DIR.glob("*/*.parquet"))
if sys.argv[1:]:
    files = [f for f in files if f.parent.name in set(sys.argv[1:])]
print(len(files), "scans to colocate with", len(st), "stations", flush=True)

rows = []
for k, f in enumerate(files):
    g = pd.read_parquet(f)
    good = (g.flag <= QC["flag_max"]) & (g.cloud_fraction < QC["cf_max"]) & (g.sza <= QC["sza_max"]) & (g.vza <= QC["vza_max"]) & g.no2_trop.notna()

    # how many pixels sit within 10 km before QC, so the share that survives QC hints at cloud nearby even when the pixel itself passed
    all_tree = cKDTree(np.c_[g.lon * KX, g.lat * KY])
    n_all = all_tree.query_ball_point(sxy, HOOD_KM, return_length=True)
    q = g[good].reset_index(drop=True)
    if len(q) == 0:
        continue

    # the nearest good pixel to every station, and every good pixel within 10 km of it
    tree = cKDTree(np.c_[q.lon * KX, q.lat * KY])
    d, i = tree.query(sxy)
    hood = tree.query_ball_point(sxy, HOOD_KM)
    for s_i in np.where(d <= NEAR_KM)[0]:
        p = q.iloc[i[s_i]]
        h = q.no2_trop.values[hood[s_i]]
        rows.append({"code": st.code.iat[s_i], "scan_time_utc": p.scan_time_utc, "pixel_time_utc": p.pixel_time_utc, "px_lat": p.lat, "px_lon": p.lon, "no2_trop": p.no2_trop, "no2_hood": h.mean(), "no2_hood_sd": h.std(), "qc_pass_share": len(h) / max(n_all[s_i], 1), "cloud_fraction": p.cloud_fraction, "amf_trop": p.amf_trop, "amf_geo": p.amf_geo, "reflectivity440": p.reflectivity440, "sza": p.sza, "vza": p.vza, "glint": p.glint})
    if k % 25 == 0:
        print(f"{k}/{len(files)}  {f.name[12:25]}  pairs so far {len(rows)}", flush=True)

# the column in units of 10^15 molecules per cm2, so the numbers sit around 1 to 30
pr = pd.DataFrame(rows)
pr["no2_e15"] = pr.no2_trop / 1e15
pr["no2_hood_e15"] = pr.no2_hood / 1e15

# the retrieval's air mass factor over the purely geometric one, how much the scene (surface, cloud, profile) bends the light path
pr["amf_ratio"] = pr.amf_trop / pr.amf_geo
pr["px_land_frac"] = land_fraction(pr.px_lat.values, pr.px_lon.values)

# the AirKorea hour that contains the GEMS measurement
ak = pd.read_parquet(AIRKOREA_HOURLY, columns=["code", "hour_start_utc", "no2_ppb"])
ak["code"] = ak.code.astype(str)
pr["hour_start_utc"] = pr.pixel_time_utc.dt.floor("h")
pr = pr.merge(ak, on=["code", "hour_start_utc"], how="left")

# ERA5 values are instantaneous on the hour, so take the nearest hour, at the station's cell and at its sea cell
met = pd.read_parquet(MET_HOURLY)
cells = pd.read_parquet(MET_CELLS)
pr = pr.merge(cells, on="code", how="left")
pr["met_time"] = pr.pixel_time_utc.dt.round("h")
pr = pr.merge(met.rename(columns={"time_utc": "met_time"})[["cell_lat", "cell_lon", "met_time"] + MET_COLS], on=["cell_lat", "cell_lon", "met_time"], how="left")
sea = met[["cell_lat", "cell_lon", "time_utc", "temperature_2m"]].rename(columns={"cell_lat": "sea_lat", "cell_lon": "sea_lon", "time_utc": "met_time", "temperature_2m": "t2m_sea"})
pr = pr.merge(sea, on=["sea_lat", "sea_lon", "met_time"], how="left")

# the station's geometry and labels from 04
pr = pr.merge(st[["code", "name", "network", "group", "roadside", "lat", "lon", "coord_source", "coord_err_km", "dist_coast_km", "water_frac_3km", "water_frac_5km", "water_frac_10km", "water_frac_20km", "sea_bearing_deg", "sea_one_sidedness", "dist_port_km"]], on="code", how="left")

# the wind as east and north parts, then split into the part blowing onto the land and the part running along the coast
ws, wd = pr.wind_speed_10m, np.radians(pr.wind_direction_10m)
pr["u10"], pr["v10"] = -ws * np.sin(wd), -ws * np.cos(wd)
sb = np.radians(pr.sea_bearing_deg)
pr["onshore_ms"] = -(pr.u10 * np.sin(sb) + pr.v10 * np.cos(sb))
pr["alongshore_ms"] = pr.u10 * np.cos(sb) - pr.v10 * np.sin(sb)
pr["dT_land_sea"] = pr.temperature_2m - pr.t2m_sea

# time features, the hour and weekday in local time since traffic and port work follow the Korean clock
t = pr.pixel_time_utc
local = t.dt.tz_convert("Asia/Seoul")
pr["hour_kst"] = local.dt.hour.astype(int)
pr["doy"] = t.dt.dayofyear
pr["dow"] = local.dt.dayofweek
pr["month"] = t.dt.month

# the station's daily mean wind is the synoptic push, and a sea breeze can only form when that's weak
day = pr.met_time.dt.tz_convert("Asia/Seoul").dt.date
met_day = met.assign(day=met.time_utc.dt.tz_convert("Asia/Seoul").dt.date).groupby(["cell_lat", "cell_lon", "day"]).wind_speed_10m.mean().rename("ws_daily").reset_index()
pr = pr.assign(day=day).merge(met_day, on=["cell_lat", "cell_lon", "day"], how="left").drop(columns="day")

# the regime label, which only means something where there's a coast nearby
# sea breeze is onshore wind with the land warmer than the sea on a day with weak synoptic wind, any other onshore wind is synoptic onshore
coastal = pr.group != "inland"
pr["regime"] = "inland"
pr.loc[coastal, "regime"] = "calm_or_alongshore"
pr.loc[coastal & (pr.onshore_ms > 0.5) & (pr.dT_land_sea > 0.5) & (pr.ws_daily < 5), "regime"] = "sea_breeze"
pr.loc[coastal & (pr.onshore_ms > 0.5) & (pr.regime != "sea_breeze"), "regime"] = "synoptic_onshore"
pr.loc[coastal & (pr.onshore_ms < -0.5), "regime"] = "offshore"

# a pair needs both a GEMS column and an AirKorea value
pr = pr.dropna(subset=["no2_ppb", "no2_trop"]).reset_index(drop=True)
pr = pr.drop(columns=HELPERS)
pr.to_parquet(PAIRS, index=False)
print(f"\nwrote {PAIRS.name}  {len(pr):,} station-scan pairs from {pr.code.nunique()} stations, {pr.scan_time_utc.nunique()} scans")
print(pr.groupby("group").agg(pairs=("code", "size"), stations=("code", "nunique"), no2_ppb=("no2_ppb", "median"), gems_e15=("no2_e15", "median")).round(2).to_string())
print("\nregimes at coastal and port stations")
print(pr[pr.group != "inland"].regime.value_counts().to_string())
