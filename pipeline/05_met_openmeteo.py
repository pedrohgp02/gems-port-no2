# step 05, hourly ERA5 weather for every station, from Open-Meteo, which is free and needs no key
# wind, temperature, boundary layer height, sunshine and cloud at the station's own 0.25 degree grid cell
# coastal and port stations also get a second cell 25 to 70 km out to sea, since land minus sea temperature is what drives a sea breeze
# stations sharing a grid cell share one request, which keeps the number of calls down
# it saves after every month and waits out Open-Meteo's minute, hour and day caps, so a stopped run carries on where it left off
# Open-Meteo's ERA5 has no boundary layer height for January to June 2024, so the last part fills those hours from the same ERA5 straight from Copernicus
# usage  python pipeline/05_met_openmeteo.py 202407   (no months means every GEMS month you've downloaded)

import sys
import time
import requests
import numpy as np
import pandas as pd
import xarray as xr
import cdsapi
from pathlib import Path
from global_land_mask import globe
from common import DATA, STATIONS_FEAT, MET_HOURLY, MET_CELLS, GEMS_DIR

# the hourly ERA5 fields we ask for, all of them feed the models in 08 and 09 (the wind direction through 06's east and north wind parts)
VARS = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m", "boundary_layer_height", "shortwave_radiation", "cloud_cover", "precipitation"]
URL = "https://archive-api.open-meteo.com/v1/archive"

# ERA5's grid spacing in degrees
GRID = 0.25

# grid cells per request, Open-Meteo takes a list of points in one call
BATCH = 40

# how far out to sea to look for the sea cell, tried in order, in km
OFFSHORE_KM = [25, 35, 50, 70]

# Copernicus's copy of ERA5 boundary layer height for the months Open-Meteo leaves empty, cached after the first download
ERA5_CDS = DATA / "era5_cds_blh_korea.nc"


def snap(x, g=GRID):
    """Snap coordinates to the grid, so neighbouring stations share a cell, rounded so the steps don't pick up float noise."""
    return np.round(np.round(np.asarray(x) / g) * g, 4)


def fetch(lats, lons, start, end, sel):
    """One Open-Meteo request for a batch of cells and one month, waiting out the free tier's rate caps for up to a day and a half."""
    # sel tells Open-Meteo which grid point to use, since its default prefers land even when you ask for a spot out at sea
    params = {"latitude": ",".join(f"{x:.2f}" for x in lats), "longitude": ",".join(f"{x:.2f}" for x in lons), "start_date": start, "end_date": end, "hourly": ",".join(VARS), "models": "era5", "cell_selection": sel, "wind_speed_unit": "ms", "timezone": "GMT"}
    waited = 0
    while waited < 36 * 3600:
        try:
            r = requests.get(URL, params=params, timeout=180)
            if r.ok:
                out = r.json()
                return out if isinstance(out, list) else [out]
            # a 400 means the request itself is wrong, so waiting won't help
            if r.status_code == 400:
                raise RuntimeError("open-meteo rejected the request, " + r.text[:200])
            why = f"{r.status_code} {r.text[:120]}"
        except requests.RequestException as e:
            why = repr(e)[:120]
        # the free tier caps calls per minute, hour and day, and the error says which one we hit
        wait = 3600 if "Daily" in why else 600 if "Hourly" in why else 60
        print(time.strftime("%H:%M"), "open-meteo said", why, f"waiting {wait // 60} min", flush=True)
        time.sleep(wait)
        waited += wait
    raise RuntimeError("open-meteo kept refusing for a day and a half, rerun later and it carries on from the last saved month")


def land_cell(la, lo, g=GRID):
    """The nearest grid cell whose centre is on land, so a harbour station doesn't get sea air as its weather."""
    opts = [(round(float(snap(la, g)) + i * g, 4), round(float(snap(lo, g)) + j * g, 4)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    opts = sorted(opts, key=lambda c: (c[0] - la) ** 2 + ((c[1] - lo) * np.cos(np.radians(la))) ** 2)
    return next((c for c in opts if globe.is_land(c[0], c[1])), opts[0])


def sea_cell(la, lo, bearing, own):
    """Walk out along the sea bearing until the cell is a different one and sits over water, or give up past 70 km."""
    b = np.radians(bearing)
    for km in OFFSHORE_KM:
        c = (float(snap(la + km * np.cos(b) / 110.57)), float(snap(lo + km * np.sin(b) / (111.32 * np.cos(np.radians(la))))))
        if c != own and not globe.is_land(*c):
            return c
    return (np.nan, np.nan)


months = sys.argv[1:] or sorted(p.name for p in GEMS_DIR.iterdir() if p.is_dir())
st = pd.read_parquet(STATIONS_FEAT)

# every station's land cell, and a sea cell for the coastal and port stations that have a sea bearing
cl = [land_cell(la, lo) for la, lo in zip(st.lat, st.lon)]
st["cell_lat"], st["cell_lon"] = [c[0] for c in cl], [c[1] for c in cl]
wants_sea = st.sea_bearing_deg.notna() & (st.group != "inland")
sc = [sea_cell(la, lo, b, (cla, clo)) if w else (np.nan, np.nan) for la, lo, b, cla, clo, w in zip(st.lat, st.lon, st.sea_bearing_deg, st.cell_lat, st.cell_lon, wants_sea)]
st["sea_lat"], st["sea_lon"] = [c[0] for c in sc], [c[1] for c in sc]
has_sea = st.sea_lat.notna()
st[["code", "cell_lat", "cell_lon", "sea_lat", "sea_lon"]].to_parquet(MET_CELLS, index=False)

# the distinct cells to fetch, a sea cell that's already someone's land cell doesn't get asked for twice
land = st[["cell_lat", "cell_lon"]].set_axis(["la", "lo"], axis=1).drop_duplicates().assign(sel="land")
sea = st.loc[has_sea, ["sea_lat", "sea_lon"]].set_axis(["la", "lo"], axis=1).drop_duplicates().assign(sel="sea")
sea = sea[~sea.set_index(["la", "lo"]).index.isin(land.set_index(["la", "lo"]).index)]
cells = pd.concat([land, sea]).reset_index(drop=True)
print(f"ERA5: {len(st)} stations -> {len(land)} land cells and {len(sea)} sea cells,", months, flush=True)

# what's already saved, as (lat, lon, month, cell type), so a rerun only asks for what's new
old = pd.read_parquet(MET_HOURLY) if MET_HOURLY.exists() else pd.DataFrame()
have = set(zip(old.cell_lat, old.cell_lon, old.time_utc.dt.strftime("%Y%m"), old.cell_selection)) if len(old) else set()
parts = [old] if len(old) else []
for ym in months:
    start = pd.Timestamp(ym + "01")
    end = start + pd.offsets.MonthEnd(0)
    need = cells[[(la, lo, ym, s) not in have for la, lo, s in zip(cells.la, cells.lo, cells.sel)]]
    print(ym, len(need), "cells to fetch", flush=True)
    if not len(need):
        continue
    for sel, grp in need.groupby("sel"):
        for i in range(0, len(grp), BATCH):
            c = grp.iloc[i:i + BATCH]
            res = fetch(c.la.values, c.lo.values, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), sel)
            for la, lo, r in zip(c.la, c.lo, res):
                df = pd.DataFrame(r["hourly"])
                df["time_utc"] = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
                df["cell_lat"], df["cell_lon"], df["cell_selection"] = la, lo, sel
                parts.append(df)
            print(f"{ym}  {sel} cells {min(i + BATCH, len(grp))}/{len(grp)}", flush=True)
            # a short pause between calls, to stay under the per-minute cap
            time.sleep(2)
    # save after every month, newer rows win, so a run cut short by the daily cap keeps what it got
    met = pd.concat(parts, ignore_index=True).drop_duplicates(["cell_lat", "cell_lon", "time_utc"], keep="last")
    for v in VARS:
        met[v] = met[v].astype(np.float32)
    met.to_parquet(MET_HOURLY, index=False)
    parts = [met]
    print("saved", MET_HOURLY.name, "through", ym, flush=True)

# the boundary layer height gap, filled from the same ERA5 on Copernicus (CDS), on the same 0.25 degree cells
# this needs a free CDS account, its key in ~/.cdsapirc, and the ERA5 single levels licence accepted on the dataset page
# it asks for the empty months plus the first month that already has ERA5, so the two copies can be checked against each other
met = pd.read_parquet(MET_HOURLY)
if "blh_source" not in met:
    met["blh_source"] = np.where(met.boundary_layer_height.notna(), "era5", "")
land = met.cell_selection.eq("land")
gap = land & ~met.blh_source.isin(["era5", "era5_cds"])
months_gap = sorted(set(met.loc[gap, "time_utc"].dt.strftime("%m")))
if months_gap and not ERA5_CDS.exists():
    if not (Path.home() / ".cdsapirc").exists():
        sys.exit(f"{gap.sum():,} land hours have no boundary layer height and there's no ~/.cdsapirc to ask Copernicus with")
    first_era5 = met.loc[land & met.blh_source.eq("era5"), "time_utc"].min().strftime("%m")
    year = met.time_utc.dt.year.iloc[0]
    req = {"product_type": ["reanalysis"], "variable": ["boundary_layer_height"], "year": [str(year)], "month": months_gap + [first_era5], "day": [f"{d:02d}" for d in range(1, 32)], "time": [f"{h:02d}:00" for h in range(24)], "area": [39.5, 123.5, 32.5, 132.5], "data_format": "netcdf", "download_format": "unarchived"}
    print("asking Copernicus for ERA5 boundary layer height, months", req["month"], "it waits in their queue, can take a while", flush=True)
    cdsapi.Client().retrieve("reanalysis-era5-single-levels", req, str(ERA5_CDS))
if months_gap:
    cds = xr.open_dataset(ERA5_CDS).blh
    cds = cds.rename({"valid_time": "time"}) if "valid_time" in cds.dims else cds
    e = cds.to_dataframe(name="blh_cds").reset_index()[["time", "latitude", "longitude", "blh_cds"]]
    e = e.rename(columns={"latitude": "cell_lat", "longitude": "cell_lon"})
    e["cell_lat"], e["cell_lon"] = e.cell_lat.round(4), e.cell_lon.round(4)
    e["time_utc"] = pd.to_datetime(e.pop("time")).dt.tz_localize("UTC")
    met = met.merge(e, on=["cell_lat", "cell_lon", "time_utc"], how="left")
    land = met.cell_selection.eq("land")
    gap = land & ~met.blh_source.isin(["era5", "era5_cds"])
    # the two ERA5 copies should match where both exist, if they don't something's misaligned
    both = land & met.blh_source.eq("era5") & met.blh_cds.notna()
    if both.sum() > 100:
        diff = met.loc[both, "blh_cds"] - met.loc[both, "boundary_layer_height"]
        print(f"Copernicus ERA5 vs Open-Meteo ERA5 on {both.sum():,} cell hours  r {np.corrcoef(met.loc[both, 'blh_cds'], met.loc[both, 'boundary_layer_height'])[0, 1]:.3f}  median difference {diff.median():+.1f} m", flush=True)
    take = gap & met.blh_cds.notna()
    met.loc[take, "boundary_layer_height"] = met.loc[take, "blh_cds"].astype(np.float32)
    met.loc[take, "blh_source"] = "era5_cds"
    met = met.drop(columns="blh_cds")
    print(f"filled {take.sum():,} of {gap.sum():,} land hours from Copernicus ERA5", flush=True)
print("boundary layer height sources, land hours", met.loc[land, "blh_source"].value_counts().to_dict())
met.to_parquet(MET_HOURLY, index=False)
print("wrote", MET_HOURLY.name, len(met), "rows")
print(met[VARS].describe().round(1).T[["mean", "min", "max"]].to_string())
