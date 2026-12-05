# shared paths, settings and helpers for the whole pipeline
# every numbered script imports this file, so a path or a QC rule only ever changes here

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from global_land_mask import globe

# the repo root, worked out from where this file sits, so the scripts run from any folder
ROOT = Path(__file__).resolve().parent.parent

# journal_style.py lives at the repo root and not in pipeline/, so the root goes on the import path
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
GEMS_DIR = DATA / "gems_scans"
FIGS = ROOT / "figures" / "pipeline"

# make the output folders on the first run, so no script trips over a missing folder
for d in (DATA, FIGS, GEMS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# the one raw input that isn't downloaded, AirKorea's final 2024 hourly data exactly as they ship it
AIRKOREA_XLSX = ROOT / "한국환경공단_에어코리아_최종확정 측정자료_20241231.xlsx"

# the tables each step writes, in run order, with the step that writes them
AIRKOREA_HOURLY = DATA / "airkorea_hourly_2024.parquet"  # 02
STATIONS_RAW = DATA / "airkorea_stations_raw.parquet"  # 02
STATIONS_GEO = DATA / "airkorea_stations_geo.parquet"  # 03
STATIONS_FEAT = DATA / "station_features.parquet"  # 04
STATIONS_PORT = DATA / "station_port_features.parquet"  # 04b
MET_HOURLY = DATA / "met_hourly.parquet"  # 05
MET_CELLS = DATA / "met_station_cells.parquet"  # 05
PAIRS = DATA / "gems_airkorea_pairs.parquet"  # 06
COVERAGE = DATA / "coverage_scans.parquet"  # 07
MODEL_PRED = DATA / "model_predictions.parquet"  # 09

# the GEMS server login, read from the shell so the password never sits in a file that goes on GitHub
# the login comes with the GEMS data access from NIER, and the server only answers from the institution's network
# only 01 needs it, the README shows the four export lines that go in ~/.zshrc
GEMS_HOST = os.environ.get("GEMS_HOST")
GEMS_PORT = int(os.environ.get("GEMS_PORT", "22"))
GEMS_USER = os.environ.get("GEMS_USER")
GEMS_PASS = os.environ.get("GEMS_PASS")
GEMS_BASE = "/L2/NO2/v4.0.1"

# the study box as (lat min, lat max, lon min, lon max), Korea plus the seas around it
KOREA = (33.0, 39.0, 124.0, 132.0)

# the strict GEMS quality rules every later step uses, final flag 0, cloud fraction under 0.3, and sun and view angles of 70 degrees or less
# (past 70 degrees the light path through the air is so slanted that the retrieval stops being reliable)
QC = {"flag_max": 0, "cf_max": 0.3, "sza_max": 70.0, "vza_max": 70.0}

# the station groups, in the order every table and figure lists them (their colours live in journal_style.py)
GROUP_ORDER = ["port", "coastal", "inland"]

# stations placed worse than this many km (see 03) are left out of everything from 07 on
MAX_COORD_ERR = 3.0

# resamples in every station bootstrap, and every CI in the project comes from one
N_BOOT = 1000

# a station's GEMS pixel has to be within this many km, about one footprint, or the station gets nothing for that scan
NEAR_KM = 5

# km per degree of longitude and latitude around Korea (at 36N), so distances can be worked out on a flat grid
KX, KY = 111.32 * np.cos(np.radians(36)), 110.57

# the GEMS footprint in degrees, a nominal size since the files only carry pixel centres, the land fractions and map squares both use it
# (the measured centre spacing over Korea is about 0.030 by 0.080 degrees, so this box is about twice too tall north to south, a fix for the spring, see the README caveats)
DLAT, DLON = 0.062, 0.072


def land_fraction(la, lo, n=9):
    """The share of each pixel's footprint that's land, checked on an n by n grid of points over the footprint."""
    fr = np.zeros(len(la))
    for ox in np.linspace(-DLON / 2, DLON / 2, n):
        for oy in np.linspace(-DLAT / 2, DLAT / 2, n):
            fr += globe.is_land(la + oy, lo + ox)
    return fr / n ** 2


# the model features, with the same names as the preregistration, shared by 08 and 09 so the two can't drift apart
# BASE is the general model, GEMS + weather + time, the Park et al style baseline
BASE = ["no2_e15", "no2_hood_e15", "no2_hood_sd", "amf_trop", "cloud_fraction", "qc_pass_share", "sza", "vza", "temperature_2m", "relative_humidity_2m", "surface_pressure", "u10", "v10", "wind_speed_10m", "boundary_layer_height", "shortwave_radiation", "cloud_cover", "precipitation", "hour_kst", "doy", "dow", "roadside"]

# the coastal features that don't change with the weather, the pixel and the coastline around the station (04b's port features get added to these)
COAST_STATIC = ["px_land_frac", "reflectivity440", "glint", "amf_ratio", "dist_coast_km", "water_frac_3km", "water_frac_5km", "water_frac_10km", "water_frac_20km", "sea_one_sidedness", "dist_port_km"]

# the coastal features that move with the weather, the sea breeze physics
COAST_DYNAMIC = ["onshore_ms", "alongshore_ms", "dT_land_sea", "ws_daily", "regime_code"]

# the wind regimes from 06 as numbers, so the models can use them
REGIME_CODE = {"inland": 0, "offshore": 1, "calm_or_alongshore": 2, "synoptic_onshore": 3, "sea_breeze": 4}

# the one model carried forward from 09, the general model plus the coastal correction
FORWARD = "residual"

# the win line, set before the full year came in so the goalposts couldn't move after (see PREREGISTRATION.md), 09 judges it and 10 draws it
# the correction wins if the port bias CI contains zero or the port bias is 1 ppb or less either way, as long as the inland bias stays within 0.5 ppb
WIN_PORT_ABS_BIAS = 1.0
WIN_INLAND_ABS_BIAS = 0.5


def model_pairs():
    """
    The pairs both models train on, only stations placed within MAX_COORD_ERR, with the roadside flag and the regime as numbers and 04b's port features attached.
    Returns the table and the names of the port features.
    """
    pr = pd.read_parquet(PAIRS)
    pr = pr[pr.coord_err_km <= MAX_COORD_ERR].reset_index(drop=True)
    pr["roadside"] = pr.roadside.astype(int)
    pr["regime_code"] = pr.regime.map(REGIME_CODE)
    port = pd.read_parquet(STATIONS_PORT)
    pr = pr.merge(port, on="code", how="left")
    return pr, [c for c in port.columns if c != "code"]


# GEMS flies on the GK-2B satellite, parked over 128.2E at 42,164 km from the Earth's centre, the Earth's radius is 6,371 km
GK2B_LON, GEO_R, EARTH_R = 128.2, 42164.0, 6371.0


def view_geometry(lat, lon, t_utc):
    """
    Sun and satellite angles for each pixel, worked out from its position and time.
    The GEMS files carry these too, but downloading them costs time, so 01 skips them and rebuilds them here.
    Returns the solar zenith, viewing zenith and glint angles in degrees, and the geometric air mass factor.
    """
    t = pd.DatetimeIndex(t_utc)
    la, lo = np.radians(lat), np.radians(lon)
    hour = np.asarray(t.hour + t.minute / 60 + t.second / 3600, dtype=float)

    # where the Earth is in its orbit, as an angle through the year (NOAA's approximation, good to well under a degree)
    g = 2 * np.pi / 365 * (np.asarray(t.dayofyear, dtype=float) - 1 + (hour - 12) / 24)

    # the equation of time in minutes, how far the sun runs ahead of or behind the clock at that point of the year
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))

    # the sun's declination, how far north or south of the equator it sits that day
    dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)

    # the hour angle, how far the sun has swung past local noon
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)

    # the sun's direction as seen from the pixel, in local east, north and up
    se, sn, su = -np.cos(dec) * np.sin(ha), np.cos(la) * np.sin(dec) - np.sin(la) * np.cos(dec) * np.cos(ha), np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)

    # the satellite's direction as seen from the pixel, satellite position minus pixel position, then turned into local east, north and up
    p = EARTH_R * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    sl = np.radians(GK2B_LON)
    v = np.array([GEO_R * np.cos(sl), GEO_R * np.sin(sl), 0.0])[:, None] - p
    v = v / np.linalg.norm(v, axis=0)
    ve = -np.sin(lo) * v[0] + np.cos(lo) * v[1]
    vn = -np.sin(la) * np.cos(lo) * v[0] - np.sin(la) * np.sin(lo) * v[1] + np.cos(la) * v[2]
    vu = np.cos(la) * np.cos(lo) * v[0] + np.cos(la) * np.sin(lo) * v[1] + np.sin(la) * v[2]

    # a zenith angle is just how far a direction tips away from straight up
    sza, vza = np.degrees(np.arccos(np.clip(su, -1, 1))), np.degrees(np.arccos(np.clip(vu, -1, 1)))

    # glint is the angle between the view and the sun's mirror bounce off a flat sea, a small glint means sun glare in the pixel
    glint = np.degrees(np.arccos(np.clip(-se * ve - sn * vn + su * vu, -1, 1)))

    # the geometric air mass factor, the slant path down from the sun and back up to the satellite counted in straight vertical trips (2 when both are overhead)
    amf_geo = 1 / np.cos(np.radians(sza)) + 1 / np.cos(np.radians(vza))
    return sza.astype(np.float32), vza.astype(np.float32), glint.astype(np.float32), amf_geo.astype(np.float32)
