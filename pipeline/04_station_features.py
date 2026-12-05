# step 04, the coastal geometry of every station, the static half of the coastal features
# how far the sea is, how much of the area around the station is water, and which way the sea lies
# the sea's direction is what lets 06 split the wind into onshore and offshore, which is how the sea breeze regimes get labelled
# it also sorts the stations into the three groups, port (AirKorea's own 항만 network), coastal (open sea within 8 km) and inland

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from global_land_mask import globe
from common import STATIONS_GEO, STATIONS_FEAT, KX, KY

# the land and sea grid spacing in degrees, about 500 m
STEP = 0.005

# a station with open sea within this many km is coastal
COAST_KM = 8

# the rings, in km, that the water fraction gets measured over
RADII = [3, 5, 10, 20]

st = pd.read_parquet(STATIONS_GEO)
st = st[st.lat.notna()].reset_index(drop=True)

# one big land and sea grid over the peninsula with a margin, split into a tree of sea cells and a tree of land cells
gla, glo = np.meshgrid(np.arange(32.5, 39.8, STEP), np.arange(123.5, 132.5, STEP), indexing="ij")
land = globe.is_land(gla, glo)
pts = np.c_[glo.ravel() * KX, gla.ravel() * KY]
sea_pts, land_pts = pts[~land.ravel()], pts[land.ravel()]
sea_tree, land_tree = cKDTree(sea_pts), cKDTree(land_pts)
xy = np.c_[st.lon * KX, st.lat * KY]
print("grid", land.shape, "| sea cells", len(sea_pts), "| land cells", len(land_pts))

# distance to the nearest sea cell, and the share of sea cells in each ring
st["dist_coast_km"] = sea_tree.query(xy)[0].round(2)
for r in RADII:
    ns = sea_tree.query_ball_point(xy, r, return_length=True)
    nl = land_tree.query_ball_point(xy, r, return_length=True)
    st[f"water_frac_{r}km"] = (ns / np.maximum(ns + nl, 1)).round(3)

# which way the sea lies, the average direction to the sea cells within 15 km, with closer cells counting more
bear = []
open_ = []
for p, idx in zip(xy, sea_tree.query_ball_point(xy, 15)):
    if not idx:
        bear.append(np.nan)
        open_.append(0.0)
        continue
    d = sea_pts[idx] - p
    w = 1 / np.maximum(np.hypot(d[:, 0], d[:, 1]), 0.25)
    vx, vy = (d[:, 0] * w).sum() / w.sum(), (d[:, 1] * w).sum() / w.sum()
    n = np.hypot(vx, vy)
    # a compass bearing, 0 is north and 90 is east
    bear.append(np.degrees(np.arctan2(vx, vy)) % 360)
    # how one-sided the sea is, the length of the average direction over the average distance
    # a value of 1 means all the sea is on one side, like a straight coast, and near 0 means sea all around, like an island
    open_.append(n / (np.hypot(d[:, 0], d[:, 1]) * w).sum() * w.sum())
st["sea_bearing_deg"] = np.round(bear, 1)
st["sea_one_sidedness"] = np.round(open_, 3)

# how far each station is from the nearest port monitor, the ports themselves get 0 (04b adds the finer port features)
ports = st[st.network == "항만"]
pt = cKDTree(np.c_[ports.lon * KX, ports.lat * KY])
st["dist_port_km"] = pt.query(xy)[0].round(2)

# the three groups, and roadside stations flagged since traffic right next to them pushes their NO2 up
st["group"] = np.where(st.network == "항만", "port", np.where(st.dist_coast_km <= COAST_KM, "coastal", "inland"))
st["roadside"] = st.network == "도로변대기"
st.to_parquet(STATIONS_FEAT, index=False)

print("\nstations per group")
print(st.group.value_counts().to_string())
print("\nmedian geometry per group")
print(st.groupby("group")[["dist_coast_km", "water_frac_5km", "water_frac_20km", "sea_one_sidedness", "dist_port_km"]].median().round(2).to_string())
print("\ncoordinate quality per group")
print(pd.crosstab(st.group, st.coord_source).to_string())
