# step 04b, how much port and industry sits around every station, the port half of the coastal features
# 04's dist_port_km is the distance to the nearest port monitor, which is 0 at every port, so it can't tell a huge port from a small one
# these come from OpenStreetMap plus the port monitors themselves
#   dist_port_area_km     distance to the nearest port, an OSM port outline where OSM has one, the port monitor where it doesn't
#   port_area_frac_3km    share of the 3 km disc around the station that's mapped port area
#   port_infra_3km        piers, quays and berths within 3 km
#   cranes_5km            cranes within 5 km, they mark the cargo terminals
#   industrial_frac_3km   share of the 3 km disc that's industrial land, and the same at 5 km
# OSM in Korea misses some ports (Ulsan and the east coast ports), so the OSM counts are lower bounds there
# the OSM pulls are cached in data/osm, delete a file to fetch it again
# usage  python pipeline/04b_port_features.py

import json
import time
import requests
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union, transform
from shapely.strtree import STRtree
from common import DATA, STATIONS_FEAT, STATIONS_PORT

OSM = DATA / "osm"

# three public Overpass servers, tried in order when the cache is missing
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter"]
UA = {"User-Agent": "capstone-coastal-no2-research/1.0", "Accept": "application/json"}

# everything port-like in South Korea, port and terminal land, harbours, berths, piers, quays, cranes and moorings
Q_PORT = '[out:json][timeout:900];area["ISO3166-1"="KR"][admin_level=2]->.kr;(nwr["industrial"~"^(port|container_terminal)$"](area.kr);nwr["landuse"~"^(port|harbour)$"](area.kr);nwr["harbour"="yes"](area.kr);nwr["seamark:type"~"^(harbour|berth)$"](area.kr);nwr["port"](area.kr);nwr["man_made"~"^(pier|quay|crane)$"](area.kr);nwr["mooring"](area.kr););out geom;'

# industrial land over a box around South Korea (some mirrors don't know the country area, but a box works on all of them)
Q_INDUSTRIAL = '[out:json][timeout:900][bbox:33.0,124.5,38.7,131.0];(way["landuse"="industrial"];relation["landuse"="industrial"];);out geom;'

# lon and lat into metres on the Korea 2000 grid (EPSG:5179), so areas and distances come out in real units
to_m = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5179", always_xy=True).transform


def overpass(query, cache):
    """One Overpass answer, from the cache if there's a good one, otherwise from the servers, each tried a few times with growing waits since they get busy."""
    # a busy server sends back an html error page or an empty answer, so only trust a cache that's json with elements in it
    if cache.exists() and cache.read_text().lstrip().startswith("{"):
        cached = json.loads(cache.read_text())
        if cached.get("elements"):
            return cached
    for url in MIRRORS:
        for wait in (0, 60, 180):
            time.sleep(wait)
            try:
                r = requests.post(url, data={"data": query}, headers=UA, timeout=1500)
            except requests.RequestException as e:
                print("overpass", url, repr(e)[:80], flush=True)
                continue
            if r.ok and r.text.lstrip().startswith("{") and r.json().get("elements"):
                cache.write_text(r.text)
                return r.json()
            print("overpass", url, r.status_code, "trying again", flush=True)
    raise RuntimeError("every Overpass server refused, try again later")


def area_of(e):
    """The outer rings of an OSM way or multipolygon relation as one shape in metres, or None when it isn't an area."""
    if e["type"] == "way" and len(e.get("geometry", [])) >= 4:
        rings = [e["geometry"]]
    elif e["type"] == "relation":
        rings = [m["geometry"] for m in e.get("members", []) if m.get("role") == "outer" and len(m.get("geometry", [])) >= 4]
    else:
        return None
    polys = [Polygon([(p["lon"], p["lat"]) for p in r]) for r in rings]
    # buffer(0) repairs the self-crossing outlines OSM has here and there
    polys = [p.buffer(0) for p in polys if p.area > 0]
    return transform(to_m, unary_union(polys)) if polys else None


def shape_of(e):
    """Any OSM element as a point or a line in metres, for counting how many sit near a station."""
    if e["type"] == "node":
        return transform(to_m, Point(e["lon"], e["lat"]))
    pts = [(p["lon"], p["lat"]) for p in e.get("geometry", []) if p]
    if len(pts) >= 2:
        return transform(to_m, LineString(pts))
    return transform(to_m, Point(*pts[0])) if pts else None


def count_within(shapes, centres, r_m):
    """How many shapes touch the disc of radius r_m around each station."""
    tree = STRtree(shapes)
    return np.array([len(tree.query(c.buffer(r_m), predicate="intersects")) for c in centres])


def frac_within(union, centres, r_m):
    """The share of the disc of radius r_m around each station that a merged area covers."""
    return np.array([union.intersection(c.buffer(r_m)).area / (np.pi * r_m ** 2) for c in centres])


OSM.mkdir(exist_ok=True)
port_osm = overpass(Q_PORT, OSM / "port_features.json")["elements"]
ind_osm = overpass(Q_INDUSTRIAL, OSM / "industrial_landuse.json")["elements"]
st = pd.read_parquet(STATIONS_FEAT)
centres = [transform(to_m, Point(lo, la)) for la, lo in zip(st.lat, st.lon)]

# sort the port pull into port outlines, the piers, quays and berths, and the cranes
port_areas = []
infra = []
cranes = []
for e in port_osm:
    t = e.get("tags", {})
    if t.get("man_made") == "crane":
        cranes.append(shape_of(e))
    elif t.get("man_made") in ("pier", "quay") or t.get("seamark:type") == "berth" or "mooring" in t:
        infra.append(shape_of(e))
    elif t.get("industrial") in ("port", "container_terminal") or t.get("landuse") in ("port", "harbour") or t.get("harbour") == "yes" or t.get("seamark:type") == "harbour":
        a = area_of(e)
        if a is not None:
            port_areas.append(a)
infra = [g for g in infra if g is not None]
cranes = [g for g in cranes if g is not None]
port_union = unary_union(port_areas)
industrial = unary_union([a for a in (area_of(e) for e in ind_osm) if a is not None])
print(f"OSM  port outlines {len(port_areas)} ({port_union.area / 1e6:.1f} km2)  piers quays berths {len(infra)}  cranes {len(cranes)}  industrial land {industrial.area / 1e6:.0f} km2")

# the port monitors stand at the trade ports, so where OSM has no port outline the nearest monitor fills in
monitors = [c for c, g in zip(centres, st.group) if g == "port"]
d_area = np.array([port_union.distance(c) for c in centres]) / 1000
d_mon = np.array([min(c.distance(m) for m in monitors) for c in centres]) / 1000
out = pd.DataFrame({"code": st.code})
out["dist_port_area_km"] = np.minimum(d_area, d_mon).round(2)
out["port_area_frac_3km"] = frac_within(port_union, centres, 3000).round(4)
out["port_infra_3km"] = count_within(infra, centres, 3000)
out["cranes_5km"] = count_within(cranes, centres, 5000)
out["industrial_frac_3km"] = frac_within(industrial, centres, 3000).round(4)
out["industrial_frac_5km"] = frac_within(industrial, centres, 5000).round(4)

out.to_parquet(STATIONS_PORT, index=False)
print(f"\nwrote {STATIONS_PORT.name}  {len(out)} stations")
print(out.merge(st[["code", "group"]], on="code").groupby("group")[[c for c in out.columns if c != "code"]].median().round(3).to_string())
ports_tab = out.merge(st[["code", "name", "group"]], on="code")
print("\nport stations")
print(ports_tab[ports_tab.group == "port"].drop(columns=["code", "group"]).sort_values("cranes_5km", ascending=False).to_string(index=False))
