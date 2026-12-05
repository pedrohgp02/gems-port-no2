# step 03, puts every AirKorea station on the map, since the AirKorea file only gives an address
# the goal was AirKorea's official station coordinates (the 측정소정보 API on data.go.kr), but a key there needs a Korean phone number, which I don't have
# so for now every position comes from geocoding the address instead, and the 3 km cut later on keeps the rough ones out of the analysis
# each station gets the best position it can, in this order
#   OpenStreetMap (Nominatim), kept only when the hit lands inside the district the address names
#   the centre of the 읍면동 the address names, and failing that the centre of its 시군구, both flagged as rough
# every station ends up with a coord_source and a rough error in km, and 07 to 10 drop anything placed worse than 3 km
# Nominatim answers are cached in data/nominatim_cache.json, so a rerun is instant and doesn't hammer their server

import json
import time
import requests
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point
from common import DATA, STATIONS_RAW, STATIONS_GEO

MAPS = DATA / "maps"
CACHE = DATA / "nominatim_cache.json"

# Nominatim's usage rules ask every client to say who it is
UA = {"User-Agent": "capstone-gems-no2-station-geocoder/1.0"}

# the first word of an address is the province, mapped to the two-digit code the district maps use (addresses use both the short and the long spelling)
SIDO = {"서울": "11", "부산": "21", "대구": "22", "인천": "23", "광주": "24", "대전": "25", "울산": "26", "세종": "29", "경기": "31", "강원": "32", "충북": "33", "충청북": "33", "충남": "34", "충청남": "34", "전북": "35", "전라북": "35", "전남": "36", "전라남": "36", "경북": "37", "경상북": "37", "경남": "38", "경상남": "38", "제주": "39"}

# Nominatim address types that mean the hit is one building or site, so the position is close to exact
BUILDING_TYPES = {"building", "house", "amenity", "office", "shop", "man_made", "industrial", "craft", "school", "university", "tourism", "leisure"}

# the 2018 maps are older than two changes, 인천 남구 became 미추홀구, and 군위군 moved from 경북 to 대구
RENAMED = {"미추홀구": "남구"}


def load_polys(path):
    """The district outlines in a GeoJSON file, as (code, name, polygon) tuples."""
    feats = json.load(open(path))["features"]
    return [(f["properties"]["code"], f["properties"]["name"], shape(f["geometry"])) for f in feats]


# 시군구 (city and county) and 읍면동 (town and neighbourhood) outlines from 2018
SIG = load_polys(MAPS / "skorea-municipalities-2018-geo.json")
EMD = load_polys(MAPS / "skorea-submunicipalities-2018-geo.json")


def find_sig(addr):
    """The 시군구 polygon an address sits in, matched on its second and third words."""
    tok = [RENAMED.get(w, w) for w in addr.replace(",", " ").split()]
    sido = next((v for k, v in SIDO.items() if tok[0].startswith(k)), None)
    # 군위군 addresses now say 대구, but in the 2018 maps it still sits under 경북
    if "군위군" in tok:
        sido = "37"
    if sido is None:
        return None
    # 세종 is a single district, so any 세종 address belongs to it
    if sido == "29":
        return next((s for s in SIG if s[0][:2] == "29"), None)
    cands = [s for s in SIG if s[0][:2] == sido]
    # the two words together first (a city and its ward, written as one name in the maps), then the second word alone
    for want in ["".join(tok[1:3]), tok[1] if len(tok) > 1 else ""]:
        hit = [s for s in cands if s[1] == want]
        if hit:
            return hit[0]
    return None


def find_emd(addr, sig):
    """The 읍면동 polygon an address names, inside its 시군구. Rural addresses name it directly, road addresses put it in brackets at the end, like (OO동)."""
    if sig is None:
        return None
    words = addr.replace("(", " ").replace(")", " ").replace(",", " ").split()
    for w in words:
        if w.endswith(("읍", "면", "동")) and len(w) > 1:
            hit = [e for e in EMD if e[0][:5] == sig[0] and e[1] == w]
            if hit:
                return hit[0]
    return None


cache = json.load(open(CACHE)) if CACHE.exists() else {}


def nominatim(q):
    """Nominatim's answer to one query, from the cache when we've asked before, otherwise from the server at most once a second (their usage rule)."""
    if q not in cache:
        r = requests.get("https://nominatim.openstreetmap.org/search", params={"q": q, "format": "jsonv2", "countrycodes": "kr", "limit": 5}, headers=UA, timeout=30)
        cache[q] = r.json() if r.ok else []
        time.sleep(1.1)
    return cache[q]


def queries(addr, name=None):
    """
    The searches to try for one station, most precise first, without repeats.
    The full address, then without the bracket bit, then road and number with the province and city in front, then the road alone.
    Port stations also get a try with the harbour's own name, a harbour hit is a few km wide but still way better than a district centre.
    """
    base = addr.split("(")[0].strip()
    tok = base.split()
    qs = [addr, base]
    if len(tok) > 3:
        qs.append(" ".join(tok[-2:]) + " " + " ".join(tok[:2]))
        if any(c.isdigit() for c in tok[-1]):
            qs.append(" ".join([tok[-2]] + tok[:2]))
    if name:
        qs.append(name.replace(" ", "") + " " + " ".join(tok[:2]))
        qs.append(name.split("(")[0].replace(" ", ""))
    return [q for i, q in enumerate(qs) if q and q not in qs[:i]]


def osm_coords(addr, sig, name=None):
    """The first OSM hit that lands inside the station's district, as (lat, lon, kind, error in km), or None when nothing does."""
    for q in queries(addr, name):
        for hit in nominatim(q):
            lat = float(hit["lat"])
            lon = float(hit["lon"])
            # throw away anything outside the district the address names, OSM loves a same-named road somewhere else in the country
            if sig is not None and not sig[2].buffer(0.01).contains(Point(lon, lat)):
                continue
            # the size of the hit's bounding box in km says how big the thing it found is
            bb = [float(x) for x in hit.get("boundingbox", [lat, lat, lon, lon])]
            span = float(np.hypot((bb[1] - bb[0]) * 111, (bb[3] - bb[2]) * 111 * np.cos(np.radians(lat))))
            at = hit.get("addresstype", "")
            kind = "osm_building" if at in BUILDING_TYPES else "osm_road" if at == "road" or hit.get("category") == "highway" else "osm_area"
            # a building pins the station to about 200 m, but a road or village hit could be anywhere along it, so half its size is the honest error
            err = 0.2 if kind == "osm_building" else max(0.5, span / 2)
            return lat, lon, kind, round(err, 2)
    return None


def centre_of(poly, kind):
    """A district's centre as a fallback position, with half the district's width as its error."""
    return poly.centroid.y, poly.centroid.x, kind, round(float(np.sqrt(poly.area) * 111 / 2), 2)


st = pd.read_parquet(STATIONS_RAW)
rows = []
for i, s in st.iterrows():
    addr = str(s.addr or "").strip()
    sig = find_sig(addr) if addr else None
    emd = find_emd(addr, sig)
    # port stations (network 항만) also search on their own name, see queries()
    res = osm_coords(addr, sig, s["name"] if s.network == "항만" else None) if addr else None
    # nothing usable from OSM, so fall back to the smallest district we can name
    if res is None and emd is not None:
        res = centre_of(emd[2], "emd_centroid")
    if res is None and sig is not None:
        res = centre_of(sig[2], "sig_centroid")
    lat, lon, src, err = res if res else (np.nan, np.nan, "none", np.nan)
    rows.append({"code": s.code, "lat": lat, "lon": lon, "coord_source": src, "coord_err_km": err})
    # print progress and save the cache every 50 stations, so a stopped run keeps everything it already asked
    if i % 50 == 0:
        print(f"{i}/{len(st)}  {s['name']}  {src}  err~{err} km", flush=True)
        json.dump(cache, open(CACHE, "w"), ensure_ascii=False)
json.dump(cache, open(CACHE, "w"), ensure_ascii=False)

geo = st.merge(pd.DataFrame(rows), on="code", how="left")
geo.to_parquet(STATIONS_GEO, index=False)
print("\nwrote", STATIONS_GEO.name, len(geo), "stations")
print(geo.coord_source.value_counts().to_string())
print("\nport stations")
print(geo[geo.network == "항만"][["name", "addr", "lat", "lon", "coord_source", "coord_err_km"]].to_string())
