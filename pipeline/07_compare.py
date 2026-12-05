# step 07, the descriptive half, how GEMS columns line up with AirKorea surface NO2 at ports, coasts and inland, before any model
# every CI is a station bootstrap, resampling whole stations, since the hours at one station aren't independent of each other
# figures
#   fig1 and fig2  the two coast maps, pixel classes and NO2 on the GEMS footprints for one clear scan (drawn by maps.py)
#   p1  where the stations are and how well 03 managed to place them
#   p2  surface NO2 at the same column in each group, and how well the column tracks the surface hour to hour
#   p3  the surface to column ratio by group and by wind regime, the "is the link shifted at the coast" test
#   p4  why coastal pixels go missing, the QC outcome against the pixel's land fraction
#   p5  the same story in numbers, how often each station's pixel is usable and whether the kept scans miss the dirty hours

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from global_land_mask import globe
from common import PAIRS, STATIONS_FEAT, GEMS_DIR, AIRKOREA_HOURLY, COVERAGE, GROUP_ORDER, QC, DATA, FIGS, MAX_COORD_ERR, N_BOOT, NEAR_KM, KX, KY, land_fraction
import journal_style as js
import maps

js.apply()

# the scan on the coast maps, 4 July 2024 at 09:45 KST
MAP_SCAN = "20240704_0045"

# one random generator for every bootstrap below, seeded so the CIs come out the same on every run
rng = np.random.default_rng(0)

# the pairs from 06, only for stations placed well enough, plus surface ppb per unit column
# (the column is clipped at 0.05 so a near-zero column can't blow the ratio up)
pr = pd.read_parquet(PAIRS)
pr = pr[pr.coord_err_km <= MAX_COORD_ERR]
pr["ratio"] = pr.no2_ppb / pr.no2_e15.clip(lower=0.05)
st = pd.read_parquet(STATIONS_FEAT)
print(f"{len(pr):,} pairs, {pr.code.nunique()} stations, {pr.scan_time_utc.nunique()} scans")


def boot(d, fn):
    """A statistic with its 95% CI, from resampling whole stations with replacement and recomputing it each time."""
    codes = d.code.unique()
    idx = {c: np.where(d.code.values == c)[0] for c in codes}
    est = fn(d)
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[c] for c in rng.choice(codes, len(codes))])
        vals.append(fn(d.iloc[pick]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi


# hour-to-hour Spearman between column and surface, and the median ratio
rho = lambda d: spearmanr(d.no2_e15, d.no2_ppb).statistic
med_ratio = lambda d: np.median(d.ratio)

# the headline numbers per group, the hourly correlation, the correlation of station means (the spatial pattern), and the ratio
stats = []
for g in GROUP_ORDER:
    d = pr[pr.group == g]
    if d.code.nunique() < 3:
        continue
    r, rl, rh = boot(d, rho)
    m = d.groupby("code")[["no2_e15", "no2_ppb"]].mean()
    rs = spearmanr(m.no2_e15, m.no2_ppb).statistic
    # here the stations are the units, so resampling the rows of m directly gives the CI
    rsb = [spearmanr(*m.iloc[rng.integers(0, len(m), len(m))].values.T).statistic for _ in range(N_BOOT)]
    rsl, rsh = np.nanpercentile(rsb, [2.5, 97.5])
    q, ql, qh = boot(d, med_ratio)
    stats.append({"group": g, "stations": d.code.nunique(), "pairs": len(d), "rho_hourly": r, "rho_lo": rl, "rho_hi": rh, "rho_station_means": rs, "rho_sm_lo": rsl, "rho_sm_hi": rsh, "ratio_median": q, "ratio_lo": ql, "ratio_hi": qh, "surface_ppb_median": d.no2_ppb.median(), "gems_e15_median": d.no2_e15.median()})
stats = pd.DataFrame(stats)
stats.to_csv(DATA / "compare_stats_by_group.csv", index=False)
print(stats.round(3).to_string())

# fig1 and fig2, the coast maps, their basemap tiles come from Esri so this part needs the internet
scan = sorted(GEMS_DIR.glob(f"*/*_{MAP_SCAN}_*.parquet"))
if scan:
    coast = maps.load_scan(scan[0])
    print("coast map pixels per class", coast.ptype.value_counts().reindex(maps.CLASS_ORDER, fill_value=0).to_dict())
    js.save(maps.pixel_class_map(coast), "fig1_gems_pixel_classes_map", outdir=FIGS)
    js.save(maps.no2_map(coast), "fig2_gems_no2_map", outdir=FIGS)
else:
    print("scan", MAP_SCAN, "isn't downloaded, skipping the coast maps")

# p1, the stations on a land and sea background, and how each one was placed
fig, ax = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"width_ratios": [1.5, 1]})
gx, gy = np.linspace(124.3, 131.1, 600), np.linspace(33.0, 38.7, 600)
land = globe.is_land(*np.meshgrid(gy, gx, indexing="ij"))
ax[0].pcolormesh(gx, gy, land, cmap=plt.matplotlib.colors.ListedColormap(["#eef3f6", "#e9e6dc"]), shading="auto", zorder=0)
for g, mk, sz in [("inland", "o", 14), ("coastal", "o", 26), ("port", "D", 46)]:
    d = st[st.group == g]
    ax[0].scatter(d.lon, d.lat, s=sz, marker=mk, c=js.GROUP[g], edgecolor="white", linewidths=0.6, zorder=3, label=f"{g} (n={len(d)})")
ax[0].set_xlim(124.3, 131.1)
ax[0].set_ylim(33.0, 38.7)
ax[0].set_aspect(1 / np.cos(np.radians(36)))
ax[0].grid(False)
ax[0].legend(loc="lower right")
ax[0].set_title("a   AirKorea stations by group, ports are AirKorea's own port network")
# the placement sources from best to roughest, as 03 writes them
src_order = ["osm_building", "osm_road", "osm_area", "emd_centroid", "sig_centroid"]
ct = pd.crosstab(st.coord_source, st.group).reindex(index=[s for s in src_order if s in st.coord_source.unique()], columns=GROUP_ORDER, fill_value=0)
y = np.arange(len(ct))
for j, g in enumerate(GROUP_ORDER):
    ax[1].barh(y + (j - 1) * 0.26, ct[g], height=0.24, color=js.GROUP[g], label=g)
    for yi, v in zip(y, ct[g]):
        if v:
            ax[1].text(v + 1, yi + (j - 1) * 0.26, str(v), va="center", fontsize=8.5, color=js.INK_2)
ax[1].set_yticks(y)
ax[1].set_yticklabels(ct.index)
ax[1].invert_yaxis()
ax[1].set_xlabel("Stations")
ax[1].set_title("b   How each station was placed")
ax[1].legend(loc="lower right")
fig.tight_layout()
placed = st[st.coord_err_km <= MAX_COORD_ERR]
js.title_block(fig, f"{len(placed)} of {len(st)} stations are placed within {MAX_COORD_ERR:.0f} km, {(placed.group == 'port').sum()} of {(st.group == 'port').sum()} ports among them", "Only stations placed this well go into the comparison and the model")
fig.subplots_adjust(top=0.86)
js.save(fig, "p1_station_map", outdir=FIGS)

# p2, surface NO2 at the same column in each group, then how well the column tracks it hour to hour
# the same column bins for every group, one unit of 10^15 wide, and a bin needs 150 pairs to be drawn
col_edges = np.arange(0, 15.01, 1.0)
col_mids = 0.5 * (col_edges[:-1] + col_edges[1:])
curves = {}
for g in GROUP_ORDER:
    d = pr[pr.group == g]
    q = d.groupby(pd.cut(d.no2_e15, col_edges, include_lowest=True), observed=False).no2_ppb.agg(med="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75), n="size")
    q.loc[q.n < 150, ["med", "q1", "q3"]] = np.nan
    curves[g] = q

# how much higher ports read than inland at the same column, the median over the bins both groups have
both = curves["port"].med.notna() & curves["inland"].med.notna()
port_extra = float((curves["port"].med[both] - curves["inland"].med[both]).median())

# each station's own hour-to-hour Spearman, for stations with at least 200 pairs
per_station = pd.DataFrame([{"group": g, "rho": rho(d)} for (g, code), d in pr.groupby(["group", "code"]) if len(d) >= 200])

fig, ax = js.figure(w=180, h=82, ncols=2, gridspec_kw={"width_ratios": [1.5, 1]})
for g in GROUP_ORDER:
    q = curves[g]
    # coastal sits right on top of inland, so only the two ends get a band
    if g != "coastal":
        ax[0].fill_between(col_mids, q.q1, q.q3, color=js.GROUP[g], alpha=0.14, linewidth=0)
    ax[0].plot(col_mids, q.med, color=js.GROUP[g], lw=2.2)
    last = q.med.last_valid_index()
    js.label_value(ax[0], col_mids[list(q.index).index(last)], q.med[last], g, dx=5, size=8.5, color=js.GROUP[g])
ax[0].set_xlim(0, 16.5)
ax[0].set_ylim(0, None)
ax[0].set_xlabel("GEMS tropospheric NO$_2$ (10$^{15}$ molec cm$^{-2}$)")
ax[0].set_ylabel("AirKorea surface NO$_2$ (ppb)")
ax[0].set_title("Surface NO$_2$ at each column level")
js.despine(ax[0])
js.panel_tag(ax[0], "a")

# the station dots jittered sideways, with the pooled group value and its station-bootstrap CI beside them
# the jitter has its own generator, so it never shifts the bootstrap draws below
rng_p2 = np.random.default_rng(0)
st_rho = stats.set_index("group")
for i, g in enumerate(GROUP_ORDER):
    r = per_station[per_station.group == g].rho
    ax[1].scatter(i + rng_p2.uniform(-0.18, 0.18, len(r)), r, s=9, color=js.GROUP[g], alpha=0.35, linewidths=0, zorder=2)
    s = st_rho.loc[g]
    js.dotwhisker(ax[1], i + 0.32, s.rho_hourly, s.rho_lo, s.rho_hi, js.INK)
    js.label_value(ax[1], i + 0.32, s.rho_hourly, f"{s.rho_hourly:.2f}", dx=7, size=8.5, bbox=js.LABEL_BOX)
ax[1].set_xticks(range(len(GROUP_ORDER)))
ax[1].set_xticklabels(GROUP_ORDER)
for tick, g in zip(ax[1].get_xticklabels(), GROUP_ORDER):
    tick.set_color(js.GROUP[g])
ax[1].set_xlim(-0.5, len(GROUP_ORDER) - 0.25)
ax[1].set_ylim(0, 0.85)
ax[1].set_ylabel("Hour-to-hour Spearman")
ax[1].set_title("How well the column tracks the surface")
js.despine(ax[1])
js.panel_tag(ax[1], "b")
fig.subplots_adjust(top=0.76, bottom=0.14, wspace=0.28)
js.title_block(fig, f"At the same GEMS column ports read about {port_extra:.0f} ppb more surface NO$_2$, and track it worst hour to hour", "a: median per column bin, band the middle half of hours. b: dots single stations, black all hours pooled, 95% CI")
js.save(fig, "p2_column_vs_surface", outdir=FIGS)
print(f"p2  ports read {port_extra:.2f} ppb above inland at the same column, per-station hour-to-hour Spearman medians {per_station.groupby('group').rho.median().round(2).to_dict()}")

# p3, the ratio (surface ppb per unit column) by group, and by wind regime at the coastal and port stations
reg_order = ["sea_breeze", "synoptic_onshore", "calm_or_alongshore", "offshore"]
REG_TICK = {"sea_breeze": "sea breeze", "synoptic_onshore": "synoptic\nonshore", "calm_or_alongshore": "calm or\nalongshore", "offshore": "offshore"}
c = pr[pr.group != "inland"]
rr = []
for r in reg_order:
    d = c[c.regime == r]
    if d.code.nunique() >= 3:
        rr.append((r, *boot(d, med_ratio), len(d)))
inl = pr[pr.group == "inland"]
ref = boot(inl, med_ratio) if inl.code.nunique() >= 3 else (np.nan, np.nan, np.nan)
fig, ax = js.figure(w=180, h=88, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1, 1.4]})
for i, s in stats.reset_index(drop=True).iterrows():
    js.dotwhisker(ax[0], i, s.ratio_median, s.ratio_lo, s.ratio_hi, js.GROUP[s.group])
    js.label_value(ax[0], i, s.ratio_median, f"{s.ratio_median:.1f}", dx=7)
ax[0].set_xticks(range(len(stats)))
ax[0].set_xticklabels([f"{g}\n{n} stations" for g, n in zip(stats.group, stats.stations)])
ax[0].set_xlim(-0.5, len(stats) - 0.5)
ax[0].set_ylabel("Surface ppb per 10$^{15}$ molec cm$^{-2}$ (median)")
ax[0].set_title("By station group")
js.panel_tag(ax[0], "a")
js.despine(ax[0])
# the inland band is the reference every coastal regime gets read against
ax[1].axhspan(ref[1], ref[2], color=js.GROUP["inland"], alpha=0.12, lw=0, zorder=0)
ax[1].axhline(ref[0], color=js.GROUP["inland"], lw=1.2, zorder=1)
ax[1].text(1.5, ref[2], "inland, 95% CI", ha="center", va="bottom", fontsize=8, color=js.GROUP["inland"])
for i, (r, m, lo, hi, n) in enumerate(rr):
    js.dotwhisker(ax[1], i, m, lo, hi, js.REGIME[r.replace("_", " ")])
    js.label_value(ax[1], i, m, f"{m:.1f}", dx=7)
ax[1].set_xticks(range(len(rr)))
ax[1].set_xticklabels([f"{REG_TICK[r]}\nn={n:,}" for r, _, _, _, n in rr])
ax[1].set_xlim(-0.5, max(len(rr), 1) - 0.5)
ax[1].set_title("Coastal and port stations by wind regime")
js.panel_tag(ax[1], "b")
js.despine(ax[1])
ratio_of = stats.set_index("group").ratio_median
js.title_block(fig, f"Ports read {ratio_of.get('port', np.nan):.1f} ppb of surface NO$_2$ per unit column, inland stations {ratio_of.get('inland', np.nan):.1f}", "Median surface to column ratio with 95% station-bootstrap CI, n = station-scan pairs")
fig.subplots_adjust(top=0.80, bottom=0.2, wspace=0.08)
js.save(fig, "p3_ratio_by_group_and_regime", outdir=FIGS)

# p4, why coastal pixels go missing, every Korea pixel with its QC outcome, and where the bright surface flag fires
# two million pixels sampled from every scan is plenty, and a 7 by 7 land check keeps it quick
files = sorted(GEMS_DIR.glob("*/*.parquet"))
raw = pd.concat([pd.read_parquet(f, columns=["lat", "lon", "flag", "algo_flag", "cloud_fraction", "glint", "sza", "vza", "no2_trop"]) for f in files], ignore_index=True)
raw = raw.sample(min(len(raw), 2_000_000), random_state=0)
raw["lf"] = land_fraction(raw.lat.values, raw.lon.values, n=7)

# one reason per pixel, checked in this order, and bit 5 (value 32) of the quality flags is the bright surface flag (reflectance at 440 nm over 15%)
cloudy = raw.cloud_fraction >= QC["cf_max"]
bright = (raw.algo_flag.fillna(0).astype(int) & 32) > 0
passed = (raw.flag <= QC["flag_max"]) & ~cloudy & (raw.sza <= QC["sza_max"]) & (raw.vza <= QC["vza_max"]) & raw.no2_trop.notna()
raw["outcome"] = np.select([passed, cloudy, bright], ["passes QC", "cloud", "bright surface (R440 > 15%)"], "other flags")
raw["lf_bin"] = pd.cut(raw.lf, np.linspace(0, 1, 11), include_lowest=True)
share = pd.crosstab(raw.lf_bin, raw.outcome, normalize="index")
outs = ["passes QC", "bright surface (R440 > 15%)", "other flags", "cloud"]
ocol = {"passes QC": "#1f5aa8", "bright surface (R440 > 15%)": "#b07d2b", "other flags": "#5b9be6", "cloud": "#d6d4cc"}
share = share.reindex(columns=[o for o in outs if o in share.columns])

# pass rates for the three pixel classes, mixed pixels are 20 to 80% land
mixed = raw[(raw.lf > 0.2) & (raw.lf < 0.8)]
pass_mixed = 100 * (mixed.outcome == "passes QC").mean()
pass_land = 100 * (raw[raw.lf >= 0.8].outcome == "passes QC").mean()
pass_ocean = 100 * (raw[raw.lf <= 0.2].outcome == "passes QC").mean()
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(share))
bottom = np.zeros(len(share))
for o in share.columns:
    ax[0].bar(x, share[o], bottom=bottom, width=0.82, color=ocol[o], edgecolor="white", linewidth=2, label=o)
    bottom += share[o].values
ax[0].set_xticks(x)
ax[0].set_xticklabels([f"{max(iv.left, 0):.1f}-{iv.right:.1f}" for iv in share.index], rotation=0, fontsize=9)
ax[0].set_xlabel("Land fraction inside the GEMS pixel (0 = all sea)")
ax[0].set_ylabel("Share of pixels")
ax[0].set_ylim(0, 1)
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
ax[0].set_title(f"a   What happens to every Korea pixel, {len(files)} scans")

# among the pixels that aren't cloudy, how often the bright surface flag fires, on a 0.1 degree grid
clear = raw[~cloudy.loc[raw.index]]
cl_bright = (clear.algo_flag.fillna(0).astype(int) & 32) > 0
ex, ey = np.arange(124.0, 132.01, 0.1), np.arange(33.0, 39.01, 0.1)
n_all, _, _ = np.histogram2d(clear.lon, clear.lat, bins=[ex, ey])
n_b, _, _ = np.histogram2d(clear.lon[cl_bright], clear.lat[cl_bright], bins=[ex, ey])
# a grid cell needs 20 clear pixels before its share means anything
frac = np.where(n_all >= 20, n_b / np.maximum(n_all, 1), np.nan)
pm = ax[1].pcolormesh(ex, ey, frac.T, cmap="YlOrBr", vmin=0, vmax=max(0.3, np.nanpercentile(frac, 99)), shading="flat")
gx, gy = np.linspace(124.0, 132.0, 500), np.linspace(33.0, 39.0, 500)
ax[1].contour(gx, gy, globe.is_land(*np.meshgrid(gy, gx, indexing="ij")).astype(float), levels=[0.5], colors=js.INK, linewidths=0.6)
fig.colorbar(pm, ax=ax[1], shrink=0.85, label="Share of cloud-free pixels flagged R440 > 15%")
ax[1].set_xlim(124.3, 130.9)
ax[1].set_ylim(33.0, 38.7)
ax[1].set_aspect(1 / np.cos(np.radians(36)))
ax[1].grid(False)
ax[1].set_title("b   Where the bright surface flag fires")
fig.tight_layout()
js.title_block(fig, f"Coastal pixels pass QC {pass_mixed:.0f}% of the time, open sea {pass_ocean:.0f}%", "Mixed pixels are 20 to 80% land, the bright surface flag fires along the west and southwest tidal flats")
fig.subplots_adjust(top=0.84)
js.save(fig, "p4_qc_by_land_fraction", outdir=FIGS)
share.round(3).to_csv(DATA / "qc_outcome_by_land_fraction.csv")
print("\nQC outcome by land fraction")
print(share.round(3).to_string())
print(f"\nmixed pixels passing QC {pass_mixed:.1f}%  vs land {pass_land:.1f}%  vs ocean {pass_ocean:.1f}%")

# p5, the coverage story in numbers, from every scan on disk
# for each station, how often its own GEMS pixel gives a usable retrieval, set against the open sea pixels from p4
# and whether keeping only the usable scans samples cleaner hours, with AirKorea at every scan hour as the truth
# the column over every retrieval that has a value, flagged ones too, is a shakier second look at the same thing
cst = st[st.coord_err_km <= MAX_COORD_ERR].reset_index(drop=True)
sxy = np.c_[cst.lon * KX, cst.lat * KY]
parts = []
for f in files:
    g = pd.read_parquet(f, columns=["lon", "lat", "flag", "cloud_fraction", "sza", "vza", "no2_trop", "pixel_time_utc"])
    dist, idx = cKDTree(np.c_[g.lon * KX, g.lat * KY]).query(sxy)
    near = dist <= NEAR_KM
    p = g.iloc[idx[near]]
    usable = (p.flag <= QC["flag_max"]) & (p.cloud_fraction < QC["cf_max"]) & (p.sza <= QC["sza_max"]) & (p.vza <= QC["vza_max"]) & p.no2_trop.notna()
    parts.append(pd.DataFrame({"code": cst.code.values[near], "pixel_time_utc": p.pixel_time_utc.array, "usable": usable.values, "no2_e15": p.no2_trop.values / 1e15}))
cov = pd.concat(parts, ignore_index=True)
cov["hour_start_utc"] = cov.pixel_time_utc.dt.floor("h")
ak = pd.read_parquet(AIRKOREA_HOURLY, columns=["code", "hour_start_utc", "no2_ppb"])
ak["code"] = ak.code.astype(str)
cov = cov.merge(ak, on=["code", "hour_start_utc"], how="left").merge(cst[["code", "group"]], on="code")

# one row per station per scan, saved so 10 can split coverage by season without reading every scan again
cov[["code", "group", "pixel_time_utc", "usable", "no2_e15", "no2_ppb"]].to_parquet(COVERAGE, index=False)

# per station, the usable share, and surface and column means over all scans against only the kept ones
kept = cov[cov.usable]
by = cov.groupby("code")
cs = pd.DataFrame({"group": by.group.first(), "scans": by.size(), "usable": by.usable.mean(), "surf_all": by.no2_ppb.mean(), "surf_kept": kept.groupby("code").no2_ppb.mean(), "col_all": by.no2_e15.mean(), "col_kept": kept.groupby("code").no2_e15.mean()})
cs["surf_ratio"] = cs.surf_kept / cs.surf_all
cs["col_ratio"] = cs.col_kept / cs.col_all
cs["surf_quartile"] = pd.qcut(cs.surf_all, 4, labels=["Q1 cleanest", "Q2", "Q3", "Q4 dirtiest"])
cs.reset_index().round(4).to_csv(DATA / "coverage_by_station.csv", index=False)


def boot_mean(x):
    """The mean of per-station values with its 95% CI, resampling the stations."""
    x = np.asarray(x.dropna())
    b = [rng.choice(x, len(x)).mean() for _ in range(N_BOOT)]
    return x.mean(), *np.percentile(b, [2.5, 97.5])


# the same three numbers for each group and for each quarter of stations by how dirty they are
sets = [(g, cs[cs.group == g]) for g in GROUP_ORDER] + [(q, cs[cs.surf_quartile == q]) for q in cs.surf_quartile.cat.categories]
rows = []
for name, d in sets:
    u, ulo, uhi = boot_mean(d.usable)
    r, rlo, rhi = boot_mean(d.surf_ratio - 1)
    c, clo, chi = boot_mean(d.col_ratio - 1)
    rows.append({"set": name, "stations": len(d), "surf_ppb": d.surf_all.mean(), "usable_share": u, "usable_lo": ulo, "usable_hi": uhi, "surface_kept_vs_all": r, "surface_lo": rlo, "surface_hi": rhi, "column_kept_vs_all": c, "column_lo": clo, "column_hi": chi})
for name, v in [("pixels: open sea", pass_ocean), ("pixels: mixed", pass_mixed), ("pixels: land", pass_land)]:
    rows.append({"set": name, "usable_share": v / 100})
cv = pd.DataFrame(rows)
cv.round(4).to_csv(DATA / "coverage_by_group.csv", index=False)
cvi = cv.set_index("set")
port_u = 100 * cvi.usable_share["port"]

# the gap in percentage points, since a relative percent reads too easily as points next to a 42% share
gap = pass_ocean - port_u
print(f"\ncoverage over {len(files)} scans  port station pixels usable {port_u:.1f}% of scans, coastal {100 * cvi.usable_share['coastal']:.1f}%, inland {100 * cvi.usable_share['inland']:.1f}%, open sea pixels {pass_ocean:.1f}%")
print(f"so port pixels give a usable retrieval {abs(gap):.1f} points {'less' if gap > 0 else 'more'} often than open sea")
print(cv.round(3).to_string(index=False))

# p5 figure, the usable share by group against the pixel classes, then the sampling bias by how dirty the station is
fig, ax = js.figure(w=180, h=88, ncols=2, gridspec_kw={"width_ratios": [1, 1.45]})
for i, g in enumerate(GROUP_ORDER):
    s = cvi.loc[g]
    js.dotwhisker(ax[0], i, 100 * s.usable_share, 100 * s.usable_lo, 100 * s.usable_hi, js.GROUP[g])
    js.label_value(ax[0], i, 100 * s.usable_share, f"{100 * s.usable_share:.1f}%", dx=7, bbox=js.LABEL_BOX)
# the pixel-class lines are named in a small legend in the empty upper right, so no text sits near a line
for name, key in [("open sea", "ocean"), ("mixed", "mixed"), ("land", "land")]:
    v = 100 * cvi.usable_share[f"pixels: {name}"]
    ax[0].axhline(v, color=js.CLASS[key], lw=1, ls="--", zorder=1, label=f"{name} {v:.1f}%")
ax[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=7.5, handlelength=1.6, title="all pixels", title_fontsize=7.5, alignment="left")
ax[0].set_xticks(range(len(GROUP_ORDER)))
ax[0].set_xticklabels([f"{g}\nn={int(cvi.stations[g])}" for g in GROUP_ORDER])
ax[0].set_xlim(-0.5, len(GROUP_ORDER) - 0.3)
ax[0].margins(y=0.12)
ax[0].set_ylabel("Scans with a usable retrieval (%)")
ax[0].set_title("Usable retrievals")
js.panel_tag(ax[0], "a")
js.despine(ax[0])
order = list(cs.surf_quartile.cat.categories) + GROUP_ORDER
for i, name in enumerate(order):
    s = cvi.loc[name]
    col = js.GROUP[name] if name in js.GROUP else js.ACCENT
    x = i + (0.6 if name in js.GROUP else 0)
    js.dotwhisker(ax[1], x, 100 * s.surface_kept_vs_all, 100 * s.surface_lo, 100 * s.surface_hi, col)
    # the value sits past the far end of its whisker, away from the zero line, so neighbouring points never cover it
    text = f"{100 * s.surface_kept_vs_all:+.1f}%"
    if s.surface_kept_vs_all >= 0:
        js.label_value(ax[1], x, 100 * s.surface_hi, text, dy=5, ha="center", va="bottom", size=8, bbox=js.LABEL_BOX)
    else:
        js.label_value(ax[1], x, 100 * s.surface_lo, text, dy=-5, ha="center", va="top", size=8, bbox=js.LABEL_BOX)
js.zero_line(ax[1])
ax[1].margins(y=0.2)
ax[1].yaxis.set_major_locator(plt.MultipleLocator(2))
ax[1].set_xticks([i + (0.6 if n in js.GROUP else 0) for i, n in enumerate(order)])
# the quarters keep just their Q number, the axis label says which end is clean
ax[1].set_xticklabels([f"{n.split(' ')[0]}\n{cvi.surf_ppb[n]:.0f}" for n in order], fontsize=8)
ax[1].set_xlabel("Station quarters, Q1 cleanest, and groups (mean ppb)")
ax[1].set_ylabel("Surface NO$_2$, kept vs all (%)")
ax[1].set_title("Do kept scans miss the dirty hours")
js.panel_tag(ax[1], "b")
js.despine(ax[1])
q4 = cvi.loc["Q4 dirtiest"]
js.title_block(fig, f"Port pixels give a usable retrieval {port_u:.0f}% of the time, {abs(gap):.1f} points {'less' if gap > 0 else 'more'} often than open sea", f"{len(files)} scans, each station's own pixel within {NEAR_KM} km, 95% station-bootstrap CI. Dirtiest quarter of stations: kept scans {100 * q4.surface_kept_vs_all:+.1f}% surface NO$_2$")
fig.subplots_adjust(top=0.78, bottom=0.25, wspace=0.32)
js.save(fig, "p5_coverage_and_sampling", outdir=FIGS)
