# step 10, the season split, the full-year results broken into winter, spring, summer and autumn
# seasons go by KST month, December to February is winter, March to May spring, June to August summer, September to November autumn
# December 2024 sits with January and February 2024, so winter is the two ends of one year, not one continuous winter
# the preregistration calls this split exploratory and the win line is judged on the full year only, so nothing here is a verdict
# no model gets retrained, every prediction is 09's full-year out-of-fold answer, split by the season it falls in
# CIs are 95% station bootstraps, resampling whole stations
# figures
#   s1  does the correction hold in every season, port bias before and after, coastal and inland bias after, and the port RMSE change
#   s2  what changes between seasons, the surface to column ratio, the hourly correlation, the wind regimes at the coast, and usable retrievals
# usage  python pipeline/10_seasons.py     after 07 and 09

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import PAIRS, MODEL_PRED, COVERAGE, GEMS_DIR, DATA, FIGS, GROUP_ORDER, MAX_COORD_ERR, N_BOOT, FORWARD, WIN_PORT_ABS_BIAS, WIN_INLAND_ABS_BIAS
import journal_style as js

js.apply()

SEASONS = ["winter", "spring", "summer", "autumn"]
SEASON_OF = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}

# the coastal wind regimes from 06, and how s2 labels them
REGIMES = ["sea_breeze", "synoptic_onshore", "calm_or_alongshore", "offshore"]
REG_LABEL = {"sea_breeze": "sea breeze", "synoptic_onshore": "synoptic\nonshore", "calm_or_alongshore": "calm or\nalongshore", "offshore": "offshore"}

# one random generator for every bootstrap, seeded so the CIs come out the same on every run
rng = np.random.default_rng(0)


def season_of(t):
    """The season of each UTC timestamp, by its month in Korea."""
    return t.dt.tz_convert("Asia/Seoul").dt.month.map(SEASON_OF)


def draws(n):
    """Bootstrap weights, one row per resample, each row counting how often each of n stations got drawn."""
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)]).astype(float)


def wsum(W, x):
    """Weighted sums row by row, written out instead of a matrix product, which throws false overflow warnings on this Mac."""
    return (W * x).sum(axis=1)


def boot(d, cols, fn):
    """A statistic on a few columns with its 95% CI, from resampling whole stations. Returns the estimate, low and high."""
    a = d[cols].to_numpy(dtype=float)
    codes = d.code.to_numpy()
    idx = [np.where(codes == c)[0] for c in pd.unique(codes)]
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        vals.append(fn(a[pick]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return fn(a), lo, hi


def boot_stations(x):
    """The mean of one value per station, every station weighted the same (as in 07's coverage numbers), with its 95% CI."""
    x = np.asarray(x, dtype=float)
    b = [rng.choice(x, len(x)).mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return x.mean(), lo, hi


# hour-to-hour Spearman on two columns, and the median of one
rho = lambda a: spearmanr(a[:, 0], a[:, 1]).statistic
median = lambda a: np.median(a[:, 0])

# how much each season contributes, the scans on disk against the days in the season (the scan time is in each file name)
names = [f.name.split("_") for f in GEMS_DIR.glob("*/*.parquet")]
scan_t = pd.Series(pd.to_datetime([n[3] + n[4] for n in names], format="%Y%m%d%H%M", utc=True))
scans = season_of(scan_t).value_counts().reindex(SEASONS)
days = season_of(pd.Series(pd.date_range("2024-01-01", "2024-12-31", freq="D", tz="Asia/Seoul"))).value_counts().reindex(SEASONS)
print("scans on disk", scans.to_dict(), "| per day", (scans / days).round(1).to_dict(), flush=True)

# the bias and RMSE of the general and forward models, for every season and group
m = pd.read_parquet(MODEL_PRED, columns=["code", "group", "regime", "pixel_time_utc", "no2_ppb", "general", FORWARD])
m["season"] = season_of(m.pixel_time_utc)
print(f"{len(m):,} out-of-fold predictions |", m.groupby("season").size().reindex(SEASONS).to_dict(), flush=True)
rows = []
for s in SEASONS:
    for g in GROUP_ORDER:
        d = m[(m.season == s) & (m.group == g)]
        # per-station sums, so each resample is just a reweighting of the stations (the same fast bootstrap as 09)
        n = d.groupby("code", sort=False).size().to_numpy(dtype=float)
        W = draws(len(n))
        N = wsum(W, n)
        row = {"season": s, "group": g, "stations": len(n), "pairs": len(d), "surface_ppb": d.no2_ppb.mean()}
        sse = {}
        for k in ["general", FORWARD]:
            e = d[k] - d.no2_ppb
            se = e.groupby(d.code, sort=False).sum().to_numpy()
            sse[k] = (e ** 2).groupby(d.code, sort=False).sum().to_numpy()
            lo, hi = np.percentile(wsum(W, se) / N, [2.5, 97.5])
            row.update({f"{k}_bias": e.mean(), f"{k}_bias_lo": lo, f"{k}_bias_hi": hi, f"{k}_rmse": np.sqrt(np.mean(e ** 2))})
        lo, hi = np.percentile(np.sqrt(wsum(W, sse[FORWARD]) / wsum(W, sse["general"])) - 1, [2.5, 97.5])
        row.update({"d_rmse_pct": 100 * (row[f"{FORWARD}_rmse"] / row["general_rmse"] - 1), "d_lo": 100 * lo, "d_hi": 100 * hi})
        rows.append(row)
mt = pd.DataFrame(rows)
mt.to_csv(DATA / "season_model_metrics.csv", index=False)
mi = mt.set_index(["season", "group"])
fb, flo, fhi = f"{FORWARD}_bias", f"{FORWARD}_bias_lo", f"{FORWARD}_bias_hi"

# the full-year win line read season by season, for description only
holds = {}
print("\nbias by season at held-out stations (ppb, predicted minus observed), exploratory")
for s in SEASONS:
    p, i = mi.loc[(s, "port")], mi.loc[(s, "inland")]
    port_ok = p[flo] <= 0 <= p[fhi] or abs(p[fb]) <= WIN_PORT_ABS_BIAS
    holds[s] = port_ok and abs(i[fb]) <= WIN_INLAND_ABS_BIAS
    print(f"  {s:7s} port general {p.general_bias:+.2f} [{p.general_bias_lo:+.2f}, {p.general_bias_hi:+.2f}]  corrected {p[fb]:+.2f} [{p[flo]:+.2f}, {p[fhi]:+.2f}]  inland {i[fb]:+.2f}  port RMSE {p.d_rmse_pct:+.1f}% [{p.d_lo:+.1f}, {p.d_hi:+.1f}]  {'inside' if holds[s] else 'outside'} the full-year win line")

# what changes between seasons, by group, the ratio, the hourly correlation, the boundary layer, and coverage from 07's table
pr = pd.read_parquet(PAIRS, columns=["code", "group", "coord_err_km", "pixel_time_utc", "hour_kst", "no2_ppb", "no2_e15", "regime", "boundary_layer_height"])
pr = pr[pr.coord_err_km <= MAX_COORD_ERR].reset_index(drop=True)
pr["season"] = season_of(pr.pixel_time_utc)
pr["ratio"] = pr.no2_ppb / pr.no2_e15.clip(lower=0.05)
cov = pd.read_parquet(COVERAGE)
cov["season"] = season_of(cov.pixel_time_utc)
rows = []
for s in SEASONS:
    for g in GROUP_ORDER:
        d = pr[(pr.season == s) & (pr.group == g)]
        q, qlo, qhi = boot(d, ["ratio"], median)
        r, rlo, rhi = boot(d, ["no2_e15", "no2_ppb"], rho)
        c = cov[(cov.season == s) & (cov.group == g)]
        u, ulo, uhi = boot_stations(c.groupby("code").usable.mean())
        # does keeping only the usable scans sample cleaner hours, kept against all scans at each station
        kept = (c[c.usable].groupby("code").no2_ppb.mean() / c.groupby("code").no2_ppb.mean() - 1).dropna()
        k, klo, khi = boot_stations(kept)
        rows.append({"season": s, "group": g, "stations": d.code.nunique(), "pairs": len(d), "surface_ppb": d.no2_ppb.mean(), "column_e15": d.no2_e15.mean(), "ratio_median": q, "ratio_lo": qlo, "ratio_hi": qhi, "rho_hourly": r, "rho_lo": rlo, "rho_hi": rhi, "blh_median_m": d.boundary_layer_height.median(), "usable_share": u, "usable_lo": ulo, "usable_hi": uhi, "surface_kept_vs_all": k, "kept_lo": klo, "kept_hi": khi})
    print(f"{s} done", flush=True)
ph = pd.DataFrame(rows)
ph.to_csv(DATA / "season_physics.csv", index=False)
ri = ph.set_index(["season", "group"])
print("\nphysics by season and group")
print(ph.drop(columns=["ratio_lo", "ratio_hi", "rho_lo", "rho_hi", "usable_lo", "usable_hi", "kept_lo", "kept_hi"]).round(3).to_string(index=False))

# which KST hours each season samples, the short winter days lose their first and last scans to the sun angle limit
print("\nKST hours with at least 1% of the pairs")
for s in SEASONS:
    h = pr[pr.season == s].hour_kst.value_counts(normalize=True)
    h = h[h >= 0.01].index
    print(f"  {s:7s} {h.min():02d} to {h.max():02d}")

# the port miss next to how far port surface NO2 sits above inland
print("\nport surface NO2 above inland, and the general model's port miss")
for s in SEASONS:
    ex = ri.surface_ppb[(s, "port")] - ri.surface_ppb[(s, "inland")]
    print(f"  {s:7s} port surface {ex:+.1f} ppb against inland, general model port bias {mi.general_bias[(s, 'port')]:+.2f}")

# the wind regimes at coastal and port stations, and whether the regime mix explains the seasonal port miss
coast = pr[pr.group != "inland"]
reg = pd.crosstab(coast.season, coast.regime, normalize="index").reindex(index=SEASONS, columns=REGIMES).fillna(0)
reg.round(4).to_csv(DATA / "season_regime_share.csv")
print("\nwind regime share at coastal and port stations")
print(reg.round(3).to_string())
mp = m[m.group == "port"].copy()
mp["err"] = mp.general - mp.no2_ppb
cell = mp.groupby(["season", "regime"]).err.agg(["mean", "size"]).reset_index()
cell.columns = ["season", "regime", "general_bias", "pairs"]
cell.round(3).to_csv(DATA / "season_port_regime.csv", index=False)

# give every season the full-year regime mix, if the port miss barely moves then the mix isn't what drives it
tab = mp.pivot_table(index="season", columns="regime", values="err", aggfunc="mean").reindex(index=SEASONS, columns=REGIMES)
mix = mp.regime.value_counts(normalize=True).reindex(REGIMES).fillna(0)
mix = mix / mix.sum()
adj = (tab * mix).sum(axis=1)
print("\nport general bias as it is, and with every season given the full-year regime mix")
for s in SEASONS:
    print(f"  {s:7s} {mi.general_bias[(s, 'port')]:+.2f}  ->  {adj[s]:+.2f}")

# s1, does the correction hold in every season, port bias across the top, coastal and inland bias and the port RMSE change below
x = np.arange(len(SEASONS))
port = mi.xs("port", level="group").reindex(SEASONS)
fig, ax = plt.subplot_mosaic([["a", "a"], ["b", "c"]], figsize=(180 * js.MM, 125 * js.MM))
ax["a"].axhspan(-WIN_PORT_ABS_BIAS, WIN_PORT_ABS_BIAS, color=js.GROUP["port"], alpha=0.10, lw=0, zorder=0)
for i, s in enumerate(SEASONS):
    r = port.loc[s]
    js.dotwhisker(ax["a"], i - 0.12, r.general_bias, r.general_bias_lo, r.general_bias_hi, js.MUTED)
    js.dotwhisker(ax["a"], i + 0.12, r[fb], r[flo], r[fhi], js.GROUP["port"])
    js.label_value(ax["a"], i - 0.12, r.general_bias, f"{r.general_bias:+.1f}", dx=-7, ha="right", size=8.5)
    js.label_value(ax["a"], i + 0.12, r[fb], f"{r[fb]:+.1f}", dx=7, size=8.5)
# empty scatters only there to give the legend its two entries
ax["a"].scatter([], [], s=30, color=js.MUTED, label="general model")
ax["a"].scatter([], [], s=30, color=js.GROUP["port"], label="with the coastal correction")
ax["a"].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, borderaxespad=0.1)
ax["a"].text(-0.5, WIN_PORT_ABS_BIAS, f"win band ±{WIN_PORT_ABS_BIAS:g}", ha="left", va="bottom", fontsize=7.5, color=js.GROUP["port"])
ax["a"].set_ylabel("Bias (ppb)")
ax["a"].set_title("Port bias, predicted minus observed")
js.panel_tag(ax["a"], "a")
ax["b"].axhspan(-WIN_INLAND_ABS_BIAS, WIN_INLAND_ABS_BIAS, color=js.GROUP["inland"], alpha=0.10, lw=0, zorder=0)
for j, g in enumerate(["coastal", "inland"]):
    sub = mi.xs(g, level="group").reindex(SEASONS)
    for i, s in enumerate(SEASONS):
        r = sub.loc[s]
        js.dotwhisker(ax["b"], i + (j - 0.5) * 0.24, r[fb], r[flo], r[fhi], js.GROUP[g], size=40, lw=1.4)
    ax["b"].scatter([], [], s=30, color=js.GROUP[g], label=g)
ax["b"].legend(loc="lower right", ncol=2, handletextpad=0.2, borderaxespad=0.2)
ax["b"].text(-0.5, -WIN_INLAND_ABS_BIAS, f"inland win band ±{WIN_INLAND_ABS_BIAS:g}", ha="left", va="top", fontsize=7.5, color=js.GROUP["inland"])
ax["b"].set_ylim(-1.2, 1.2)
ax["b"].set_ylabel("Bias (ppb)")
ax["b"].set_title("Coastal and inland, after the correction")
js.panel_tag(ax["b"], "b")
for i, s in enumerate(SEASONS):
    r = port.loc[s]
    js.dotwhisker(ax["c"], i, r.d_rmse_pct, r.d_lo, r.d_hi, js.GROUP["port"])
    js.label_value(ax["c"], i, r.d_rmse_pct, f"{r.d_rmse_pct:+.0f}%", dx=7, size=8.5)
ax["c"].set_ylabel("Change vs general (%)")
ax["c"].set_title("Port RMSE, secondary")
js.panel_tag(ax["c"], "c")
for a in ax.values():
    js.zero_line(a)
    a.set_xticks(x)
    a.set_xticklabels(SEASONS)
    a.set_xlim(-0.55, len(SEASONS) - 0.45)
    js.despine(a)
ax["a"].set_xticklabels([f"{s}\n{int(port.pairs[s]):,} pairs, {int(port.stations[s])} stations" for s in SEASONS])
n_held = sum(holds.values())
after = f"port bias {port[fb].min():+.1f} to {port[fb].max():+.1f} ppb after it"
title = f"The correction holds in all four seasons, {after}" if n_held == len(SEASONS) else f"The correction holds in {n_held} of {len(SEASONS)} seasons, {after}"
js.title_block(fig, title, f"General model {port.general_bias.min():+.1f} to {port.general_bias.max():+.1f} ppb. Held-out stations by KST season, 95% station-bootstrap CI, exploratory")
fig.subplots_adjust(top=0.85, bottom=0.07, hspace=0.55, wspace=0.3)
js.save(fig, "s1_bias_by_season", outdir=FIGS)

# s2, what changes between seasons, the three groups side by side in each season
off = {"port": -0.22, "coastal": 0.0, "inland": 0.22}
fig, ax = js.figure(w=180, h=140, nrows=2, ncols=2)
ax = ax.ravel()
for g in GROUP_ORDER:
    sub = ri.xs(g, level="group").reindex(SEASONS)
    for i, s in enumerate(SEASONS):
        r = sub.loc[s]
        js.dotwhisker(ax[0], i + off[g], r.ratio_median, r.ratio_lo, r.ratio_hi, js.GROUP[g], size=40, lw=1.4)
        js.dotwhisker(ax[1], i + off[g], r.rho_hourly, r.rho_lo, r.rho_hi, js.GROUP[g], size=40, lw=1.4)
        js.dotwhisker(ax[3], i + off[g], 100 * r.usable_share, 100 * r.usable_lo, 100 * r.usable_hi, js.GROUP[g], size=40, lw=1.4)
    ax[0].scatter([], [], s=30, color=js.GROUP[g], label=g)
ax[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
ax[0].set_ylim(bottom=0)
ax[0].set_ylabel("Surface ppb per 10$^{15}$ molec cm$^{-2}$")
ax[0].set_title("Surface to column ratio, median")
js.panel_tag(ax[0], "a")
ax[1].set_ylabel("Spearman, column vs surface")
ax[1].set_title("Hour to hour agreement")
js.panel_tag(ax[1], "b")
ax[3].set_ylim(bottom=0)
ax[3].set_ylabel("Scans with a usable retrieval (%)")
ax[3].set_title("Usable retrievals")
js.panel_tag(ax[3], "d")

# the regime shares as stacked bars, each regime named at the right of the last bar
bottom = np.zeros(len(SEASONS))
for r in REGIMES:
    v = reg[r].to_numpy()
    ax[2].bar(x, 100 * v, bottom=100 * bottom, width=0.62, color=js.REGIME[r.replace("_", " ")], edgecolor="white", linewidth=1.2)
    for i in range(len(SEASONS)):
        if v[i] >= 0.08:
            ax[2].text(i, 100 * (bottom[i] + v[i] / 2), f"{100 * v[i]:.0f}", ha="center", va="center", fontsize=7.5, color="white", fontweight="semibold")
    ax[2].text(len(SEASONS) - 0.62, 100 * (bottom[-1] + v[-1] / 2), REG_LABEL[r], ha="left", va="center", fontsize=7.5, color=js.REGIME[r.replace("_", " ")], linespacing=1.0)
    bottom += v
# a little headroom so the panel letter clears the 100 tick
ax[2].set_ylim(0, 106)
ax[2].set_yticks([0, 20, 40, 60, 80, 100])
ax[2].set_xlim(-0.55, len(SEASONS) + 0.45)
ax[2].set_ylabel("Share of coastal and port pairs (%)")
ax[2].set_title("Wind regime at the coast")
js.panel_tag(ax[2], "c")
for k, a in enumerate(ax):
    a.set_xticks(x)
    a.set_xticklabels(SEASONS)
    if k != 2:
        a.set_xlim(-0.55, len(SEASONS) - 0.45)
    js.despine(a)
inl = ri.xs("inland", level="group").ratio_median.reindex(SEASONS)
port_top = all(ri.ratio_median[(s, "port")] > max(ri.ratio_median[(s, "coastal")], ri.ratio_median[(s, "inland")]) for s in SEASONS)
swing = f"The surface to column ratio swings {inl.max() / inl.min():.1f}x between seasons"
title = f"{swing}, and ports read highest in all four" if port_top else f"{swing}, and ports don't read highest in every season"
js.title_block(fig, title, "Full-year pairs by KST season, December sits with January and February, 95% station-bootstrap CI")
fig.subplots_adjust(top=0.87, hspace=0.42, wspace=0.28)
js.save(fig, "s2_what_changes_by_season", outdir=FIGS)

print("\ndone, the season figures are in", FIGS)
