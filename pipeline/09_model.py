# step 09, the second half of the modelling, gradient boosting tied for the top of 08's ladder, so it's the model type for everything here
# first reproduce the port failure, then see whether coastal physics fixes it
# every number here comes from stations the model never saw, 5-fold CV grouped by station
# models
#   general           GEMS column + weather + time with gradient boosting, the Park et al style baseline
#   coastal_full      the same model with the coastal features added
#   residual          the general prediction + a correction learned only from coastal state, the plan's main idea and the one model carried forward
#                     the correction only trains and applies at coastal and port stations, inland keeps the general answer
#   residual_ctrl     the same stacking but the correction gets no coastal info, so any gain here is just from stacking
#   residual_noport   the coastal correction without any port feature, to split coastal physics from port emissions
#   residual_oldport  the coastal correction with only the old distance to the nearest port monitor, to show what 04b's port features add
# the primary metric is the mean bias at held-out port stations, since the goal is an unbiased surface estimate where people live and work
# RMSE is still reported but it's secondary, and what's left of it at ports is the floor the column can't get under
# if residual beats residual_ctrl at ports, the improvement really comes from the coastal features and not from stacking
# extra checks, only in the table
#   spatial_ctrl   general + lat and lon, if coastal_full doesn't beat this, the coastal features are just acting as a location
#   static_only    general + coastline geometry and pixel features
#   dynamic_only   general + onshore wind, land minus sea temperature and the regime, the sea breeze physics

import numpy as np
import pandas as pd
import matplotlib.ticker as mticker
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.inspection import permutation_importance
from common import MODEL_PRED, DATA, FIGS, GROUP_ORDER, N_BOOT, BASE, COAST_STATIC, COAST_DYNAMIC, model_pairs, FORWARD, WIN_PORT_ABS_BIAS, WIN_INLAND_ABS_BIAS
import journal_style as js

js.apply()

# the win line (WIN_PORT_ABS_BIAS, WIN_INLAND_ABS_BIAS) and the forward model live in common.py, since 10 draws them too
# the correction wins if the port bias CI contains zero or the port bias is 1 ppb or less either way, as long as the inland bias stays within 0.5 ppb
# FORWARD is the one model carried forward, the other variants are checks that explain it, not candidates

# one random generator for every bootstrap, seeded so the CIs come out the same on every run
rng = np.random.default_rng(0)

pr, PORT_NEW = model_pairs()
y = pr.no2_ppb.values
print(f"{len(pr):,} pairs from {pr.code.nunique()} stations |", pr.groupby("group").code.nunique().to_dict())

# the feature sets, BASE and the coastal lists come from common so 08 and 09 always agree
# dist_port_km (the distance to the nearest port monitor, 0 at every port) stays next to 04b's port features for comparison
STATIC = COAST_STATIC + PORT_NEW
DYNAMIC = COAST_DYNAMIC
COAST = STATIC + DYNAMIC

# what the correction can lean on besides the coastal features
CONTEXT = ["no2_e15", "boundary_layer_height", "hour_kst"]
EXTRA = {"spatial_ctrl": BASE + ["lat", "lon"], "static_only": BASE + STATIC, "dynamic_only": BASE + DYNAMIC}
NOPORT = [f for f in COAST if f not in ["dist_port_km"] + PORT_NEW]
OLDPORT = [f for f in COAST if f not in PORT_NEW]
MODELS = ["general", "coastal_full", "residual", "residual_ctrl", "residual_noport", "residual_oldport"] + list(EXTRA)


def hgb(small=False):
    """Gradient boosting, the full model or, with small=True, a much smaller and heavily regularised one for the correction, since residuals are mostly noise."""
    return HistGradientBoostingRegressor(max_iter=120 if small else 400, learning_rate=0.03 if small else 0.05, max_leaf_nodes=8 if small else 31, min_samples_leaf=150 if small else 40, l2_regularization=5.0 if small else 1.0, random_state=0)


# five folds that hold out whole stations, balanced across the three groups
pred = {m: np.full(len(pr), np.nan) for m in MODELS}
fold = np.full(len(pr), -1)
imps = []
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
for k, (tr, te) in enumerate(outer.split(pr, pr.group, pr.code)):
    a, b = pr.iloc[tr], pr.iloc[te]
    fold[te] = k
    A = hgb().fit(a[BASE], y[tr])
    pred["general"][te] = A.predict(b[BASE])
    B = hgb().fit(a[BASE + COAST], y[tr])
    pred["coastal_full"][te] = B.predict(b[BASE + COAST])
    for m, feats in EXTRA.items():
        pred[m][te] = hgb().fit(a[feats], y[tr]).predict(b[feats])

    # the correction has to learn from honest errors, so it gets the general model's out-of-fold errors on the training stations
    oof = np.zeros(len(a))
    for itr, ite in GroupKFold(n_splits=5).split(a, groups=a.code):
        oof[ite] = hgb().fit(a.iloc[itr][BASE], y[tr][itr]).predict(a.iloc[ite][BASE])
    res = y[tr] - oof

    # the corrections only train and apply at coastal and port stations
    ca, cb = (a.group != "inland").values, (b.group != "inland").values
    R = hgb(small=True).fit(a[COAST + CONTEXT][ca], res[ca])
    Rc = hgb(small=True).fit(a[CONTEXT][ca], res[ca])
    Rn = hgb(small=True).fit(a[NOPORT + CONTEXT][ca], res[ca])
    Ro = hgb(small=True).fit(a[OLDPORT + CONTEXT][ca], res[ca])
    pred["residual"][te] = pred["general"][te] + np.where(cb, R.predict(b[COAST + CONTEXT]), 0)
    pred["residual_ctrl"][te] = pred["general"][te] + np.where(cb, Rc.predict(b[CONTEXT]), 0)
    pred["residual_noport"][te] = pred["general"][te] + np.where(cb, Rn.predict(b[NOPORT + CONTEXT]), 0)
    pred["residual_oldport"][te] = pred["general"][te] + np.where(cb, Ro.predict(b[OLDPORT + CONTEXT]), 0)

    # which features the coastal model leans on at held-out coastal and port stations, from how much worse it gets when each one is shuffled
    bc = b[b.group != "inland"]
    if len(bc) > 50:
        pi = permutation_importance(B, bc[BASE + COAST], bc.no2_ppb, n_repeats=5, random_state=0, scoring="neg_root_mean_squared_error", n_jobs=-1)
        imps.append(pd.Series(pi.importances_mean, index=BASE + COAST))
    print(f"fold {k}  test stations {b.code.nunique()}  general bias {np.mean(pred['general'][te] - y[te]):+.2f}  residual bias {np.mean(pred['residual'][te] - y[te]):+.2f}", flush=True)

# every held-out prediction, saved for 10's season split
out = pr[["code", "name", "group", "regime", "lat", "lon", "pixel_time_utc", "no2_ppb", "no2_e15"]].copy()
for m in MODELS:
    out[m] = pred[m]
out["fold"] = fold
out.to_parquet(MODEL_PRED, index=False)


def metrics(d, m):
    """RMSE, bias, RMSE over the mean observed value, and the correlation, for one model on one set of rows."""
    e = d[m].values - d.no2_ppb.values
    return {"rmse": np.sqrt(np.mean(e ** 2)), "bias": e.mean(), "nrmse": np.sqrt(np.mean(e ** 2)) / d.no2_ppb.mean(), "r": np.corrcoef(d[m], d.no2_ppb)[0, 1]}


def boot(d, fn):
    """The 95% CI of a statistic from resampling whole stations, the slow general version, used for m5."""
    codes = d.code.unique()
    idx = {c: np.where(d.code.values == c)[0] for c in codes}
    vals = [fn(d.iloc[np.concatenate([idx[c] for c in rng.choice(codes, len(codes))])]) for _ in range(N_BOOT)]
    return np.nanpercentile(vals, [2.5, 97.5])


def station_sums(d):
    """Per station, the number of rows and each model's summed error and squared error, so a resample is just a reweighting of stations."""
    gs = d.groupby("code", sort=False)
    sums = {"n": gs.size().values.astype(float)}
    for m in MODELS:
        e = d[m] - d.no2_ppb
        sums[m + "_sse"] = (e ** 2).groupby(d.code, sort=False).sum().values
        sums[m + "_se"] = e.groupby(d.code, sort=False).sum().values
    return sums


# the metrics with a fast station bootstrap, plus each model's change against the general model
# W counts how often each station got drawn in each resample, so a matrix product gives every resample at once
rows = []
for g in GROUP_ORDER + ["all"]:
    d = out if g == "all" else out[out.group == g]
    ns = d.code.nunique()
    if ns < 3:
        continue
    sm = station_sums(d)
    W = np.stack([np.bincount(rng.integers(0, ns, ns), minlength=ns) for _ in range(N_BOOT)]).astype(float)
    N = W @ sm["n"]
    rmse_b = {m: np.sqrt(W @ sm[m + "_sse"] / N) for m in MODELS}
    for m in MODELS:
        mt = metrics(d, m)
        lo, hi = np.percentile(rmse_b[m], [2.5, 97.5])
        blo, bhi = np.percentile(W @ sm[m + "_se"] / N, [2.5, 97.5])
        dl, dh = np.percentile(rmse_b[m] / rmse_b["general"] - 1, [2.5, 97.5])
        rows.append({"group": g, "model": m, "stations": ns, "pairs": len(d), **mt, "rmse_lo": lo, "rmse_hi": hi, "bias_lo": blo, "bias_hi": bhi, "d_rmse_pct": 100 * (mt["rmse"] / metrics(d, "general")["rmse"] - 1), "d_lo": 100 * dl, "d_hi": 100 * dh})

# bias comes first since it's the primary metric, RMSE and the rest follow as secondary
res = pd.DataFrame(rows)[["group", "model", "stations", "pairs", "bias", "bias_lo", "bias_hi", "rmse", "rmse_lo", "rmse_hi", "nrmse", "r", "d_rmse_pct", "d_lo", "d_hi"]]
res.to_csv(DATA / "model_metrics_by_group.csv", index=False)
print("\n", res.round(3).to_string())

# the primary metric, the mean bias at held-out port stations with its station-bootstrap CI
gp = res.set_index(["group", "model"])
print("\nprimary metric, mean bias at held-out port stations (ppb, predicted minus observed)")
for m in ["general", FORWARD, "residual_oldport", "coastal_full", "residual_noport", "residual_ctrl"]:
    s = gp.loc[("port", m)]
    print(f"  {m:17s} {s.bias:+.2f} [{s.bias_lo:+.2f}, {s.bias_hi:+.2f}]")

# the verdict on the one model carried forward, against the win line from common.py
gen, f, fi = gp.loc[("port", "general")], gp.loc[("port", FORWARD)], gp.loc[("inland", FORWARD)]
covers_zero = f.bias_lo <= 0 <= f.bias_hi
small = abs(f.bias) <= WIN_PORT_ABS_BIAS
inland_ok = abs(fi.bias) <= WIN_INLAND_ABS_BIAS
win = (covers_zero or small) and inland_ok
why = " and ".join(t for t, ok in [("the port bias CI contains zero", covers_zero), (f"|port bias| <= {WIN_PORT_ABS_BIAS:g} ppb", small)] if ok)
print(f"\nverdict  {FORWARD}  port bias {f.bias:+.2f} [{f.bias_lo:+.2f}, {f.bias_hi:+.2f}], inland bias {fi.bias:+.2f} (limit +-{WIN_INLAND_ABS_BIAS:g})  ->  {'WIN, ' + why if win else 'not a win'}")
print(f"secondary  {FORWARD}  port RMSE {f.d_rmse_pct:+.1f}% [{f.d_lo:+.1f}, {f.d_hi:+.1f}] vs the general model, inland {fi.d_rmse_pct:+.1f}%")
for m in ["residual_oldport", "coastal_full", "residual_noport"]:
    s, si = gp.loc[("port", m)], gp.loc[("inland", m)]
    print(f"check  {m}  port bias {s.bias:+.2f} [{s.bias_lo:+.2f}, {s.bias_hi:+.2f}], inland bias {si.bias:+.2f}, port RMSE {s.d_rmse_pct:+.1f}%")
print(f"coastal info vs plain stacking at ports  {gp.loc[('port', 'residual_ctrl'), 'd_rmse_pct'] - gp.loc[('port', FORWARD), 'd_rmse_pct']:+.1f} RMSE pts in favour of the coastal correction")

# the floor, the port error that's left once the bias is handled, and the reason it's there (07's hourly correlation)
cmp_file = DATA / "compare_stats_by_group.csv"
rho = pd.read_csv(cmp_file).set_index("group") if cmp_file.exists() else None
print(f"\nestimated floor at ports  RMSE {f.rmse:.2f} ppb [{f.rmse_lo:.2f}, {f.rmse_hi:.2f}], {100 * f.nrmse:.0f}% of the mean, after the bias correction")
if rho is not None:
    print(f"the reason  hour to hour the GEMS column tracks port surface NO2 with Spearman {rho.rho_hourly['port']:.2f} [{rho.rho_lo['port']:.2f}, {rho.rho_hi['port']:.2f}] against {rho.rho_hourly['inland']:.2f} inland, so the geostationary column alone can't resolve port surface NO2 hour to hour")

# the headline numbers in one small table, for the README and the preregistration
head = []
head.append({"metric": "port_bias_general_ppb", "value": gen.bias, "lo": gen.bias_lo, "hi": gen.bias_hi})
head.append({"metric": f"port_bias_{FORWARD}_ppb", "value": f.bias, "lo": f.bias_lo, "hi": f.bias_hi})
head.append({"metric": f"inland_bias_{FORWARD}_ppb", "value": fi.bias, "lo": fi.bias_lo, "hi": fi.bias_hi})
head.append({"metric": "win", "value": float(win), "lo": np.nan, "hi": np.nan})
head.append({"metric": f"port_rmse_change_{FORWARD}_pct", "value": f.d_rmse_pct, "lo": f.d_lo, "hi": f.d_hi})
head.append({"metric": "port_rmse_floor_ppb", "value": f.rmse, "lo": f.rmse_lo, "hi": f.rmse_hi})
head.append({"metric": "port_nrmse_floor", "value": f.nrmse, "lo": np.nan, "hi": np.nan})
if rho is not None:
    head.append({"metric": "port_rho_hourly", "value": rho.rho_hourly["port"], "lo": rho.rho_lo["port"], "hi": rho.rho_hi["port"]})
    head.append({"metric": "inland_rho_hourly", "value": rho.rho_hourly["inland"], "lo": rho.rho_lo["inland"], "hi": rho.rho_hi["inland"]})
pd.DataFrame(head).to_csv(DATA / "headline_metrics.csv", index=False)

# the error at each station, for mapping where the model does well and badly
ps = out.groupby(["code", "name", "group", "lat", "lon"]).apply(lambda d: pd.Series({"n": len(d), "obs": d.no2_ppb.mean(), "bias_general": (d.general - d.no2_ppb).mean(), "rmse_general": np.sqrt(((d.general - d.no2_ppb) ** 2).mean()), "rmse_residual": np.sqrt(((d.residual - d.no2_ppb) ** 2).mean())}), include_groups=False).reset_index()
ps["d_rmse_pct"] = 100 * (ps.rmse_residual / ps.rmse_general - 1)
ps.to_csv(DATA / "model_metrics_by_station.csv", index=False)

# m2, the failure, the general model's relative error and bias in each group
g0 = res[(res.model == "general") & res.group.isin(GROUP_ORDER)].reset_index(drop=True)
fig, ax = js.figure(w=180, h=80, ncols=2)
for i, s in g0.iterrows():
    # the RMSE CI scaled by the same factor, so it sits on the relative error axis
    sc = s.nrmse / s.rmse
    js.dotwhisker(ax[0], i, s.nrmse, s.rmse_lo * sc, s.rmse_hi * sc, js.GROUP[s.group])
    js.label_value(ax[0], i, s.nrmse, f"{100 * s.nrmse:.0f}%", dx=7)
    js.dotwhisker(ax[1], i, s.bias, s.bias_lo, s.bias_hi, js.GROUP[s.group])
    js.label_value(ax[1], i, s.bias, f"{s.bias:+.1f}", dx=7, dy=8 if abs(s.bias) < 0.4 else 0)
for a in ax:
    a.set_xticks(range(len(g0)))
    a.set_xticklabels([f"{g}\n{n} stations" for g, n in zip(g0.group, g0.stations)])
    a.set_xlim(-0.5, len(g0) - 0.5)
    js.despine(a)
ax[0].set_ylim(bottom=0)
ax[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax[0].set_ylabel("RMSE / mean observed NO$_2$")
ax[0].set_title("Relative error")
js.panel_tag(ax[0], "a")
js.zero_line(ax[1])
ax[1].set_ylabel("Bias, predicted minus observed (ppb)")
ax[1].set_title("Bias")
js.panel_tag(ax[1], "b")
# ports count as the only failure when they're the only group more than 1 ppb off and their CI misses zero
gb = g0.set_index("group")
port_off = abs(gb.bias["port"]) >= 1 and (gb.bias_hi["port"] < 0 or gb.bias_lo["port"] > 0)
only_port = port_off and (gb.bias.drop("port").abs() < 1).all()
way = "underpredicted" if gb.bias["port"] < 0 else "overpredicted"
title = f"Ports are the only group the general model fails, {way} by {abs(gb.bias['port']):.1f} ppb" if only_port else f"The general model leaves ports {way} by {abs(gb.bias['port']):.1f} ppb"
js.title_block(fig, title, "General model (GEMS + weather + time) at held-out stations, 5-fold CV grouped by station, 95% station-bootstrap CI")
fig.subplots_adjust(top=0.72, bottom=0.18, wspace=0.32)
js.save(fig, "m2_general_model_failure", outdir=FIGS)

# m3, the result, bias (primary) and RMSE change (secondary) for each variant, one block of rows per station group
VARIANTS = ["general", "coastal_full", FORWARD, "residual_oldport", "residual_noport", "residual_ctrl"]
VLABEL = {"general": "General model", "coastal_full": "Coastal-aware model", "residual": "General + coastal correction", "residual_oldport": "Correction, old port distance only", "residual_noport": "Correction without port features", "residual_ctrl": "Correction without coastal info (control)"}
BAND = {"port": WIN_PORT_ABS_BIAS, "inland": WIN_INLAND_ABS_BIAS}
fr = res[res.model.isin(VARIANTS) & res.group.isin(GROUP_ORDER)].set_index(["group", "model"])
fig, ax = js.figure(w=180, h=150, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
ticks, labels, tick_group = [], [], []
yrow = 0.0
for g in GROUP_ORDER:
    if g not in fr.index.get_level_values(0):
        continue
    # a header row per group, coloured like the group, then one row per variant
    ticks.append(yrow)
    labels.append(f"{g}, {int(fr.loc[g].stations.iloc[0])} stations")
    tick_group.append(g)
    top = yrow - 0.5
    yrow -= 1
    for m in VARIANTS:
        s = fr.loc[(g, m)]
        js.dotwhisker(ax[0], s.bias, yrow, s.bias_lo, s.bias_hi, js.GROUP[g], horizontal=True, size=40, lw=1.4)
        js.label_value(ax[0], s.bias_hi, yrow, f"{s.bias:+.1f}", dx=5, size=8)
        if m != "general":
            js.dotwhisker(ax[1], s.d_rmse_pct, yrow, s.d_lo, s.d_hi, js.GROUP[g], horizontal=True, size=40, lw=1.4)
            js.label_value(ax[1], s.d_hi, yrow, f"{s.d_rmse_pct:+.0f}%", dx=5, size=8)
        ticks.append(yrow)
        labels.append(VLABEL[m])
        tick_group.append(None)
        yrow -= 1
    # the win band, port bias within 1 ppb, inland within 0.5 ppb
    if g in BAND:
        ax[0].fill_betweenx([top, yrow + 0.5], -BAND[g], BAND[g], color=js.GROUP[g], alpha=0.10, lw=0, zorder=0)
        ax[0].text(0, top, f"win band ±{BAND[g]:g}", ha="center", va="bottom", fontsize=7.5, color=js.GROUP[g])
    yrow -= 0.4
for a in ax:
    js.zero_line(a, 0, horizontal=False)
    js.despine(a, left=False, grid="x")
    a.tick_params(axis="y", length=0)
ax[0].set_yticks(ticks)
ax[0].set_yticklabels(labels)
for t, g in zip(ax[0].get_yticklabels(), tick_group):
    if g:
        t.set_color(js.GROUP[g])
        t.set_fontweight("semibold")
ax[0].set_ylim(yrow + 0.4, 0.6)
ax[0].set_xlabel("Bias, predicted minus observed (ppb)")
ax[0].set_title("Bias, the primary metric")
js.panel_tag(ax[0], "a")
ax[1].set_xlabel("RMSE change vs general (%)")
ax[1].set_title("RMSE, secondary")
js.panel_tag(ax[1], "b")
js.title_block(fig, f"The coastal correction takes the port bias from {gen.bias:+.1f} to {f.bias:+.1f} ppb, {'meeting' if win else 'missing'} the win line", f"Held-out stations, 95% station-bootstrap CI. Win: port bias CI holds zero or |bias| <= {WIN_PORT_ABS_BIAS:g} ppb, |inland bias| <= {WIN_INLAND_ABS_BIAS:g} ppb")
fig.subplots_adjust(top=0.86, left=0.34, right=0.97, wspace=0.14)
js.save(fig, "m3_coastal_correction", outdir=FIGS)

# m4, what the coastal model leans on at coastal and port stations, the top 18 features
if imps:
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).head(18)[::-1]
    fig, ax = js.figure(w=180, h=110)
    ax.barh(range(len(imp)), imp.values, color=[js.ACCENT if f in COAST else js.HAIRLINE for f in imp.index], height=0.7)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(imp.index)
    ax.set_xlabel("RMSE increase when the feature is shuffled (ppb)")
    js.despine(ax, grid="x")
    top_coast = next((f for f in imp.index[::-1] if f in COAST), None)
    title = f"{top_coast} is the coastal feature the model leans on most" if top_coast else "No coastal feature makes the top 18"
    js.title_block(fig, title, "Permutation importance at held-out coastal and port stations, coloured = coastal feature, grey = general feature")
    fig.subplots_adjust(top=0.87)
    js.save(fig, "m4_feature_importance", outdir=FIGS)
    imp[::-1].to_csv(DATA / "feature_importance_coastal.csv")

# m5, the general model's bias by wind regime, at port and coastal stations only
REG_TICK = {"sea_breeze": "sea breeze", "synoptic_onshore": "synoptic onshore", "calm_or_alongshore": "calm or alongshore", "offshore": "offshore"}
c = out[out.group != "inland"].copy()
c["err"] = c.general - c.no2_ppb
regs = [r for r in ["sea_breeze", "synoptic_onshore", "calm_or_alongshore", "offshore"] if (c.regime == r).sum() > 50]
n_of = c.groupby(["regime", "group"]).size()
fig, ax = js.figure(w=180, h=92)
port_bias = {}
for i, r in enumerate(regs):
    for j, g in enumerate(["port", "coastal"]):
        d = c[(c.regime == r) & (c.group == g)]
        if d.code.nunique() < 3:
            continue
        m = d.err.mean()
        lo, hi = boot(d, lambda x: x.err.mean())
        x = i + (j - 0.5) * 0.3
        js.dotwhisker(ax, x, m, lo, hi, js.GROUP[g])
        # the first regime names the group on its label, so no legend is needed
        name = f"{g} " if i == 0 else ""
        js.label_value(ax, x, m, f"{name}{m:+.1f}", dx=-7 if g == "port" else 7, dy=8 if abs(m) < 0.4 else 0, ha="right" if g == "port" else "left", size=8.5, color=js.GROUP[g] if i == 0 else js.INK)
        if g == "port":
            port_bias[r] = m
ax.set_xticks(range(len(regs)))
ax.set_xticklabels([f"{REG_TICK[r]}\nport n={n_of.get((r, 'port'), 0):,}\ncoastal n={n_of.get((r, 'coastal'), 0):,}" for r in regs])
ax.set_xlim(-0.6, len(regs) - 0.4)
ax.set_ylabel("General model bias (ppb)")
js.zero_line(ax)
js.despine(ax)
worst = min(port_bias, key=port_bias.get)
best = max(port_bias, key=port_bias.get)
js.title_block(fig, f"The port miss is largest under {REG_TICK[worst]} ({port_bias[worst]:+.1f} ppb) and smallest under {REG_TICK[best]} ({port_bias[best]:+.1f} ppb)", "General model bias at held-out stations, predicted minus observed, 95% station-bootstrap CI, n = station-scan pairs")
fig.subplots_adjust(top=0.82, bottom=0.22)
js.save(fig, "m5_bias_by_regime", outdir=FIGS)
