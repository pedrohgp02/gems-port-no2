# step 08, the first half of the modelling, which way of turning a GEMS column into a surface NO2 estimate works best, from dead simple to the full thing
# the tree models are the big jump, and boosting and random forest come out about even, so boosting (the Park et al style choice) is the general model in 09
# only the methods with coastal features help at ports, which is what 09's coastal correction builds on
# every method gets the same test as 09, stations it never saw, 5 folds grouped by station, station bootstrap CIs
# the ladder
#   line            surface = a x column, how good raw GEMS is on its own
#   physics         spread the column evenly through the boundary layer, then a straight line on that
#   linear          linear regression on GEMS + weather + time
#   forest          random forest on GEMS + weather + time, a different kind of model
#   boost           gradient boosting on GEMS + weather + time, the one 09 carries forward as the general model
#   boost_physics   boost + the physics number as an extra feature
#   boost_time      boost + same-day GEMS from the scans before and after, since GEMS scans every hour
#   boost_log       boost_time but predicting log NO2, since NO2 is skewed
#   boost_all       boost with the physics, time and coastal features together
#   forest_all      random forest with everything
#   blend           the average of boost_all and forest_all

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from common import DATA, FIGS, GROUP_ORDER, N_BOOT, BASE, COAST_STATIC, COAST_DYNAMIC, model_pairs
import journal_style as js

js.apply()

# numpy on Apple's maths library throws bogus overflow warnings in matrix products, the numbers come out fine
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

# every method gets compared against plain boosting, the general model
REFERENCE = "boost"

# one random generator for the bootstrap, seeded so the CIs come out the same on every run
rng = np.random.default_rng(0)

pr, PORT_NEW = model_pairs()

# the physics estimate, what the surface would read in ppb if all the tropospheric NO2 sat evenly inside the boundary layer
# the column in molecules per cm2, over the layer depth in cm, over the air density from surface pressure and temperature
blh_cm = pr.boundary_layer_height.clip(lower=100) * 100
air = pr.surface_pressure * 100 / (1.380649e-23 * (pr.temperature_2m + 273.15)) / 1e6
pr["no2_mixed_ppb"] = pr.no2_trop / blh_cm / air * 1e9

# same-day GEMS at the same station, the scan before, the scan after and the day's mean (GEMS only, so no peeking at AirKorea)
pr["day"] = pd.to_datetime(pr.pixel_time_utc).dt.tz_convert("Asia/Seoul").dt.date
pr = pr.sort_values(["code", "pixel_time_utc"]).reset_index(drop=True)
g = pr.groupby(["code", "day"]).no2_e15
pr["no2_prev"], pr["no2_next"] = g.shift(1), g.shift(-1)
pr["no2_daymean"], pr["n_scans_day"] = g.transform("mean"), g.transform("size")
y = pr.no2_ppb.values
print(f"{len(pr):,} pairs from {pr.code.nunique()} stations |", pr.groupby("group").code.nunique().to_dict())

# the feature sets, BASE and the coastal lists come from common so 08 and 09 always agree
COAST = COAST_STATIC + PORT_NEW + COAST_DYNAMIC
PHYS = ["no2_mixed_ppb"]
TIME = ["no2_prev", "no2_next", "no2_daymean", "n_scans_day"]
ALL = BASE + PHYS + TIME + COAST


def boost():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def forest():
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.5, max_samples=0.5, n_jobs=-1, random_state=0)


def linear():
    # the linear models can't handle missing values, so those get the column median, and the features get scaled first
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def line():
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())


# each method as (name, label for the figure, model, features, whether the target is logged)
METHODS = []
METHODS.append(("line", "Straight line on the GEMS column", line, ["no2_e15"], False))
METHODS.append(("physics", "Column spread over the boundary layer", line, PHYS, False))
METHODS.append(("linear", "Linear regression, GEMS + weather", linear, BASE, False))
METHODS.append(("forest", "Random forest, GEMS + weather", forest, BASE, False))
METHODS.append(("boost", "Gradient boosting, GEMS + weather (general model)", boost, BASE, False))
METHODS.append(("boost_physics", "  + physics feature", boost, BASE + PHYS, False))
METHODS.append(("boost_time", "  + same-day scans before and after", boost, BASE + PHYS + TIME, False))
METHODS.append(("boost_log", "  + log target", boost, BASE + PHYS + TIME, True))
METHODS.append(("boost_all", "  + coastal features (everything)", boost, ALL, False))
METHODS.append(("forest_all", "Random forest, everything", forest, ALL, False))
NAMES = [m[0] for m in METHODS] + ["blend"]
LABELS = {m[0]: m[1] for m in METHODS} | {"blend": "Blend of boosting and forest, everything"}

# five folds that hold out whole stations, balanced across the three groups, so every prediction is for a station the model never saw
pred = {n: np.full(len(pr), np.nan) for n in NAMES}
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
for k, (tr, te) in enumerate(outer.split(pr, pr.group, pr.code)):
    a, b = pr.iloc[tr], pr.iloc[te]
    for name, _, make, feats, logged in METHODS:
        m = make().fit(a[feats], np.log1p(y[tr]) if logged else y[tr])
        p = m.predict(b[feats])
        # going back from log space underestimates the mean, and the smearing factor from the training fit fixes that
        if logged:
            p = np.expm1(p) * np.mean(np.exp(np.log1p(y[tr]) - m.predict(a[feats])))
        pred[name][te] = p
    pred["blend"][te] = (pred["boost_all"][te] + pred["forest_all"][te]) / 2
    print(f"fold {k}  " + "  ".join(f"{n} {np.sqrt(np.mean((pred[n][te] - y[te]) ** 2)):.2f}" for n in ["line", "physics", "linear", "boost", "boost_all", "blend"]), flush=True)

out = pr[["code", "group", "no2_ppb"]].copy()
for n in NAMES:
    out[n] = pred[n]

# a fast station bootstrap, the same one 09 uses
# the squared errors get summed per station once, then each resample is just a reweighting of the stations (W counts how often each one got drawn)
rows = []
for gname in GROUP_ORDER + ["all"]:
    d = out if gname == "all" else out[out.group == gname]
    ns = d.code.nunique()
    if ns < 3:
        continue
    gs = d.groupby("code", sort=False)
    n_s = gs.size().values.astype(float)
    W = np.stack([np.bincount(rng.integers(0, ns, ns), minlength=ns) for _ in range(N_BOOT)]).astype(float)
    N = W @ n_s
    sse = {n: ((d[n] - d.no2_ppb) ** 2).groupby(d.code, sort=False).sum().values for n in NAMES}
    rb = {n: np.sqrt(W @ sse[n] / N) for n in NAMES}
    var = ((d.no2_ppb - d.no2_ppb.mean()) ** 2).mean()
    for n in NAMES:
        e = d[n] - d.no2_ppb
        rmse = np.sqrt((e ** 2).mean())
        lo, hi = np.percentile(rb[n], [2.5, 97.5])
        dlo, dhi = np.percentile(rb[n] / rb[REFERENCE] - 1, [2.5, 97.5])
        rows.append({"group": gname, "method": n, "label": LABELS[n], "stations": ns, "pairs": len(d), "rmse": rmse, "rmse_lo": lo, "rmse_hi": hi, "r2": 1 - (e ** 2).mean() / var, "bias": e.mean(), "d_vs_boost_pct": 100 * (rmse / np.sqrt(((d[REFERENCE] - d.no2_ppb) ** 2).mean()) - 1), "d_lo": 100 * dlo, "d_hi": 100 * dhi})
res = pd.DataFrame(rows)
res.to_csv(DATA / "method_comparison.csv", index=False)
print("\n", res.pivot(index="method", columns="group", values="rmse").reindex(NAMES).round(2).to_string())
print("\nR2\n", res.pivot(index="method", columns="group", values="r2").reindex(NAMES).round(3).to_string())
print("\nchange vs boost (%)\n", res.pivot(index="method", columns="group", values="d_vs_boost_pct").reindex(NAMES).round(1).to_string())

# the variants that add physics, neighbouring scans or a log target stay in the figure, since changing nothing is a result too
# none of them is a candidate, the one model carried forward is 09's general model + coastal correction
SAME = ["boost_physics", "boost_time", "boost_log"]
print("\nvariants that change nothing, change vs boost (%)\n", res[res.method.isin(SAME)].pivot(index="method", columns="group", values="d_vs_boost_pct").reindex(SAME).round(1).to_string())

# m1, the ladder, one panel per group, a dot per method, plain boosting (the general model) as the dashed reference
# a method counts as a winner when the whole CI of its change against the general model sits below zero
COASTAL_METHODS = {"boost_all", "forest_all", "blend"}
fig, ax = js.figure(w=180, h=112, ncols=3, sharey=True)
yy = np.arange(len(NAMES))[::-1]
winners = {}
for a, gname in zip(ax, GROUP_ORDER):
    d = res[res.group == gname].set_index("method").reindex(NAMES)
    if d.rmse.isna().all():
        continue
    wins = d.d_hi < 0
    winners[gname] = list(d.index[wins])
    a.axvline(d.loc[REFERENCE, "rmse"], color=js.MUTED, lw=1, ls="--", zorder=1)
    for yi, n in zip(yy, NAMES):
        s = d.loc[n]
        col = js.GROUP[gname] if wins[n] else js.MUTED
        js.dotwhisker(a, s.rmse, yi, s.rmse_lo, s.rmse_hi, col, horizontal=True, size=34, lw=1.3)
        if n != REFERENCE:
            js.label_value(a, s.rmse_hi, yi, f"{s.d_vs_boost_pct:+.0f}%", dx=4, size=7.5, weight="semibold" if wins[n] else "normal", color=col)
    a.set_xlim(min(d.rmse_lo.min() * 0.95, d.rmse.min() * 0.9), d.rmse_hi.max() * 1.16)
    a.set_title(f"{gname}, {int(d.stations.iloc[0])} stations", color=js.GROUP[gname])
    a.set_xlabel("RMSE vs AirKorea (ppb)")
    a.tick_params(axis="y", length=0)
    js.despine(a, left=False, grid="x")
ax[0].set_yticks(yy)
ax[0].set_yticklabels([LABELS[n] for n in NAMES], fontsize=8)

# the title says what the port panel shows
port_w = winners.get("port", [])
best = res[res.group == "port"].sort_values("rmse").iloc[0]
if port_w and set(port_w) <= COASTAL_METHODS:
    title = f"At ports only the methods with coastal features beat the general model, best {best.d_vs_boost_pct:+.0f}% RMSE"
elif port_w:
    title = f"{len(port_w)} methods beat the general model at ports, best {best.d_vs_boost_pct:+.0f}% RMSE"
else:
    title = "Nothing beats the general model at ports"
js.title_block(fig, title, "Held-out stations, 95% station-bootstrap CI, dashed = gradient boosting on GEMS + weather (the general model), coloured = CI of the change sits below zero")
fig.subplots_adjust(top=0.80, left=0.3, right=0.98, wspace=0.12)
js.save(fig, "m1_method_ladder", outdir=FIGS)
